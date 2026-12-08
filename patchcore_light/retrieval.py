from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans


def _squared_distance(queries: np.ndarray, bank: np.ndarray) -> np.ndarray:
    query_norm = np.sum(queries * queries, axis=1, keepdims=True)
    bank_norm = np.sum(bank * bank, axis=1, keepdims=True).T
    return np.maximum(query_norm + bank_norm - 2.0 * queries @ bank.T, 0.0)


class BruteForceRetriever:
    def __init__(
        self,
        bank: np.ndarray,
        knn_k: int = 1,
        device: str = "cpu",
        batch_size: int = 1024,
        backend: str = "auto",
    ) -> None:
        self.bank = bank.astype(np.float32, copy=False)
        self.knn_k = max(1, int(knn_k))
        self.device = torch.device(device)
        self.batch_size = max(1, int(batch_size))
        self.backend = str(backend).lower()
        if self.backend == "auto":
            self.backend = "torch" if self.device.type == "cuda" and torch.cuda.is_available() else "numpy"
        if self.backend == "torch" and self.device.type == "cuda" and not torch.cuda.is_available():
            self.backend = "numpy"
        self.bank_tensor: torch.Tensor | None = None
        self.bank_norm_tensor: torch.Tensor | None = None
        if self.backend == "torch":
            try:
                self.bank_tensor = torch.as_tensor(self.bank, dtype=torch.float32, device=self.device)
                self.bank_norm_tensor = torch.sum(self.bank_tensor * self.bank_tensor, dim=1).view(1, -1)
            except RuntimeError:
                self.backend = "numpy"
                self.bank_tensor = None
                self.bank_norm_tensor = None

    def search(self, queries: np.ndarray) -> tuple[np.ndarray, float]:
        if self.backend == "torch":
            try:
                return self._search_torch(queries), 1.0
            except RuntimeError as error:
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                self.backend = "numpy"
                self.bank_tensor = None
                self.bank_norm_tensor = None
                print(f"Falling back to NumPy brute retrieval after torch error: {error}")
        distances = _squared_distance(queries.astype(np.float32, copy=False), self.bank)
        k = min(self.knn_k, distances.shape[1])
        nearest = np.partition(distances, kth=k - 1, axis=1)[:, :k]
        return np.sqrt(nearest).mean(axis=1), 1.0

    @torch.inference_mode()
    def _search_torch(self, queries: np.ndarray) -> np.ndarray:
        if self.bank_tensor is None or self.bank_norm_tensor is None:
            raise RuntimeError("Torch brute retriever was not initialized")
        outputs: list[np.ndarray] = []
        k = min(self.knn_k, self.bank_tensor.shape[0])
        for start in range(0, len(queries), self.batch_size):
            query = torch.as_tensor(
                queries[start:start + self.batch_size],
                dtype=torch.float32,
                device=self.device,
            )
            query_norm = torch.sum(query * query, dim=1, keepdim=True)
            distances = torch.clamp(query_norm + self.bank_norm_tensor - 2.0 * query @ self.bank_tensor.T, min=0.0)
            nearest = torch.topk(distances, k=k, dim=1, largest=False).values
            outputs.append(torch.sqrt(nearest).mean(dim=1).cpu().numpy())
        return np.concatenate(outputs).astype(np.float32, copy=False)


class CoarseToFineRetriever:
    def __init__(self, bank: np.ndarray, config: dict[str, Any]) -> None:
        self.bank = bank.astype(np.float32, copy=False)
        self.knn_k = max(1, int(config.get("knn_k", 1)))
        requested_clusters = int(config.get("coarse_clusters", 0))
        cluster_count = requested_clusters or max(8, min(128, int(np.sqrt(len(self.bank)))))
        cluster_count = min(cluster_count, len(self.bank))
        self.top_r = max(1, int(config.get("top_r", 3)))
        self.model = MiniBatchKMeans(
            n_clusters=cluster_count,
            batch_size=max(int(config.get("batch_size", 2048)), cluster_count),
            n_init=3,
            random_state=int(config.get("seed", 42)),
        )
        self.labels = self.model.fit_predict(self.bank)
        self.centers = self.model.cluster_centers_.astype(np.float32)
        self.cluster_members = [np.flatnonzero(self.labels == i) for i in range(cluster_count)]

    def search(self, queries: np.ndarray) -> tuple[np.ndarray, float]:
        queries = queries.astype(np.float32, copy=False)
        center_distances = _squared_distance(queries, self.centers)
        candidate_cluster_count = min(self.top_r, len(self.cluster_members))
        candidates = np.argpartition(
            center_distances, kth=candidate_cluster_count - 1, axis=1
        )[:, :candidate_cluster_count]
        output = np.empty(len(queries), dtype=np.float32)
        candidate_counts = []
        for row, cluster_ids in enumerate(candidates):
            member_ids = np.unique(np.concatenate([self.cluster_members[int(i)] for i in cluster_ids]))
            candidate_counts.append(len(member_ids))
            distances = _squared_distance(queries[row:row + 1], self.bank[member_ids]).ravel()
            k = min(self.knn_k, len(distances))
            output[row] = float(np.sqrt(np.partition(distances, k - 1)[:k]).mean())
        candidate_fraction = float(np.mean(candidate_counts) / len(self.bank))
        return output, candidate_fraction


def build_retriever(bank: np.ndarray, config: dict[str, Any]):
    strategy = str(config.get("strategy", "brute")).lower()
    if strategy == "brute":
        return BruteForceRetriever(
            bank,
            knn_k=int(config.get("knn_k", 1)),
            device=str(config.get("device", "cpu")),
            batch_size=int(config.get("batch_size", 1024)),
            backend=str(config.get("backend", "auto")),
        )
    if strategy in {"coarse_to_fine", "coarse-fine", "hierarchical"}:
        return CoarseToFineRetriever(bank, config)
    raise ValueError(f"Unknown retrieval strategy: {strategy}")
