from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .data import ImageRecord, image_to_tensor


@dataclass
class FeatureSet:
    features: np.ndarray
    offsets: np.ndarray
    grid_shapes: np.ndarray
    original_sizes: np.ndarray
    paths: np.ndarray
    labels: np.ndarray

    def image_features(self, index: int) -> np.ndarray:
        start, end = self.offsets[index:index + 2]
        return self.features[start:end]


def _embedding_maps(outputs: dict[str, torch.Tensor]) -> torch.Tensor:
    if not outputs:
        raise RuntimeError("Backbone returned no requested feature layers")
    ordered = list(outputs.values())
    target_h, target_w = ordered[0].shape[-2:]
    maps = [ordered[0]]
    for feature_map in ordered[1:]:
        if feature_map.shape[-2:] != (target_h, target_w):
            feature_map = F.interpolate(
                feature_map, size=(target_h, target_w), mode="bilinear", align_corners=False
            )
        maps.append(feature_map)
    embedding = torch.cat(maps, dim=1)
    embedding = embedding.permute(0, 2, 3, 1).reshape(embedding.shape[0], -1, embedding.shape[1])
    return F.normalize(embedding, p=2, dim=-1)


@torch.inference_mode()
def extract_features(
    records: list[ImageRecord],
    model: torch.nn.Module,
    image_size: int,
    batch_size: int,
    device: torch.device,
    augmentation: dict[str, Any] | None = None,
    preprocessing: dict[str, Any] | None = None,
    seed: int = 42,
) -> FeatureSet:
    augmentation = augmentation or {}
    augmentation_enabled = bool(augmentation.get("enabled", False))
    augmentation_copies = max(0, int(augmentation.get("copies_per_image", 1))) if augmentation_enabled else 0
    include_original = bool(augmentation.get("include_original", True))
    sample_specs: list[tuple[ImageRecord, int]] = []
    if include_original or not augmentation_enabled:
        sample_specs.extend((record, 0) for record in records)
    for copy_index in range(1, augmentation_copies + 1):
        sample_specs.extend((record, copy_index) for record in records)

    chunks: list[np.ndarray] = []
    offsets = [0]
    grid_shapes: list[tuple[int, int]] = []
    original_sizes: list[tuple[int, int]] = []

    for start in tqdm(range(0, len(sample_specs), batch_size), desc="Extract features", leave=False):
        current = sample_specs[start:start + batch_size]
        tensors_and_sizes = [
            image_to_tensor(
                record.path,
                image_size,
                augmentation=augmentation if copy_index > 0 else None,
                preprocessing=preprocessing,
                seed=seed + (copy_index * len(records)) + record_index,
            )
            for record_index, (record, copy_index) in enumerate(current, start=start)
        ]
        tensors, sizes = zip(*tensors_and_sizes)
        tensors = torch.stack(tensors, dim=0)
        embeddings = _embedding_maps(model(tensors.to(device))).cpu().numpy().astype(np.float32)
        batch_grid = embeddings.shape[1]
        side = int(batch_grid ** 0.5)
        if side * side != batch_grid:
            raise RuntimeError(f"Expected a square PatchCore grid, got {batch_grid} patches")
        chunks.append(embeddings.reshape(-1, embeddings.shape[-1]))
        batch_offsets = [offsets[-1] + batch_grid * position for position in range(1, len(current) + 1)]
        offsets.extend(batch_offsets)
        grid_shapes.extend([(side, side)] * len(current))
        original_sizes.extend(sizes)

    features = np.concatenate(chunks, axis=0)
    return FeatureSet(
        features=features,
        offsets=np.asarray(offsets, dtype=np.int64),
        grid_shapes=np.asarray(grid_shapes, dtype=np.int64),
        original_sizes=np.asarray(original_sizes, dtype=np.int64),
        paths=np.asarray([str(record.path) for record, _ in sample_specs]),
        labels=np.asarray([record.label for record, _ in sample_specs], dtype=np.int64),
    )


def save_feature_set(path: Path, feature_set: FeatureSet) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        features=feature_set.features,
        offsets=feature_set.offsets,
        grid_shapes=feature_set.grid_shapes,
        original_sizes=feature_set.original_sizes,
        paths=feature_set.paths,
        labels=feature_set.labels,
    )


def load_feature_set(path: Path) -> FeatureSet:
    with np.load(path, allow_pickle=False) as data:
        return FeatureSet(
            features=data["features"],
            offsets=data["offsets"],
            grid_shapes=data["grid_shapes"],
            original_sizes=data["original_sizes"],
            paths=data["paths"],
            labels=data["labels"],
        )
