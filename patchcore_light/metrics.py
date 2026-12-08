from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.metrics import roc_auc_score


def load_mask(record_mask: Path | None, size: tuple[int, int]) -> np.ndarray:
    if record_mask is None or not record_mask.exists():
        return np.zeros(size, dtype=bool)
    mask = Image.open(record_mask).convert("L")
    mask = mask.resize((size[1], size[0]), Image.Resampling.NEAREST)
    return np.asarray(mask, dtype=np.uint8) > 0


def resize_score_map(score_map: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    image = Image.fromarray(score_map.astype(np.float32), mode="F")
    image = image.resize((size[1], size[0]), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32)


def compute_pro(score_maps: list[np.ndarray], masks: list[np.ndarray], max_fpr: float = 0.3) -> float:
    components = []
    negative_pixels = 0
    for score_map, mask in zip(score_maps, masks):
        labeled, count = ndimage.label(mask)
        components.append((score_map, labeled, count))
        negative_pixels += int((~mask).sum())
    if not components or negative_pixels == 0:
        return float("nan")

    all_scores = np.concatenate([score_map.ravel() for score_map in score_maps])
    thresholds = np.unique(np.quantile(all_scores, np.linspace(0.0, 1.0, 200)))
    points: list[tuple[float, float]] = []
    for threshold in thresholds:
        total_overlap = 0.0
        total_components = 0
        false_positive = 0
        for score_map, labeled, count in components:
            prediction = score_map >= threshold
            false_positive += int(np.logical_and(prediction, labeled == 0).sum())
            for component_id in range(1, count + 1):
                component = labeled == component_id
                total_overlap += float(np.logical_and(prediction, component).sum()) / float(component.sum())
                total_components += 1
        pro = total_overlap / max(total_components, 1)
        fpr = false_positive / float(negative_pixels)
        points.append((fpr, pro))

    points.sort(key=lambda item: item[0])
    clipped = [(fpr, pro) for fpr, pro in points if fpr <= max_fpr]
    if not clipped:
        return 0.0
    if clipped[-1][0] < max_fpr:
        clipped.append((max_fpr, clipped[-1][1]))
    x = np.asarray([item[0] for item in clipped], dtype=np.float64)
    y = np.asarray([item[1] for item in clipped], dtype=np.float64)
    return float(np.trapezoid(y, x) / max_fpr)


def evaluate_scores(
    labels: np.ndarray,
    image_scores: np.ndarray,
    score_maps: list[np.ndarray],
    mask_paths: Iterable[Path | None],
    image_sizes: np.ndarray,
) -> dict[str, float]:
    masks = [load_mask(path, tuple(map(int, size))) for path, size in zip(mask_paths, image_sizes)]
    pixel_scores = np.concatenate([score_map.ravel() for score_map in score_maps])
    pixel_labels = np.concatenate([mask.ravel().astype(np.uint8) for mask in masks])
    result: dict[str, float] = {
        "image_auroc": float(roc_auc_score(labels, image_scores)) if len(np.unique(labels)) > 1 else float("nan"),
        "pixel_auroc": float(roc_auc_score(pixel_labels, pixel_scores)) if len(np.unique(pixel_labels)) > 1 else float("nan"),
        "pro": compute_pro(score_maps, masks),
    }
    return result
