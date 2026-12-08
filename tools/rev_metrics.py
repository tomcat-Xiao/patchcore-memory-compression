# -*- coding: utf-8 -*-
"""向量化 PRO 实现（与 patchcore_light.metrics.compute_pro 逐值等价）。

等价性依据：原实现按阈值循环，逐个图像/连通域累加
    (prediction & component).sum() / component.sum()
本实现改用排序 + searchsorted 得到每个阈值下的命中计数，累加顺序
（图像主序、连通域次序）与浮点加法顺序与原实现完全一致，故结果逐位相同。
阈值集合、FPR<=0.3 截断、梯形积分与 max_fpr 归一化均沿用原实现。
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.metrics import roc_auc_score


def compute_pro_fast(score_maps, masks, max_fpr: float = 0.3) -> float:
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
    total_overlap = np.zeros(thresholds.size, dtype=np.float64)
    false_positive = np.zeros(thresholds.size, dtype=np.int64)
    total_components = 0

    for score_map, labeled, count in components:
        flat = score_map.ravel()
        labels_flat = labeled.ravel()
        negative_values = np.sort(flat[labels_flat == 0])
        false_positive += negative_values.size - np.searchsorted(negative_values, thresholds, side="left")
        for component_id in range(1, count + 1):
            values = np.sort(flat[labels_flat == component_id])
            size = values.size
            hits = size - np.searchsorted(values, thresholds, side="left")
            total_overlap += hits / float(size)
            total_components += 1

    pro = total_overlap / max(total_components, 1)
    fpr = false_positive / float(negative_pixels)
    points = sorted(zip(fpr.tolist(), pro.tolist()), key=lambda item: item[0])
    clipped = [(left, right) for left, right in points if left <= max_fpr]
    if not clipped:
        return 0.0
    if clipped[-1][0] < max_fpr:
        clipped.append((max_fpr, clipped[-1][1]))
    x = np.asarray([item[0] for item in clipped], dtype=np.float64)
    y = np.asarray([item[1] for item in clipped], dtype=np.float64)
    return float(np.trapezoid(y, x) / max_fpr)


def evaluate_scores_fast(labels, image_scores, score_maps, mask_paths, image_sizes):
    """与 patchcore_light.metrics.evaluate_scores 同签名，仅 PRO 换快速实现。"""
    from patchcore_light.metrics import load_mask

    masks = [load_mask(path, tuple(map(int, size))) for path, size in zip(mask_paths, image_sizes)]
    pixel_scores = np.concatenate([score_map.ravel() for score_map in score_maps])
    pixel_labels = np.concatenate([mask.ravel().astype(np.uint8) for mask in masks])
    return {
        "image_auroc": float(roc_auc_score(labels, image_scores)) if len(np.unique(labels)) > 1 else float("nan"),
        "pixel_auroc": float(roc_auc_score(pixel_labels, pixel_scores)) if len(np.unique(pixel_labels)) > 1 else float("nan"),
        "pro": compute_pro_fast(score_maps, masks),
    }
