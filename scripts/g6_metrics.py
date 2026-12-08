# -*- coding: utf-8 -*-
"""G6：补充指标（AP、F1-max）与簇可分性分析。

1) 由 g1_* 逐图分数计算每数据集/每方法的 AP 与最优 F1。
2) 从缓存采样训练 patch，在 128 维选择子空间与 1536 维全空间分别计算
   silhouette、簇质量熵、MLE 内在维数，并与逐类增益（Ours-Coreset）做 Spearman。
输出：results/g6_metrics.csv、results/g6_clusterability.csv、logs/g6_metrics.log
"""
from __future__ import annotations

import csv
import gc
import glob
import os
import sys
import time

import numpy as np
from scipy import stats as scipy_stats
from sklearn.cluster import KMeans
from sklearn.metrics import average_precision_score, precision_recall_curve, silhouette_score

ORIG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REV_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ORIG_ROOT)

from patchcore_light.config import get, load_config, resolve_path
from patchcore_light.data import list_categories

CACHE = os.path.join(REV_ROOT, "cache")
OUT = os.path.join(REV_ROOT, "results")
LOGS = os.path.join(REV_ROOT, "logs")
BASE_CONFIG = os.path.join(ORIG_ROOT, "configs", "ablation_ours_gpu.yaml")
SAMPLE = 4096
CLUSTERS = 8


def log(message):
    line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), message)
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "g6_metrics.log"), "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def best_f1(labels, scores):
    precision, recall, _ = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(np.nanmax(f1))


def metric_rows():
    rows = []
    for dataset in ("mvtec", "visa", "mpdd"):
        for method in ("full", "random", "coreset", "ours"):
            root = os.path.join(REV_ROOT, "outputs", "g1_%s_%s_s42" % (dataset, method))
            paths = sorted(glob.glob(os.path.join(root, "*_scores.npz")))
            if not paths:
                continue
            aps, f1s = [], []
            for path in paths:
                with np.load(path) as payload:
                    labels = payload["image_labels"].astype(np.int32)
                    scores = payload["image_scores"].astype(np.float64)
                aps.append(average_precision_score(labels, scores))
                f1s.append(best_f1(labels, scores))
            rows.append({"dataset": dataset, "method": method,
                         "ap_macro": float(np.mean(aps)), "f1_max_macro": float(np.mean(f1s)),
                         "n_categories": len(paths)})
            log("[metric] %s %s ap=%.4f f1=%.4f" % (dataset, method, rows[-1]["ap_macro"], rows[-1]["f1_max_macro"]))
    return rows


def mle_intrinsic_dim(points, k=10):
    """MLE 内在维数（Levina & Bickel 2005）。"""
    from sklearn.neighbors import NearestNeighbors
    neighbors = NearestNeighbors(n_neighbors=k + 1).fit(points)
    distances, _ = neighbors.kneighbors(points)
    distances = np.maximum(distances[:, 1:], 1e-9)
    logs = np.log(distances[:, -1:] / distances)
    return float(points.shape[1] / np.maximum(logs.sum(axis=1), 1e-9).mean())


def cluster_rows():
    config = load_config(BASE_CONFIG)
    config["seed"] = 42
    dataset_root = resolve_path(config, "dataset.root")
    selection_dim = int(get(config, "memory.selection_dim", 128))
    rows = []
    rng = np.random.default_rng(42)
    for category in list_categories(dataset_root):
        path = os.path.join(CACHE, "%s_train_%s.npz" % (category, os.environ.get("CACHE_KEY", "913de7deef78")))
        if not os.path.exists(path):
            matches = sorted(glob.glob(os.path.join(CACHE, "%s_train_*.npz" % category)))
            if not matches:
                continue
            path = matches[0]
        with np.load(path) as payload:
            features = payload["features"]
        if len(features) > SAMPLE:
            index = rng.choice(len(features), size=SAMPLE, replace=False)
            features = features[index]
        features = features.astype(np.float32)
        dims = np.linspace(0, features.shape[1] - 1, selection_dim).astype(int)
        for tag, matrix in (("sub128", features[:, dims]), ("full1536", features)):
            labels = KMeans(n_clusters=CLUSTERS, n_init=2, random_state=42).fit_predict(matrix)
            counts = np.bincount(labels, minlength=CLUSTERS).astype(np.float64)
            probabilities = counts / counts.sum()
            entropy = float(-(probabilities * np.log(probabilities + 1e-12)).sum() / np.log(CLUSTERS))
            rows.append({"category": category, "space": tag,
                         "silhouette": float(silhouette_score(matrix, labels, sample_size=min(2000, len(matrix)),
                                                              random_state=42)),
                         "mass_entropy": entropy,
                         "intrinsic_dim": mle_intrinsic_dim(matrix)})
        log("[cluster] %s done" % category)
    return rows


def gains():
    """逐类增益：Ours - Coreset（Image AUROC，seed 42）。"""
    result = {}
    for method in ("ours", "coreset"):
        root = os.path.join(REV_ROOT, "outputs", "g1_mvtec_%s_s42" % method)
        for path in sorted(glob.glob(os.path.join(root, "*_scores.npz"))):
            category = os.path.basename(path).replace("_scores.npz", "")
            with np.load(path) as payload:
                labels, scores = payload["image_labels"], payload["image_scores"]
            from sklearn.metrics import roc_auc_score
            result.setdefault(category, {})[method] = roc_auc_score(labels, scores)
    return {c: v["ours"] - v["coreset"] for c, v in result.items() if len(v) == 2}


def main():
    os.makedirs(OUT, exist_ok=True)
    metric_data = metric_rows()
    with open(os.path.join(OUT, "g6_metrics.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metric_data[0].keys()))
        writer.writeheader()
        writer.writerows(metric_data)

    cluster_data = cluster_rows()
    gains_map = gains()
    for row in cluster_data:
        row["gain_ours_coreset"] = gains_map.get(row["category"], float("nan"))
    with open(os.path.join(OUT, "g6_clusterability.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cluster_data[0].keys()))
        writer.writeheader()
        writer.writerows(cluster_data)

    for tag in ("sub128", "full1536"):
        subset = [r for r in cluster_data if r["space"] == tag and r["gain_ours_coreset"] == r["gain_ours_coreset"]]
        if len(subset) < 4:
            continue
        for field in ("silhouette", "mass_entropy", "intrinsic_dim"):
            values = [r[field] for r in subset]
            target = [r["gain_ours_coreset"] for r in subset]
            rho, p_value = scipy_stats.spearmanr(values, target)
            log("[spearman] %s %s rho=%.3f p=%.4f" % (tag, field, rho, p_value))
    gc.collect()
    log("[done] metrics=%d clusters=%d" % (len(metric_data), len(cluster_data)))
    with open(os.path.join(REV_ROOT, "G6_DONE.txt"), "w", encoding="utf-8") as handle:
        handle.write("G6_DONE %s\n" % time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
