# -*- coding: utf-8 -*-
"""G3 敏感性扫描（MVTec + MPDD，10% 预算，seed 42，仅 Image AUROC）。

一次加载每类特征，循环所有参数组合重建记忆库并评估图像级 AUROC，
避免为每个格子写盘/重读特征。输出 results/g3_sensitivity.csv。
"""
from __future__ import annotations

import csv
import gc
import json
import os
import sys
import time
from pathlib import Path

ORIG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REV_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ORIG_ROOT)
sys.path.insert(0, REV_ROOT)

import numpy as np
import torch

from patchcore_light.backbone import build_backbone
from patchcore_light.config import get, load_config, resolve_path
from patchcore_light.data import list_categories, load_category
from patchcore_light.memory import build_memory_bank
from patchcore_light.retrieval import build_retriever
from patchcore_light.run import aggregate_image_score, apply_overrides, cache_key, choose_device, maybe_extract
from sklearn.metrics import roc_auc_score

CACHE = os.path.join(REV_ROOT, "cache")
TORCH_HOME = os.path.join(REV_ROOT, "torch_cache")
OUT = os.path.join(REV_ROOT, "results")
LOGS = os.path.join(REV_ROOT, "logs")
BASE_CONFIG = os.path.join(ORIG_ROOT, "configs", "ablation_ours_gpu.yaml")

ALPHAS = [0.30, 0.45, 0.60, 0.75]
BETAS = [0.05, 0.15, 0.25, 0.35]
CLUSTERS = [32, 64, 128, 256]
REFILLS = [0.0, 0.05, 0.15, 0.30]
RHO = [0.10, 0.25, 0.50, 1.00]
POWERS = [0.5, 0.75, 1.0]
WEIGHTS = [0.0, 1.0, 2.0]


def log(message: str) -> None:
    line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), message)
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "g3_sensitivity.log"), "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def cells():
    """返回 (group, label, override dict) 列表。"""
    out = []
    for alpha in ALPHAS:
        for beta in BETAS:
            if alpha + beta > 0.9:
                continue
            out.append(("alpha_beta", "a%.2f_b%.2f" % (alpha, beta),
                        {"adaptive_balance": False, "density_fraction": alpha, "boundary_fraction": beta}))
    for clusters in CLUSTERS:
        out.append(("K", "K%d" % clusters, {"clusters": clusters}))
    for refill in REFILLS:
        out.append(("h", "h%.2f" % refill, {"hard_refill_fraction": refill}))
    for rho in RHO:
        out.append(("rho", "rho%.2f" % rho, {"__rho__": rho}))
    for power in POWERS:
        for weight in WEIGHTS:
            out.append(("theory", "p%.2f_w%.1f" % (power, weight),
                        {"density_power": power, "dispersion_weight": weight}))
    return out


def evaluate_category(category, config, model, device, cell_list, dataset_tag):
    dataset_root = resolve_path(config, "dataset.root")
    records = load_category(dataset_root, category)
    train_features = maybe_extract(records.train, "train", category, config, model, device, Path(CACHE), False)
    test_features = maybe_extract(records.test, "test", category, config, model, device, Path(CACHE), False)
    train_count = int(train_features.features.shape[0])

    base_memory = dict(get(config, "memory", {}))
    retrieval_config = dict(get(config, "retrieval", {}))
    retrieval_config.setdefault("device", str(device))
    labels = test_features.labels
    results = {}

    test_vectors = [test_features.image_features(index) for index in range(len(records.test))]
    for group, label, override in cell_list:
        memory_config = dict(base_memory)
        memory_config["seed"] = 42
        rho = override.get("__rho__")
        for key, value in override.items():
            if key != "__rho__":
                memory_config[key] = value
        if rho is not None:
            memory_config["selection_pool_size"] = int(min(train_count, max(1, round(rho * train_count))))
        started = time.perf_counter()
        bank = build_memory_bank(train_features.features, memory_config, offsets=train_features.offsets)
        build_seconds = time.perf_counter() - started
        retriever = build_retriever(bank.features, dict(retrieval_config, device=str(device)))
        scores = []
        for features in test_vectors:
            distances, _ = retriever.search(features)
            scores.append(aggregate_image_score(distances, config))
        auc = float(roc_auc_score(labels, scores)) if len(np.unique(labels)) > 1 else float("nan")
        results[(group, label)] = {"image_auroc": auc, "memory_patch_count": int(len(bank.features)),
                                   "memory_build_seconds": build_seconds, "category": category}
        del bank, retriever
        gc.collect()
        torch.cuda.empty_cache()
    log("  %s/%s done: %d cells" % (dataset_tag, category, len(results)))
    del train_features, test_features, test_vectors
    gc.collect()
    return results


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(TORCH_HOME, exist_ok=True)
    device = choose_device("cuda")
    cell_list = cells()
    log("[plan] cells=%d datasets=mvtec,mpdd" % len(cell_list))

    rows = []
    for dataset in ("mvtec", "mpdd"):
        config = load_config(BASE_CONFIG)
        apply_overrides(config, ["cache.dir=" + CACHE, "cache.torch_home=" + TORCH_HOME,
                                 "output.dir=" + os.path.join(REV_ROOT, "outputs")])
        if dataset == "mpdd":
            apply_overrides(config, ["dataset.root=./MPDD/MPDD"])
        config["seed"] = 42
        torch.hub.set_dir(str(resolve_path(config, "cache.torch_home")))
        dataset_root = resolve_path(config, "dataset.root")
        categories = list_categories(dataset_root)
        log("[dataset] %s root=%s categories=%d" % (dataset, dataset_root, len(categories)))
        model = build_backbone(get(config, "backbone", {}), device)
        collected = {}
        for category in categories:
            part = evaluate_category(category, config, model, device, cell_list, dataset)
            for key, value in part.items():
                collected.setdefault(key, []).append(value)
        for (group, label), items in sorted(collected.items()):
            aucs = [item["image_auroc"] for item in items if item["image_auroc"] == item["image_auroc"]]
            rows.append({
                "dataset": dataset, "group": group, "cell": label,
                "n_categories": len(aucs),
                "image_auroc_mean": float(np.mean(aucs)) if aucs else float("nan"),
                "image_auroc_std": float(np.std(aucs)) if aucs else float("nan"),
                "memory_patch_count_mean": float(np.mean([item["memory_patch_count"] for item in items])),
                "memory_build_seconds_mean": float(np.mean([item["memory_build_seconds"] for item in items])),
            })
            log("[cell] %s %s %s auc=%.4f" % (dataset, group, label, rows[-1]["image_auroc_mean"]))
        del model
        gc.collect()
        torch.cuda.empty_cache()

    path = os.path.join(OUT, "g3_sensitivity.csv")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    log("[done] rows=%d -> %s" % (len(rows), path))
    with open(os.path.join(REV_ROOT, "G3_DONE.txt"), "w", encoding="utf-8") as handle:
        handle.write("G3_DONE %s\n" % time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
