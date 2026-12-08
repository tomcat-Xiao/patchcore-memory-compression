# -*- coding: utf-8 -*-
"""G2：覆盖缺口 Δ、判别间距 m、翻转率的实测（MVTec + MPDD，seed 42，10%）。

对每类测试图：
  dF = 到完整记忆库 F 的逐 patch 最近邻距离
  dB = 到压缩记忆库 B（Ours 10%）的逐 patch 最近邻距离
  Δ(q) = dF(q) - dB(q) >= 0
输出 results/theory/<dataset>/<category>.npz（逐图分数、标签、Δ 统计）
以及 results/theory/theory_summary.csv（每类汇总）。
"""
from __future__ import annotations

import csv
import gc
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
from sklearn.metrics import roc_auc_score

from patchcore_light.backbone import build_backbone
from patchcore_light.config import get, load_config, resolve_path
from patchcore_light.data import list_categories, load_category
from patchcore_light.memory import build_memory_bank
from patchcore_light.retrieval import build_retriever
from patchcore_light.run import aggregate_image_score, apply_overrides, choose_device, maybe_extract

CACHE = os.path.join(REV_ROOT, "cache")
TORCH_HOME = os.path.join(REV_ROOT, "torch_cache")
OUT = os.path.join(REV_ROOT, "results", "theory")
LOGS = os.path.join(REV_ROOT, "logs")
BASE_CONFIG = os.path.join(ORIG_ROOT, "configs", "ablation_ours_gpu.yaml")


def log(message: str) -> None:
    line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), message)
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "g2_theory.log"), "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def measure_category(category, config, model, device, dataset_tag):
    dataset_root = resolve_path(config, "dataset.root")
    records = load_category(dataset_root, category)
    train_features = maybe_extract(records.train, "train", category, config, model, device, Path(CACHE), False)
    test_features = maybe_extract(records.test, "test", category, config, model, device, Path(CACHE), False)

    memory_config = dict(get(config, "memory", {}))
    memory_config["seed"] = 42
    ours_bank = build_memory_bank(train_features.features, memory_config, offsets=train_features.offsets)
    full_config = dict(memory_config)
    full_config["strategy"] = "full"
    full_bank = build_memory_bank(train_features.features, full_config, offsets=train_features.offsets)

    retrieval_config = dict(get(config, "retrieval", {}))
    retrieval_config["device"] = str(device)
    retriever_ours = build_retriever(ours_bank.features, retrieval_config)
    retriever_full = build_retriever(full_bank.features, retrieval_config)

    image_scores_ours, image_scores_full, deltas = [], [], []
    for index in range(len(records.test)):
        features = test_features.image_features(index)
        distances_ours, _ = retriever_ours.search(features)
        distances_full, _ = retriever_full.search(features)
        patch_delta = np.maximum(distances_ours - distances_full, 0.0)
        deltas.append(patch_delta.astype(np.float32))
        image_scores_ours.append(aggregate_image_score(distances_ours, config))
        image_scores_full.append(aggregate_image_score(distances_full, config))

    labels = np.asarray(test_features.labels, dtype=np.int32)
    scores_ours = np.asarray(image_scores_ours, dtype=np.float32)
    scores_full = np.asarray(image_scores_full, dtype=np.float32)
    delta_all = np.concatenate(deltas)
    normal = labels == 0
    abnormal = ~normal
    margin = float(np.median(scores_ours[abnormal]) - np.median(scores_ours[normal])) if abnormal.any() else float("nan")
    flip_rate = float(np.mean(delta_all >= margin)) if margin == margin else float("nan")
    auc_ours = float(roc_auc_score(labels, scores_ours))
    auc_full = float(roc_auc_score(labels, scores_full))

    target = os.path.join(OUT, dataset_tag)
    os.makedirs(target, exist_ok=True)
    np.savez_compressed(
        os.path.join(target, category + ".npz"),
        labels=labels, scores_ours=scores_ours, scores_full=scores_full,
        delta=delta_all.astype(np.float32),
        delta_quantiles=np.quantile(delta_all, [0.5, 0.9, 0.99, 1.0]).astype(np.float64),
    )
    row = {
        "dataset": dataset_tag, "category": category, "n_images": int(len(labels)),
        "n_patches": int(delta_all.size),
        "delta_mean": float(delta_all.mean()), "delta_q90": float(np.quantile(delta_all, 0.9)),
        "delta_q99": float(np.quantile(delta_all, 0.99)), "delta_max": float(delta_all.max()),
        "margin_m": margin, "flip_rate": flip_rate,
        "auc_full": auc_full, "auc_ours": auc_ours, "auc_gap": auc_full - auc_ours,
        "bound_ratio": (flip_rate / max(1e-9, auc_full - auc_ours))
        if (auc_full - auc_ours) > 0 and flip_rate == flip_rate else float("nan"),
        "ours_patches": int(len(ours_bank.features)), "full_patches": int(len(full_bank.features)),
    }
    del ours_bank, full_bank, retriever_ours, retriever_full, train_features, test_features, deltas
    gc.collect()
    torch.cuda.empty_cache()
    log("[cat] %s/%s auc_full=%.4f auc_ours=%.4f dmean=%.4f flip=%.4f"
        % (dataset_tag, category, auc_full, auc_ours, row["delta_mean"], flip_rate))
    return row


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(TORCH_HOME, exist_ok=True)
    device = choose_device("cuda")
    rows = []
    for dataset in ("mvtec", "mpdd"):
        config = load_config(BASE_CONFIG)
        apply_overrides(config, ["cache.dir=" + CACHE, "cache.torch_home=" + TORCH_HOME,
                                 "output.dir=" + os.path.join(REV_ROOT, "outputs")])
        if dataset == "mpdd":
            apply_overrides(config, ["dataset.root=./MPDD/MPDD"])
        config["seed"] = 42
        torch.hub.set_dir(str(resolve_path(config, "cache.torch_home")))
        categories = list_categories(resolve_path(config, "dataset.root"))
        log("[dataset] %s categories=%d" % (dataset, len(categories)))
        model = build_backbone(get(config, "backbone", {}), device)
        for category in categories:
            rows.append(measure_category(category, config, model, device, dataset))
        del model
        gc.collect()
        torch.cuda.empty_cache()

    path = os.path.join(REV_ROOT, "results", "theory_summary.csv")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    log("[done] categories=%d -> %s" % (len(rows), path))
    with open(os.path.join(REV_ROOT, "G2_DONE.txt"), "w", encoding="utf-8") as handle:
        handle.write("G2_DONE %s\n" % time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
