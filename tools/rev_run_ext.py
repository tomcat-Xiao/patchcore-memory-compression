# -*- coding: utf-8 -*-
"""批 A / G1 重跑脚本。

设计约束
--------
* 不修改、不写入原代码目录：所有产物写到 --output-dir 指定的新目录。
* 特征缓存只读复用；预检缺失即中止（避免 maybe_extract 回写到原目录）。
* 评分与指标逻辑复用 patchcore_light 原实现（直接 import 原包的
  build_memory_bank / build_retriever / evaluate_scores / aggregate_image_score），
  仅额外落盘逐图分数与重复计时，便于后续 DeLong / bootstrap。

相对原 run.py 的唯一行为差异
--------------------------
1. 每类额外保存 <category>_scores.npz（逐图分数、标签、各轮计时均值）；
2. 检索计时重复 --timing-repeats 轮，报告轮均值的中位数（原实现只跑一轮）；
3. summary 里多三个字段（seed / timing_repeats / *_median / *_std）。
指标数值本身与同 seed 的原实现应逐位一致。
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path

ORIG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ORIG_ROOT not in sys.path:
    sys.path.insert(0, ORIG_ROOT)

import numpy as np
import torch

from patchcore_light.backbone import build_backbone
from patchcore_light.config import get, load_config, resolve_path
from patchcore_light.data import list_categories, load_category
from rev_memory import build_memory_bank
from patchcore_light.metrics import evaluate_scores, resize_score_map
from patchcore_light.retrieval import build_retriever
from patchcore_light.run import (
    aggregate_image_score,
    apply_overrides,
    cache_key,
    choose_device,
    maybe_extract,
)

MEAN_KEYS = [
    "image_auroc",
    "pixel_auroc",
    "pro",
    "memory_compression_ratio",
    "search_seconds_per_image",
]


def ensure_cache(cache_root, categories, config):
    """缓存缺失即中止：保证不会写回原目录。"""
    missing = []
    for category in categories:
        for split in ("train", "test"):
            path = Path(cache_root) / ("%s_%s_%s.npz" % (category, split, cache_key(config)))
            if not path.exists():
                missing.append(str(path))
    if missing:
        raise RuntimeError("特征缓存缺失，已中止以避免写入原目录: " + "; ".join(missing[:5]))


def evaluate_category_rev(category, config, model, device, cache_root, output_root,
                          force, repeats, dump_scores=True):
    dataset_root = resolve_path(config, "dataset.root")
    records = load_category(dataset_root, category)
    train_features = maybe_extract(records.train, "train", category, config, model, device, cache_root, force)
    test_features = maybe_extract(records.test, "test", category, config, model, device, cache_root, force)

    memory_config = dict(get(config, "memory", {}))
    memory_config.setdefault("seed", int(get(config, "seed", 42)))
    train_feature_image_count = int(len(train_features.labels))
    started = time.perf_counter()
    memory_bank = build_memory_bank(train_features.features, memory_config, offsets=train_features.offsets)
    memory_seconds = time.perf_counter() - started
    del train_features
    gc.collect()

    retrieval_config = dict(get(config, "retrieval", {}))
    retrieval_config.setdefault("seed", int(get(config, "seed", 42)))
    retrieval_config.setdefault("device", str(device))
    started = time.perf_counter()
    retriever = build_retriever(memory_bank.features, retrieval_config)
    index_seconds = time.perf_counter() - started

    labels = test_features.labels
    original_sizes = test_features.original_sizes
    metric_image_size = int(get(config, "metrics.image_size", 0))
    test_count = len(records.test)

    scores = []
    score_maps = []
    candidate_recall = []
    search_seconds = 0.0
    for image_index in range(test_count):
        image_features = test_features.image_features(image_index)
        started = time.perf_counter()
        distances, recall = retriever.search(image_features)
        search_seconds += time.perf_counter() - started
        candidate_recall.append(recall)
        grid_h, grid_w = test_features.grid_shapes[image_index]
        score_map = distances.reshape(int(grid_h), int(grid_w))
        metric_size = (
            (metric_image_size, metric_image_size)
            if metric_image_size > 0
            else tuple(map(int, original_sizes[image_index]))
        )
        score_maps.append(resize_score_map(score_map, metric_size))
        scores.append(aggregate_image_score(distances, config))

    # 额外计时轮次：只重跑检索，不重算指标
    pass_means = [search_seconds / test_count]
    for _ in range(max(0, int(repeats) - 1)):
        current = 0.0
        for image_index in range(test_count):
            image_features = test_features.image_features(image_index)
            started = time.perf_counter()
            retriever.search(image_features)
            current += time.perf_counter() - started
        pass_means.append(current / test_count)

    if metric_image_size > 0:
        metric_sizes = np.full((test_count, 2), metric_image_size, dtype=np.int64)
    else:
        metric_sizes = original_sizes
    del test_features
    gc.collect()

    metric_result = evaluate_scores(
        labels=labels,
        image_scores=np.asarray(scores, dtype=np.float32),
        score_maps=score_maps,
        mask_paths=[record.mask_path for record in records.test],
        image_sizes=metric_sizes,
    )

    result = {
        "category": category,
        "dataset": str(get(config, "dataset.name", "MVTec AD")),
        "backbone": str(get(config, "backbone.name", "wide_resnet50_2")),
        "backbone_layers": list(get(config, "backbone.layers", ["layer2", "layer3"])),
        "feature_extraction_device": str(device),
        "train_image_count": int(len(records.train)),
        "train_feature_image_count": train_feature_image_count,
        "train_augmentation": dict(get(config, "dataset.train_augmentation", {})),
        "preprocessing": dict(get(config, "dataset.preprocessing", {})),
        "test_image_count": int(test_count),
        "test_normal_image_count": int(np.sum(labels == 0)),
        "test_anomaly_image_count": int(np.sum(labels == 1)),
        "evaluation": "Test labels are used only for final metrics",
        "image_score_strategy": str(get(config, "scoring.image_strategy", "max")),
        "memory_strategy": memory_bank.strategy,
        "memory_selection_approximate": bool(memory_config.get("approximate", False)),
        "memory_selection_pool_size": int(memory_config.get("selection_pool_size", memory_config.get("pool_size", memory_bank.source_size))),
        "memory_selection_count": int(len(memory_bank.features)),
        "retrieval_strategy": str(retrieval_config.get("strategy", "brute")),
        "train_patch_count": int(memory_bank.source_size),
        "memory_patch_count": int(len(memory_bank.features)),
        "memory_compression_ratio": float(len(memory_bank.features) / memory_bank.source_size),
        "memory_build_seconds": float(memory_seconds),
        "index_build_seconds": float(index_seconds),
        "search_seconds_total": float(search_seconds),
        "search_seconds_per_image": float(search_seconds / test_count),
        "search_seconds_per_image_median": float(np.median(pass_means)),
        "search_seconds_per_image_std": float(np.std(pass_means)),
        "candidate_bank_fraction": float(np.mean(candidate_recall)),
        "memory_mb_float32": float(memory_bank.features.nbytes / 1024**2),
        "metric_image_size": metric_image_size if metric_image_size > 0 else "original",
        "seed": int(get(config, "seed", 42)),
        "timing_repeats": int(repeats),
        **metric_result,
    }

    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / ("%s.json" % category)).open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    if dump_scores:
        np.savez_compressed(
            output_root / ("%s_scores.npz" % category),
            image_scores=np.asarray(scores, dtype=np.float32),
            image_labels=np.asarray(labels, dtype=np.int8),
            pass_means=np.asarray(pass_means, dtype=np.float64),
            category=np.asarray([category]),
            seed=np.asarray([int(get(config, "seed", 42))]),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description="重跑 PatchCore 实验并落盘逐图分数")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--categories", default=None)
    parser.add_argument("--timing-repeats", type=int, default=5)
    parser.add_argument("--fast-pro", action="store_true",
                        help="使用逐值等价的向量化 PRO（需先通过等价性校验）")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE")
    args = parser.parse_args()

    if args.fast_pro:
        import rev_metrics
        globals()["evaluate_scores"] = rev_metrics.evaluate_scores_fast

    config = load_config(args.config)
    apply_overrides(config, args.overrides)
    if args.seed is not None:
        config["seed"] = args.seed
    config.setdefault("output", {})["run_name"] = args.run_name
    config.setdefault("output", {})["dir"] = args.output_dir

    seed = int(get(config, "seed", 42))
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = choose_device(str(get(config, "device", "cuda")))
    dataset_root = resolve_path(config, "dataset.root")
    torch.hub.set_dir(str(resolve_path(config, "cache.torch_home")))

    configured_categories = get(config, "dataset.categories", "all")
    if args.categories:
        categories = [item.strip() for item in args.categories.split(",") if item.strip()]
    elif configured_categories == "all":
        categories = list_categories(dataset_root)
    else:
        categories = list(configured_categories)

    cache_root = resolve_path(config, "cache.dir")
    ensure_cache(cache_root, categories, config)

    output_root = Path(args.output_dir) / args.run_name
    output_root.mkdir(parents=True, exist_ok=True)
    print("Device: %s | Seed: %d | Categories: %d | Repeats: %d"
          % (device, seed, len(categories), args.timing_repeats), flush=True)
    print("Dataset root: %s" % dataset_root, flush=True)
    print("Cache root: %s" % cache_root, flush=True)

    model = build_backbone(get(config, "backbone", {}), device)
    results = []
    for category in categories:
        started = time.time()
        row = evaluate_category_rev(
            category, config, model, device, cache_root, output_root,
            False, args.timing_repeats, True,
        )
        results.append(row)
        print("[%s] img=%.4f pix=%.4f pro=%.4f mem=%.1fMB s/img=%.5f (%.1fs)"
              % (category, row["image_auroc"], row["pixel_auroc"], row["pro"],
                 row["memory_mb_float32"], row["search_seconds_per_image_median"],
                 time.time() - started), flush=True)

    aggregate = {
        "config": str(Path(args.config).resolve()),
        "device": str(device),
        "categories": categories,
        "seed": seed,
        "run_name": args.run_name,
        "dataset_root": str(dataset_root),
        "timing_repeats": int(args.timing_repeats),
        "mean": {
            key: float(np.nanmean([row[key] for row in results])) for key in MEAN_KEYS
        },
        "mean_median_search": float(np.nanmean([row["search_seconds_per_image_median"] for row in results])),
        "per_category": results,
    }
    with (output_root / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(aggregate, handle, ensure_ascii=False, indent=2)
    with (output_root / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    meta = {
        "argv": sys.argv,
        "config_path": str(Path(args.config).resolve()),
        "resolved_config": config,
        "cache_key": cache_key(config),
        "dataset_root": str(dataset_root),
        "cache_root": str(cache_root),
        "seed": seed,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "pro_impl": "fast_vectorized" if args.fast_pro else "original",
    }
    with (output_root / "run_meta.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2, default=str)
    print(json.dumps(aggregate["mean"], ensure_ascii=False, indent=2), flush=True)
    print("DONE %s" % args.run_name, flush=True)


if __name__ == "__main__":
    main()
