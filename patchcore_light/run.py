from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .backbone import build_backbone
from .config import get, load_config, resolve_path
from .data import list_categories, load_category
from .features import FeatureSet, extract_features, load_feature_set, save_feature_set
from .memory import build_memory_bank
from .metrics import evaluate_scores, resize_score_map
from .retrieval import build_retriever


def parse_override_value(value: str) -> Any:
    lowered = value.strip().lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null"}:
        return None
    try:
        if any(marker in value for marker in [".", "e", "E"]):
            return float(value)
        return int(value)
    except ValueError:
        return value


def set_nested(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    if not dotted_key or any(part == "" for part in dotted_key.split(".")):
        raise ValueError(f"Invalid override key: {dotted_key!r}")
    current = config
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        next_value = current.setdefault(part, {})
        if not isinstance(next_value, dict):
            raise ValueError(f"Cannot override {dotted_key!r}: {part!r} is not a mapping")
        current = next_value
    current[parts[-1]] = value


def apply_overrides(config: dict[str, Any], overrides: list[str] | None) -> None:
    for override in overrides or []:
        if "=" not in override:
            raise ValueError(f"Override must use key=value format, got: {override!r}")
        key, value = override.split("=", 1)
        set_nested(config, key.strip(), parse_override_value(value.strip()))


def choose_device(value: str) -> torch.device:
    if value == "auto":
        value = "cuda"
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but the current PyTorch is not CUDA-enabled. "
            "Install the CUDA build of torch/torchvision, then verify torch.cuda.is_available()."
        )
    return device


def cache_key(config: dict[str, Any]) -> str:
    payload = {
        "backbone": get(config, "backbone", {}),
        "image_size": get(config, "dataset.image_size", 224),
        "train_augmentation": get(config, "dataset.train_augmentation", {}),
        "preprocessing": get(config, "dataset.preprocessing", {}),
    }
    text = json.dumps(payload, sort_keys=True)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def aggregate_image_score(distances: np.ndarray, config: dict[str, Any]) -> float:
    """Aggregate patch anomaly scores into one image score.

    ``max`` preserves the historical implementation.  ``patchcore_reweight``
    follows the standard PatchCore softmax reweighting idea: an isolated maximum
    is downweighted, while images with several consistently high-scoring patches
    retain a high image score.
    """
    values = np.asarray(distances, dtype=np.float32).ravel()
    if values.size == 0:
        return 0.0
    strategy = str(get(config, "scoring.image_strategy", "max")).lower()
    max_score = float(values.max())
    if strategy in {"max", "maximum"}:
        return max_score
    if strategy in {"patchcore_reweight", "patchcore-reweight", "reweight"}:
        shifted = values - max_score
        weights = np.exp(shifted)
        max_softmax = float(1.0 / np.maximum(weights.sum(), 1e-12))
        return max_score * (1.0 - max_softmax)
    if strategy in {"topk_mean", "top-k-mean"}:
        top_k = max(1, min(values.size, int(get(config, "scoring.top_k", 5))))
        return float(np.mean(np.partition(values, values.size - top_k)[-top_k:]))
    raise ValueError(f"Unknown image score strategy: {strategy}")


def maybe_extract(
    records,
    split: str,
    category: str,
    config: dict[str, Any],
    model: torch.nn.Module,
    device: torch.device,
    cache_root: Path,
    force: bool,
) -> FeatureSet:
    path = cache_root / f"{category}_{split}_{cache_key(config)}.npz"
    if bool(get(config, "cache.enabled", True)) and path.exists() and not force:
        return load_feature_set(path)
    feature_set = extract_features(
        records=records,
        model=model,
        image_size=int(get(config, "dataset.image_size", 224)),
        batch_size=int(get(config, "dataset.batch_size", 8)),
        device=device,
        augmentation=get(config, "dataset.train_augmentation", {}) if split == "train" else None,
        preprocessing=get(config, "dataset.preprocessing", {}),
        seed=int(get(config, "seed", 42)),
    )
    if bool(get(config, "cache.enabled", True)):
        save_feature_set(path, feature_set)
    return feature_set


def evaluate_category(
    category: str,
    config: dict[str, Any],
    model: torch.nn.Module,
    device: torch.device,
    cache_root: Path,
    output_root: Path,
    force: bool,
) -> dict[str, Any]:
    dataset_root = resolve_path(config, "dataset.root")
    records = load_category(dataset_root, category)
    train_features = maybe_extract(records.train, "train", category, config, model, device, cache_root, force)
    test_features = maybe_extract(records.test, "test", category, config, model, device, cache_root, force)

    memory_config = dict(get(config, "memory", {}))
    memory_config.setdefault("seed", int(get(config, "seed", 42)))
    train_feature_image_count = int(len(train_features.labels))
    memory_started = time.perf_counter()
    memory_bank = build_memory_bank(train_features.features, memory_config, offsets=train_features.offsets)
    memory_seconds = time.perf_counter() - memory_started
    # MemoryBank owns the selected feature array.  Do not retain the full training
    # feature set while evaluating a large test split (for example AeBAD-S).
    del train_features
    gc.collect()

    retrieval_config = dict(get(config, "retrieval", {}))
    retrieval_config.setdefault("seed", int(get(config, "seed", 42)))
    retrieval_config.setdefault("device", str(device))
    index_started = time.perf_counter()
    retriever = build_retriever(memory_bank.features, retrieval_config)
    index_seconds = time.perf_counter() - index_started

    scores: list[float] = []
    score_maps: list[np.ndarray] = []
    search_seconds = 0.0
    candidate_recall: list[float] = []
    metric_image_size = int(get(config, "metrics.image_size", 0))
    labels = test_features.labels
    original_sizes = test_features.original_sizes
    for image_index in range(len(records.test)):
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

    # Keep only compact labels/size metadata for metric computation.  The patch
    # features themselves can occupy several GB on AeBAD-S.
    if metric_image_size > 0:
        metric_sizes = np.full((len(records.test), 2), metric_image_size, dtype=np.int64)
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
    result: dict[str, Any] = {
        "category": category,
        "dataset": str(get(config, "dataset.name", "MVTec AD")),
        "backbone": str(get(config, "backbone.name", "wide_resnet50_2")),
        "backbone_layers": list(get(config, "backbone.layers", ["layer2", "layer3"])),
        "feature_extraction_device": str(device),
        "train_image_count": int(len(records.train)),
        "train_feature_image_count": train_feature_image_count,
        "train_augmentation": dict(get(config, "dataset.train_augmentation", {})),
        "preprocessing": dict(get(config, "dataset.preprocessing", {})),
        "test_image_count": int(len(records.test)),
        "test_normal_image_count": int(np.sum(labels == 0)),
        "test_anomaly_image_count": int(np.sum(labels == 1)),
        "evaluation": "Test labels are used only for final metrics",
        "image_score_strategy": str(get(config, "scoring.image_strategy", "max")),
        "memory_strategy": memory_bank.strategy,
        "memory_selection_approximate": bool(memory_config.get("approximate", False)),
        "memory_selection_pool_size": int(memory_config.get("pool_size", memory_bank.source_size)),
        "memory_selection_count": int(memory_config.get("selection_count", len(memory_bank.features))),
        "retrieval_strategy": str(retrieval_config.get("strategy", "brute")),
        "train_patch_count": int(memory_bank.source_size),
        "memory_patch_count": int(len(memory_bank.features)),
        "memory_compression_ratio": float(len(memory_bank.features) / memory_bank.source_size),
        "memory_build_seconds": float(memory_seconds),
        "index_build_seconds": float(index_seconds),
        "search_seconds_total": float(search_seconds),
        "search_seconds_per_image": float(search_seconds / len(records.test)),
        "candidate_bank_fraction": float(np.mean(candidate_recall)),
        "memory_mb_float32": float(memory_bank.features.nbytes / 1024**2),
        "metric_image_size": metric_image_size if metric_image_size > 0 else "original",
        **metric_result,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / f"{category}.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a configurable PatchCore experiment")
    parser.add_argument("--config", default="configs/patchcore_full.yaml")
    parser.add_argument("--category", default=None, help="Run one category; default uses config/all categories")
    parser.add_argument("--device", default=None, help="Override device, for example cpu or cuda")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument("--run-name", default=None, help="Override output run name")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config value, for example --set memory.ratio=0.05. Can be used multiple times.",
    )
    parser.add_argument("--force-extract", action="store_true", help="Ignore cached features")
    args = parser.parse_args()

    config = load_config(args.config)
    apply_overrides(config, args.overrides)
    if args.seed is not None:
        config["seed"] = args.seed
    if args.run_name is not None:
        config.setdefault("output", {})["run_name"] = args.run_name
    seed = int(get(config, "seed", 42))
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = choose_device(args.device or str(get(config, "device", "auto")))
    dataset_root = resolve_path(config, "dataset.root")
    torch.hub.set_dir(str(resolve_path(config, "cache.torch_home")))
    configured_categories = get(config, "dataset.categories", "all")
    if args.category:
        categories = [args.category]
    elif configured_categories == "all":
        categories = list_categories(dataset_root)
    else:
        categories = list(configured_categories)

    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Categories: {', '.join(categories)}")
    model = build_backbone(get(config, "backbone", {}), device)
    cache_root = resolve_path(config, "cache.dir")
    output_root = resolve_path(config, "output.dir")
    run_name = str(get(config, "output.run_name", "default"))
    run_root = output_root / run_name
    results = [
        evaluate_category(category, config, model, device, cache_root, run_root, args.force_extract)
        for category in categories
    ]
    aggregate = {
        "config": str(Path(args.config).resolve()),
        "device": str(device),
        "categories": categories,
        "mean": {
            key: float(np.nanmean([row[key] for row in results]))
            for key in ["image_auroc", "pixel_auroc", "pro", "memory_compression_ratio", "search_seconds_per_image"]
        },
        "per_category": results,
    }
    run_root.mkdir(parents=True, exist_ok=True)
    with (run_root / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(aggregate, handle, ensure_ascii=False, indent=2)
    with (run_root / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps(aggregate["mean"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
