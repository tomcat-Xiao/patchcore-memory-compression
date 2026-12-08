# -*- coding: utf-8 -*-
"""批 A 结果汇总：master 明细、mean±std 汇总、G0 与原日志对照。

用法（在远程执行）：
  python scripts/aggregate_rev.py --rev . --orig . --out results
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

RUN_RE = re.compile(r"^(g0|g1)_(mvtec|visa|mpdd)_(full|random|coreset|ours)_s(\d+)$")
METRICS = [
    ("image_auroc", "Image AUROC"),
    ("pixel_auroc", "Pixel AUROC"),
    ("pro", "PRO"),
    ("memory_mb_float32", "Memory(MB)"),
    ("search_seconds_per_image_median", "Search(s/img, median)"),
    ("memory_build_seconds", "Build(s)"),
]
ORIG_RUNS = {
    "mvtec": {
        "full": "ablation_full_gpu",
        "random": "compression_random_r010_gpu",
        "coreset": "compression_coreset_r010_gpu",
        "ours": "compression_ours_r010_gpu",
    },
    "visa": {
        "full": "visa_main_full_gpu",
        "random": "visa_main_random_gpu",
        "coreset": "visa_main_coreset_gpu",
        "ours": "visa_main_ours_gpu",
    },
    "mpdd": {
        "full": "mpdd_full_gpu",
        "random": "mpdd_random_10_gpu",
        "coreset": "mpdd_coreset_10_gpu",
        "ours": "mpdd_ours_10_gpu",
    },
}


def load_rows(run_dir):
    summary = run_dir / "summary.json"
    if not summary.exists():
        return None
    with summary.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rev", default=".")
    parser.add_argument("--orig", default=".")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    rev = Path(args.rev)
    orig = Path(args.orig)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    master = []
    runs = {}
    for run_dir in sorted((rev / "outputs").glob("g*")):
        match = RUN_RE.match(run_dir.name)
        if not match:
            continue
        phase, dataset, method, seed = match.groups()
        data = load_rows(run_dir)
        if data is None:
            continue
        runs[(phase, dataset, method, int(seed))] = data
        for row in data.get("per_category", []):
            master.append({
                "phase": phase,
                "dataset": dataset,
                "method": method,
                "seed": int(seed),
                "category": row.get("category"),
                "image_auroc": row.get("image_auroc"),
                "pixel_auroc": row.get("pixel_auroc"),
                "pro": row.get("pro"),
                "memory_mb_float32": row.get("memory_mb_float32"),
                "search_seconds_per_image_median": row.get("search_seconds_per_image_median", row.get("search_seconds_per_image")),
                "memory_build_seconds": row.get("memory_build_seconds"),
                "memory_patch_count": row.get("memory_patch_count"),
                "train_patch_count": row.get("train_patch_count"),
                "test_image_count": row.get("test_image_count"),
            })

    with (out / "batchA_master.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(master[0].keys()) if master else ["phase"])
        writer.writeheader()
        writer.writerows(master)

    # mean±std：先在每 seed 内对类别取宏平均，再跨 seed 统计
    per_seed = defaultdict(dict)  # (dataset, method, seed) -> {metric: value}
    for (phase, dataset, method, seed), data in runs.items():
        mean = data.get("mean", {})
        values = {
            "image_auroc": mean.get("image_auroc"),
            "pixel_auroc": mean.get("pixel_auroc"),
            "pro": mean.get("pro"),
            "memory_mb_float32": mean.get("memory_mb_float32", np.nan),
            "search_seconds_per_image_median": data.get("mean_median_search", mean.get("search_seconds_per_image")),
            "memory_build_seconds": np.nanmean([r["memory_build_seconds"] for r in data.get("per_category", [])]),
        }
        key = (dataset, method, seed)
        if phase == "g0" and key in per_seed:
            continue  # G1 优先
        per_seed[key][phase] = values

    summary_rows = []
    for dataset in ("mvtec", "visa", "mpdd"):
        for method in ("full", "random", "coreset", "ours"):
            seeds = sorted({seed for (ds, m, seed) in per_seed if ds == dataset and m == method})
            if not seeds:
                continue
            for metric, label in METRICS:
                vals = []
                used = []
                for seed in seeds:
                    phases = per_seed[(dataset, method, seed)]
                    block = phases.get("g1") or phases.get("g0")
                    if block is None:
                        continue
                    value = block.get(metric)
                    if value is None or (isinstance(value, float) and np.isnan(value)):
                        continue
                    vals.append(float(value))
                    used.append(seed)
                if not vals:
                    continue
                summary_rows.append({
                    "dataset": dataset,
                    "method": method,
                    "metric": metric,
                    "label": label,
                    "n_seeds": len(vals),
                    "seeds": ",".join(str(s) for s in used),
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                })

    with (out / "batchA_summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "method", "metric", "label", "n_seeds", "seeds", "mean", "std", "min", "max"])
        writer.writeheader()
        writer.writerows(summary_rows)

    # G0 与原日志对照
    compare = []
    for dataset, mapping in ORIG_RUNS.items():
        for method, orig_name in mapping.items():
            key = ("g0", dataset, method, 42)
            g0 = runs.get(key)
            orig_path = orig / "outputs" / orig_name / "summary.json"
            if g0 is None or not orig_path.exists():
                compare.append({"dataset": dataset, "method": method, "status": "missing",
                                "orig_run": orig_name})
                continue
            with orig_path.open("r", encoding="utf-8") as handle:
                old = json.load(handle)
            for metric in ("image_auroc", "pixel_auroc", "pro"):
                new_value = g0["mean"].get(metric)
                old_value = old["mean"].get(metric)
                delta = (new_value - old_value) * 100 if (new_value is not None and old_value is not None) else None
                compare.append({
                    "dataset": dataset,
                    "method": method,
                    "orig_run": orig_name,
                    "status": "ok",
                    "metric": metric,
                    "original": old_value,
                    "g0_rerun": new_value,
                    "delta_pp": delta,
                })
    fields = ["dataset", "method", "orig_run", "status", "metric", "original", "g0_rerun", "delta_pp"]
    with (out / "g0_vs_original.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(compare)

    print("master rows:", len(master))
    print("summary rows:", len(summary_rows))
    print("compare rows:", len(compare))
    print("out:", out)


if __name__ == "__main__":
    main()
