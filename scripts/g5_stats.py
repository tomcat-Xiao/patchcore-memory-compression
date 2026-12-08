# -*- coding: utf-8 -*-
"""G5：逐类别 DeLong 配对检验 + 跨类别 Stouffer 合并 + 类别 bootstrap 置信区间。

注意：不同类别的异常分数不可直接拼接，因此 AUC 与检验都在类内进行，
再按类别宏平均（与主表口径一致）。
输出：results/g5_stats.csv、results/g5_sign_test.csv、logs/g5_stats.log
"""
from __future__ import annotations

import csv
import glob
import os
import time

import numpy as np
from scipy import stats as scipy_stats
from sklearn.metrics import roc_auc_score

REV_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REV_ROOT, "results")
LOGS = os.path.join(REV_ROOT, "logs")
METHODS = ("full", "random", "coreset", "ours")
DATASETS = ("mvtec", "visa", "mpdd")


def log(message):
    line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), message)
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "g5_stats.log"), "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def load_dataset(dataset, method):
    root = os.path.join(REV_ROOT, "outputs", "g1_%s_%s_s42" % (dataset, method))
    per_category = {}
    for path in sorted(glob.glob(os.path.join(root, "*_scores.npz"))):
        category = os.path.basename(path).replace("_scores.npz", "")
        with np.load(path) as payload:
            per_category[category] = (payload["image_scores"].astype(np.float64),
                                      payload["image_labels"].astype(np.int32))
    return per_category


def _midrank(values):
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    i = 0
    while i < len(values):
        j = i
        while j < len(values) and sorted_values[j] == sorted_values[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1
        i = j
    return ranks


def delong_pair(labels, scores_a, scores_b):
    positive = labels == 1
    m, n = int(positive.sum()), int((~positive).sum())
    if m < 2 or n < 2:
        return float("nan"), float("nan"), float("nan")
    a, b = scores_a, scores_b
    tx, ty = _midrank(a), _midrank(b)
    tz = _midrank(np.concatenate([a, b]))
    auc_a = (tx[positive].sum() - m * (m + 1) / 2) / (m * n)
    auc_b = (ty[positive].sum() - m * (m + 1) / 2) / (m * n)
    tz_a, tz_b = tz[:len(a)], tz[len(a):]
    v01_a = (tx[positive] - tz_a[positive]) / n
    v10_a = 1 - (tx[~positive] - tz_a[~positive]) / m
    v01_b = (ty[positive] - tz_b[positive]) / n
    v10_b = 1 - (ty[~positive] - tz_b[~positive]) / m
    s01 = np.cov(np.vstack([v01_a, v01_b]))
    s10 = np.cov(np.vstack([v10_a, v10_b]))
    var = (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / m + (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / n
    if var <= 0:
        return float(auc_a), float(auc_b), float("nan")
    z = (auc_a - auc_b) / np.sqrt(var)
    return float(auc_a), float(auc_b), float(2 * scipy_stats.norm.sf(abs(z)))


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, sign_rows = [], []
    rng = np.random.default_rng(42)
    for dataset in DATASETS:
        data = {}
        for method in METHODS:
            parts = load_dataset(dataset, method)
            if parts:
                data[method] = parts
        if "ours" not in data:
            log("[skip] %s 无 ours 分数" % dataset)
            continue
        categories = sorted(set.intersection(*[set(parts) for parts in data.values()]))
        log("[dataset] %s categories=%d" % (dataset, len(categories)))
        ours_macro = float(np.mean([roc_auc_score(data["ours"][c][1], data["ours"][c][0]) for c in categories]))
        for ref in ("random", "coreset", "full"):
            if ref not in data:
                continue
            ref_macro = float(np.mean([roc_auc_score(data[ref][c][1], data[ref][c][0]) for c in categories]))
            diffs, z_scores, ref_aucs = [], [], []
            significant = 0
            for category in categories:
                auc_ours, auc_ref, p_value = delong_pair(data["ours"][category][1],
                                                         data["ours"][category][0],
                                                         data[ref][category][0])
                diff = auc_ours - auc_ref
                diffs.append(diff)
                ref_aucs.append(auc_ref)
                if p_value == p_value and diff != 0:
                    z_scores.append(np.sign(diff) * scipy_stats.norm.isf(p_value / 2))
                    if p_value < 0.05 and diff > 0:
                        significant += 1
            diffs = np.asarray(diffs)
            boot = [float(np.mean(rng.choice(diffs, size=len(diffs), replace=True))) for _ in range(2000)]
            total_z = float(np.sum(z_scores) / np.sqrt(len(z_scores))) if z_scores else float("nan")
            p_combined = float(2 * scipy_stats.norm.sf(abs(total_z))) if total_z == total_z else float("nan")
            rows.append({"dataset": dataset, "ref": ref,
                         "auc_ours_macro": ours_macro, "auc_ref_macro": float(np.mean(ref_aucs)),
                         "diff_macro": float(diffs.mean()),
                         "ci_low": float(np.percentile(boot, 2.5)), "ci_high": float(np.percentile(boot, 97.5)),
                         "p_stouffer": p_combined, "n_sig_positive": significant,
                         "n_categories": len(categories)})
            wins = sum(1 for diff in diffs if diff > 0)
            sign_rows.append({"dataset": dataset, "ref": ref, "n_categories": len(diffs), "wins": wins,
                              "p_sign": float(scipy_stats.binomtest(wins, len(diffs), 0.5).pvalue)})
            log("[ref] %s vs %s diff=%+.4f CI[%+.4f,%+.4f] p=%.3g sig+=%d/%d"
                % (dataset, ref, diffs.mean(), rows[-1]["ci_low"], rows[-1]["ci_high"], p_combined,
                   significant, len(categories)))

    with open(os.path.join(OUT, "g5_stats.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(OUT, "g5_sign_test.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sign_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sign_rows)
    log("[done] rows=%d" % len(rows))
    with open(os.path.join(REV_ROOT, "G5_DONE.txt"), "w", encoding="utf-8") as handle:
        handle.write("G5_DONE %s\n" % time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
