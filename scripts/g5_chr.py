# -*- coding: utf-8 -*-
"""DeLong 配对检验：Ours(10%) vs Coreset+HardRefill(10%)，种子 42。
逐类 DeLong + Stouffer 合并 + 2000 次类别 bootstrap，口径与 g5_stats.py 一致。
"""
from __future__ import annotations

import csv
import glob
import os

import numpy as np
from scipy import stats as scipy_stats
from sklearn.metrics import roc_auc_score

REV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REV, "results")
DATASETS = ("mvtec", "visa", "mpdd")
DIRS = {
    "ours": os.path.join(REV, "outputs", "g1_%s_ours_s42"),
    "chr": os.path.join(REV, "outputs", "ch10_%s_coreset_refill_s42"),
}


def load(path):
    per = {}
    for p in sorted(glob.glob(os.path.join(path, "*_scores.npz"))):
        cat = os.path.basename(p).replace("_scores.npz", "")
        with np.load(p) as z:
            per[cat] = (z["image_scores"].astype(np.float64), z["image_labels"].astype(np.int32))
    return per


def _midrank(v):
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(len(v), dtype=np.float64)
    sv = v[order]
    i = 0
    while i < len(v):
        j = i
        while j < len(v) and sv[j] == sv[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1
        i = j
    return ranks


def delong_pair(labels, a, b):
    pos = labels == 1
    m, n = int(pos.sum()), int((~pos).sum())
    if m < 2 or n < 2:
        return float("nan"), float("nan"), float("nan")
    tx, ty = _midrank(a), _midrank(b)
    tz = _midrank(np.concatenate([a, b]))
    auc_a = (tx[pos].sum() - m * (m + 1) / 2) / (m * n)
    auc_b = (ty[pos].sum() - m * (m + 1) / 2) / (m * n)
    tz_a, tz_b = tz[:len(a)], tz[len(a):]
    v01_a = (tx[pos] - tz_a[pos]) / n
    v10_a = 1 - (tx[~pos] - tz_a[~pos]) / m
    v01_b = (ty[pos] - tz_b[pos]) / n
    v10_b = 1 - (ty[~pos] - tz_b[~pos]) / m
    s01 = np.cov(np.vstack([v01_a, v01_b]))
    s10 = np.cov(np.vstack([v10_a, v10_b]))
    var = (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / m + (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / n
    if var <= 0:
        return float(auc_a), float(auc_b), float("nan")
    z = (auc_a - auc_b) / np.sqrt(var)
    return float(auc_a), float(auc_b), float(2 * scipy_stats.norm.sf(abs(z)))


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(42)
    rows = []
    for ds in DATASETS:
        a = load(DIRS["ours"] % ds)
        b = load(DIRS["chr"] % ds)
        cats = sorted(set(a) & set(b))
        diffs, zs = [], []
        sig_pos = 0
        for c in cats:
            auc_o, auc_c, p = delong_pair(a[c][1], a[c][0], b[c][0])
            d = auc_o - auc_c
            diffs.append(d)
            if p == p and d != 0:
                zs.append(np.sign(d) * scipy_stats.norm.isf(p / 2))
                if p < 0.05 and d > 0:
                    sig_pos += 1
        diffs = np.asarray(diffs)
        boot = [float(np.mean(rng.choice(diffs, size=len(diffs), replace=True))) for _ in range(2000)]
        tz = float(np.sum(zs) / np.sqrt(len(zs))) if zs else float("nan")
        p_comb = float(2 * scipy_stats.norm.sf(abs(tz))) if tz == tz else float("nan")
        ours_macro = float(np.mean([roc_auc_score(a[c][1], a[c][0]) for c in cats]))
        chr_macro = float(np.mean([roc_auc_score(b[c][1], b[c][0]) for c in cats]))
        rows.append({"dataset": ds, "auc_ours": ours_macro, "auc_chr": chr_macro,
                     "diff": float(diffs.mean()), "ci_low": float(np.percentile(boot, 2.5)),
                     "ci_high": float(np.percentile(boot, 97.5)), "p": p_comb,
                     "n_cat": len(cats), "n_sig_pos": sig_pos,
                     "wins": int((diffs > 0).sum())})
        print(rows[-1], flush=True)

    with open(os.path.join(OUT, "g5_chr.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", os.path.join(OUT, "g5_chr.csv"))


if __name__ == "__main__":
    main()
