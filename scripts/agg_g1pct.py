# -*- coding: utf-8 -*-
"""聚合 g1pct_* 运行结果：跨种子统计 + 种子 42 逐类 DeLong。

输出 results/g1pct_agg.json
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np
from scipy import stats as sps
from sklearn.metrics import roc_auc_score

REV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.path.join(REV, "outputs")
RES = os.path.join(REV, "results")
PAT = re.compile(r"^g1pct_(mvtec|mpdd)_(coreset_refill|coreset|random|full)_(r\d{3})_s(\d+)$")


def midrank(values):
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sv = values[order]
    i = 0
    while i < len(values):
        j = i
        while j < len(values) and sv[j] == sv[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1
        i = j
    return ranks


def delong_pair(labels, sa, sb):
    pos = labels == 1
    m, n = int(pos.sum()), int((~pos).sum())
    if m < 2 or n < 2:
        return float("nan"), float("nan"), float("nan")
    a, b = sa, sb
    tx, ty = midrank(a), midrank(b)
    tz = midrank(np.concatenate([a, b]))
    auc_a = (tx[pos].sum() - m * (m + 1) / 2) / (m * n)
    auc_b = (ty[pos].sum() - m * (m + 1) / 2) / (m * n)
    za, zb = tz[:len(a)], tz[len(a):]
    v01a = (tx[pos] - za[pos]) / n
    v10a = 1 - (tx[~pos] - za[~pos]) / m
    v01b = (ty[pos] - zb[pos]) / n
    v10b = 1 - (ty[~pos] - zb[~pos]) / m
    s01 = np.cov(np.vstack([v01a, v01b]))
    s10 = np.cov(np.vstack([v10a, v10b]))
    var = (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / m + (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / n
    if var <= 0:
        return float(auc_a), float(auc_b), float("nan")
    z = (auc_a - auc_b) / np.sqrt(var)
    return float(auc_a), float(auc_b), float(2 * sps.norm.sf(abs(z)))


def main():
    runs = {}
    for name in sorted(os.listdir(OUTD)):
        m = PAT.match(name)
        if not m:
            continue
        spath = os.path.join(OUTD, name, "summary.json")
        if not os.path.exists(spath):
            continue
        phase, method, rtag, seed = m.group(1), m.group(2), m.group(3), int(m.group(4))
        with open(spath, encoding="utf-8") as fh:
            payload = json.load(fh)
        per_cat = {}
        for rec in payload.get("per_category", []):
            per_cat[rec["category"]] = {"image_auroc": rec["image_auroc"],
                                        "pixel_auroc": rec["pixel_auroc"],
                                        "pro": rec["pro"]}
        runs[name] = {"phase": phase, "method": method, "ratio": int(rtag[1:]) / 100.0,
                      "seed": seed, "mean": payload.get("mean", {}), "per_cat": per_cat}

    delong = {}
    for phase in ("mvtec", "mpdd"):
        for ratio in (0.01, 0.05):
            tag = "r001" if abs(ratio - 0.01) < 1e-9 else "r005"
            base = "g1pct_%s_full_%s_s42" % (phase, tag)
            if base not in runs:
                continue
            for ref in ("coreset_refill", "coreset", "random"):
                rname = "g1pct_%s_%s_%s_s42" % (phase, ref, tag)
                if rname not in runs:
                    continue
                dir_a = os.path.join(OUTD, base)
                dir_b = os.path.join(OUTD, rname)
                cats = sorted(os.path.basename(p).replace("_scores.npz", "")
                              for p in glob.glob(os.path.join(dir_a, "*_scores.npz")))
                diffs, zs = [], []
                for cat in cats:
                    pa = os.path.join(dir_a, cat + "_scores.npz")
                    pb = os.path.join(dir_b, cat + "_scores.npz")
                    if not (os.path.exists(pa) and os.path.exists(pb)):
                        continue
                    with np.load(pa) as d:
                        la, sa = d["image_labels"].astype(np.int32), d["image_scores"].astype(np.float64)
                    with np.load(pb) as d:
                        lb, sb = d["image_labels"].astype(np.int32), d["image_scores"].astype(np.float64)
                    _, _, p = delong_pair(la, sa, sb)
                    diff = roc_auc_score(la, sa) - roc_auc_score(lb, sb)
                    diffs.append(diff)
                    if p == p and diff != 0:
                        zs.append(np.sign(diff) * sps.norm.isf(p / 2))
                if not diffs:
                    continue
                diffs = np.asarray(diffs)
                rng = np.random.default_rng(42)
                boot = [float(np.mean(rng.choice(diffs, len(diffs), True))) for _ in range(2000)]
                z = float(np.sum(zs) / np.sqrt(len(zs))) if zs else float("nan")
                wins = int((diffs > 0).sum())
                delong["%s@%s|full_vs_%s" % (phase, tag, ref)] = {
                    "diff_macro": float(diffs.mean()),
                    "ci_low": float(np.percentile(boot, 2.5)),
                    "ci_high": float(np.percentile(boot, 97.5)),
                    "p_stouffer": float(2 * sps.norm.sf(abs(z))) if z == z else float("nan"),
                    "wins": wins, "n_cats": int(len(diffs)),
                    "p_sign": float(sps.binomtest(wins, len(diffs), 0.5).pvalue),
                }

    os.makedirs(RES, exist_ok=True)
    out = os.path.join(RES, "g1pct_agg.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"runs": runs, "delong": delong}, fh, ensure_ascii=False, indent=1)
    print("runs=%d delong=%d -> %s" % (len(runs), len(delong), out))


if __name__ == "__main__":
    main()
