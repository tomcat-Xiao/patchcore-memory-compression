# -*- coding: utf-8 -*-
"""从已完成的 g1_* run 直接汇总主表：每数据集每方法 Image/Pixel/PRO 的 mean±std（跨种子）。"""
import json
import os
import re
from collections import defaultdict

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
PAT = re.compile(r"^g1_(mvtec|visa|mpdd)_(full|random|coreset|ours)_s(\d+)$")
METRICS = ("image_auroc", "pixel_auroc", "pro")

data = defaultdict(lambda: defaultdict(list))
for name in sorted(os.listdir(OUT)):
    match = PAT.match(name)
    if not match:
        continue
    path = os.path.join(OUT, name, "summary.json")
    if not os.path.exists(path):
        continue
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    mean = payload.get("mean", {})
    for metric in METRICS:
        value = mean.get(metric)
        if value is not None and value == value:
            data[(match.group(1), match.group(2))][metric].append(float(value))

print("dataset method n  image_auroc  pixel_auroc  pro")
for key in sorted(data):
    dataset, method = key
    row = []
    for metric in METRICS:
        values = np.asarray(data[key][metric], dtype=float)
        row.append("%.4f±%.4f" % (values.mean(), values.std(ddof=1) if values.size > 1 else 0.0))
    print("%-6s %-8s %2d  %s  %s  %s" % (dataset, method, len(data[key]["image_auroc"]), row[0], row[1], row[2]))

print("\nOurs - Random / Ours - Coreset (image_auroc, 均值差):")
for dataset in ("mvtec", "visa", "mpdd"):
    ours = np.asarray(data[(dataset, "ours")]["image_auroc"])
    random_values = np.asarray(data[(dataset, "random")]["image_auroc"])
    coreset = np.asarray(data[(dataset, "coreset")]["image_auroc"])
    if ours.size and random_values.size and coreset.size:
        print("%-6s ours-random=%+.4f  ours-coreset=%+.4f  (n=%d/%d/%d)" % (
            dataset, ours.mean() - random_values.mean(), ours.mean() - coreset.mean(),
            ours.size, random_values.size, coreset.size))
