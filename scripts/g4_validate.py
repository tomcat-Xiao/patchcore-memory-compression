# -*- coding: utf-8 -*-
"""G4 结果有效性自检：打印消融表，检测“完全相同/两两一样”的异常。

判定：同一预算下，任意两个变体的 (image, pixel, pro) 完全相等 → 视为覆盖未生效。
输出 results/g4_ablation.csv、G4_VALID.txt（PASS/FAIL 与重复组）。
"""
from __future__ import annotations

import csv
import itertools
import json
import os
import re
import time

REV_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REV_ROOT, "outputs")
RESULTS = os.path.join(REV_ROOT, "results")
LOGS = os.path.join(REV_ROOT, "logs")
PAT = re.compile(r"^g4_(v_[a-z_]+|random|coreset)_r(010|001)_s42$")


def main():
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    rows = []
    for name in sorted(os.listdir(OUT)):
        match = PAT.match(name)
        if not match:
            continue
        path = os.path.join(OUT, name, "summary.json")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        mean = payload.get("mean", {})
        rows.append({"ratio": match.group(2), "variant": match.group(1),
                     "image_auroc": mean.get("image_auroc"),
                     "pixel_auroc": mean.get("pixel_auroc"),
                     "pro": mean.get("pro")})
    rows.sort(key=lambda r: (r["ratio"], r["variant"]))

    duplicates = []
    for ratio, group in itertools.groupby(rows, key=lambda r: r["ratio"]):
        items = list(group)
        for left, right in itertools.combinations(items, 2):
            if (left["image_auroc"], left["pixel_auroc"], left["pro"]) == (
                    right["image_auroc"], right["pixel_auroc"], right["pro"]):
                duplicates.append("%s: %s == %s (%.4f)" % (ratio, left["variant"], right["variant"],
                                                           left["image_auroc"] or -1))

    with open(os.path.join(RESULTS, "g4_ablation.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ratio", "variant", "image_auroc", "pixel_auroc", "pro"])
        writer.writeheader()
        writer.writerows(rows)

    status = "PASS" if not duplicates else "FAIL"
    lines = ["%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), status)]
    lines += ["dup: " + item for item in duplicates]
    text = "\n".join(lines)
    print(text, flush=True)
    with open(os.path.join(REV_ROOT, "G4_VALID.txt"), "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    with open(os.path.join(LOGS, "g4_validate.log"), "a", encoding="utf-8") as handle:
        handle.write(text + "\n")


if __name__ == "__main__":
    main()
