# -*- coding: utf-8 -*-
"""Coreset+HardRefill @ r=0.10，三数据集 × 5 种子（42–46）批量驱动。

在装有实验环境的机器上运行（需存在 the Python environment 与 the repository root）：
    python run_chr10.py --dry-run          # 只打印命令
    python run_chr10.py --datasets mvtec   # 先跑一个数据集
    python run_chr10.py                    # 三个数据集全跑

产物：the repository root\\outputs\\ch10_<dataset>_coreset_refill_s<seed>\\summary.csv
      the repository root\\logs\\ch10.log
命令构造沿用 g1pct_driver.py（同一 rev_run_ext.py 与同一 set 覆盖项），
只把 memory.ratio 改为 0.10，并新增 VisA。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

PY = sys.executable
REV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = REV
OUT = os.path.join(REV, "outputs")
LOGS = os.path.join(REV, "logs")

DATA = {
    "mvtec": os.path.join(REV, "mvtec_anomaly_detection"),
    "mpdd": os.path.join(REV, "MPDD", "MPDD"),
    # VisA 实际路径（该机为 VisA_20220922）
    "visa": os.path.join(REV, "VisA_20220922"),
}

CFG = {
    "mvtec": os.path.join(REV, "configs", "g4b_coreset_refill.yaml"),
    "mpdd": os.path.join(REV, "configs", "g4b_coreset_refill.yaml"),
    "visa": os.path.join(REV, "configs", "g4b_coreset_refill.yaml"),
}

COMMON = [
    "output.dir=" + OUT,
    "cache.dir=" + os.path.join(REV, "cache"),
    "cache.torch_home=" + os.path.join(REV, "torch_cache"),
]
CORESET_EXTRA = [
    "memory.approximate=true",
    "memory.pool_size=8192",
    "memory.selection_count=2048",
    "memory.selection_dim=64",
]

RATIO = 0.10
SEEDS = list(range(42, 47))


def log(msg):
    os.makedirs(LOGS, exist_ok=True)
    line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(os.path.join(LOGS, "ch10.log"), "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def tasks(datasets):
    out = []
    for ds in datasets:
        for seed in SEEDS:
            name = "ch10_%s_coreset_refill_s%d" % (ds, seed)
            out.append((name, ds, seed))
    return out


def command(name, ds, seed):
    cmd = [PY, os.path.join(REV, "tools", "rev_run_ext.py"),
           "--config", CFG[ds],
           "--run-name", name,
           "--output-dir", OUT,
           "--seed", str(seed),
           "--fast-pro", "--timing-repeats", "1",
           "--set", "dataset.root=" + DATA[ds],
           "--set", "memory.ratio=%s" % RATIO]
    for item in COMMON:
        cmd += ["--set", item]
    for item in CORESET_EXTRA:
        cmd += ["--set", item]
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="mvtec,mpdd,visa")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--visa-root", default=None)
    args = ap.parse_args()

    if args.visa_root:
        DATA["visa"] = args.visa_root

    ds_list = [s.strip() for s in args.datasets.split(",") if s.strip()]
    pending = []
    for name, ds, seed in tasks(ds_list):
        if os.path.exists(os.path.join(OUT, name, "summary.csv")):
            log("[skip] " + name)
        else:
            pending.append((name, ds, seed))

    log("[plan] ratio=%.2f datasets=%s pending=%d workers=%d"
        % (RATIO, ds_list, len(pending), args.workers))

    if args.dry_run:
        for name, ds, seed in pending:
            print(" ".join(command(name, ds, seed)))
        return 0

    running = []
    while pending or running:
        while pending and len(running) < args.workers:
            name, ds, seed = pending.pop(0)
            cmd = command(name, ds, seed)
            log("[start] " + name)
            fh = open(os.path.join(LOGS, name + ".log"), "w", encoding="utf-8", errors="replace")
            running.append((name, subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT),
                            fh, time.time()))
        time.sleep(5)
        for item in list(running):
            name, proc, fh, started = item
            code = proc.poll()
            if code is None:
                continue
            fh.close()
            running.remove(item)
            log("[end ] %s code=%s %.0fs" % (name, code, time.time() - started))
            if code != 0:
                with open(os.path.join(LOGS, "ch10_errors.txt"), "a", encoding="utf-8") as fh2:
                    fh2.write("%s code=%s\n" % (name, code))
    log("[done] all tasks finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
