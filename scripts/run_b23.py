# -*- coding: utf-8 -*-
"""2%/3% 预算：完整流程 vs Coreset+HardRefill，三数据集，种子 42。
用途：测量两条策略的交叉点，校准 2% 阈值。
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
    "visa": os.path.join(REV, "VisA_20220922"),
}

CFG_OURS = {
    "mvtec": os.path.join(ROOT, "configs/ablation_ours_gpu.yaml"),
    "mpdd": os.path.join(ROOT, "configs/mpdd_ours_10_gpu.yaml"),
    "visa": os.path.join(ROOT, "configs/ablation_ours_gpu.yaml"),
}
CFG_REFILL = os.path.join(REV, "configs", "g4b_coreset_refill.yaml")

COMMON = [
    "output.dir=" + OUT,
    "cache.dir=" + os.path.join(REV, "cache"),
    "cache.torch_home=" + os.path.join(REV, "torch_cache"),
]
REFILL_EXTRA = [
    "memory.approximate=true",
    "memory.pool_size=8192",
    "memory.selection_count=2048",
    "memory.selection_dim=64",
]

RATIOS = (0.02, 0.03)
SEED = 42
METHODS = ("ours", "coreset_refill")


def log(msg):
    os.makedirs(LOGS, exist_ok=True)
    line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(os.path.join(LOGS, "b23.log"), "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def tasks(datasets):
    out = []
    for ds in datasets:
        for ratio in RATIOS:
            for method in METHODS:
                name = "b23_%s_%s_r%03d_s%d" % (ds, method, int(ratio * 1000), SEED)
                out.append((name, ds, method, ratio))
    return out


def command(name, ds, method, ratio):
    cfg = CFG_OURS[ds] if method == "ours" else CFG_REFILL
    cmd = [PY, os.path.join(REV, "tools", "rev_run_ext.py"),
           "--config", cfg, "--run-name", name, "--output-dir", OUT,
           "--seed", str(SEED), "--fast-pro", "--timing-repeats", "1",
           "--set", "dataset.root=" + DATA[ds],
           "--set", "memory.ratio=%s" % ratio]
    for item in COMMON:
        cmd += ["--set", item]
    if method == "coreset_refill":
        for item in REFILL_EXTRA:
            cmd += ["--set", item]
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="mvtec,mpdd,visa")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ds_list = [s.strip() for s in args.datasets.split(",") if s.strip()]
    pending = []
    for t in tasks(ds_list):
        if os.path.exists(os.path.join(OUT, t[0], "summary.csv")):
            log("[skip] " + t[0])
        else:
            pending.append(t)
    log("[plan] ratios=%s datasets=%s pending=%d" % (RATIOS, ds_list, len(pending)))

    if args.dry_run:
        for t in pending:
            print(" ".join(command(*t)))
        return 0

    running = []
    while pending or running:
        while pending and len(running) < args.workers:
            t = pending.pop(0)
            log("[start] " + t[0])
            fh = open(os.path.join(LOGS, t[0] + ".log"), "w", encoding="utf-8", errors="replace")
            running.append((t[0], subprocess.Popen(command(*t), stdout=fh,
                                                  stderr=subprocess.STDOUT), fh, time.time()))
        time.sleep(5)
        for item in list(running):
            name, proc, fh, started = item
            if proc.poll() is None:
                continue
            fh.close()
            running.remove(item)
            log("[end ] %s code=%s %.0fs" % (name, proc.returncode, time.time() - started))
            if proc.returncode != 0:
                with open(os.path.join(LOGS, "b23_errors.txt"), "a", encoding="utf-8") as fh2:
                    fh2.write("%s code=%s\n" % (name, proc.returncode))
    log("[done]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
