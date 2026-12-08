# -*- coding: utf-8 -*-
"""1% 预算 5 种子（另加 5% 交叉点）批量驱动，3 并发。"""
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
MVTEC = os.path.join(REV, "mvtec_anomaly_detection")
MPDD = os.path.join(REV, "MPDD", "MPDD")

CFG = {
    "mvtec": {
        "full": os.path.join(ROOT, "configs/ablation_ours_gpu.yaml"),
        "random": os.path.join(ROOT, "configs/ablation_random_gpu.yaml"),
        "coreset": os.path.join(ROOT, "configs/ablation_coreset_gpu.yaml"),
        "coreset_refill": os.path.join(REV, "configs", "g4b_coreset_refill.yaml"),
    },
    "mpdd": {
        "full": os.path.join(ROOT, "configs/mpdd_ours_10_gpu.yaml"),
        "random": os.path.join(ROOT, "configs/mpdd_random_10_gpu.yaml"),
        "coreset": os.path.join(ROOT, "configs/mpdd_coreset_10_gpu.yaml"),
        "coreset_refill": os.path.join(REV, "configs", "g4b_coreset_refill.yaml"),
    },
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


def log(msg):
    line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(os.path.join(LOGS, "g1pct.log"), "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def build(phase):
    tasks = []
    root = MVTEC if phase == "mvtec" else MPDD
    plan = [(0.01, "r001", ["full", "coreset_refill", "coreset", "random"])]
    if phase == "mvtec":
        plan.append((0.05, "r005", ["full", "coreset_refill"]))
    for ratio, tag, methods in plan:
        for method in methods:
            for seed in range(42, 47):
                tasks.append(("g1pct_%s_%s_%s_s%d" % (phase, method, tag, seed),
                              method, root, ratio, seed))
    return tasks


def command(task):
    name, method, root, ratio, seed = task
    cmd = [PY, os.path.join(REV, "tools", "rev_run_ext.py"),
           "--config", CFG["mvtec" if "mvtec" in name else "mpdd"][method],
           "--run-name", name, "--output-dir", OUT, "--seed", str(seed),
           "--fast-pro", "--timing-repeats", "1",
           "--set", "dataset.root=" + root,
           "--set", "memory.ratio=%s" % ratio]
    for item in COMMON:
        cmd += ["--set", item]
    if method == "coreset_refill":
        for item in CORESET_EXTRA:
            cmd += ["--set", item]
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="mvtec", choices=("mvtec", "mpdd"))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    tasks = build(args.phase)
    pending = []
    for task in tasks:
        if os.path.exists(os.path.join(OUT, task[0], "summary.csv")):
            log("[skip] " + task[0])
        else:
            pending.append(task)
    log("[plan] phase=%s pending=%d workers=%d" % (args.phase, len(pending), args.workers))
    running = []
    while pending or running:
        while pending and len(running) < args.workers:
            task = pending.pop(0)
            cmd = command(task)
            log("[start] " + task[0])
            fh = open(os.path.join(LOGS, task[0] + ".log"), "w", encoding="utf-8", errors="replace")
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
            running.append((task, proc, fh, time.time()))
        time.sleep(5)
        for item in list(running):
            task, proc, fh, started = item
            code = proc.poll()
            if code is None:
                continue
            fh.close()
            running.remove(item)
            log("[end ] %s code=%s %.0fs" % (task[0], code, time.time() - started))
            if code != 0:
                with open(os.path.join(LOGS, "g1pct_errors.txt"), "a", encoding="utf-8") as fh2:
                    fh2.write("%s code=%s\n" % (task[0], code))
    marker = os.path.join(REV, "G1PCT_%s_DONE.txt" % args.phase.upper())
    with open(marker, "w", encoding="utf-8") as fh:
        fh.write("done %s\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
    log("[all done] " + marker)


if __name__ == "__main__":
    main()
