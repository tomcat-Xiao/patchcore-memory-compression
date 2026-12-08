# -*- coding: utf-8 -*-
"""MVTec AD 与 VisA：2%/3% 两档补种子 43、44（两种策略），使图 4 三条曲线同口径。

在实验机上以 schtasks 后台运行；已有 summary.csv 的任务自动跳过。
"""
from __future__ import annotations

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
    "mvtec": os.path.join(ROOT, "mvtec_anomaly_detection"),
    "visa": os.path.join(ROOT, "VisA_20220922"),
}
CFG_OURS = os.path.join(ROOT, "configs/ablation_ours_gpu.yaml")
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
SEEDS = (43, 44)
WORKERS = 3


def log(msg):
    os.makedirs(LOGS, exist_ok=True)
    line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(os.path.join(LOGS, "b23_4344.log"), "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    with open(os.path.join(LOGS, "b23_4344_progress.txt"), "w", encoding="utf-8") as fh:
        fh.write(line + "\n")


def run_name(ds, method, ratio, seed):
    return "b23_%s_%s_r%03d_s%d" % (ds, method, int(round(ratio * 1000)), seed)


def command(name, ds, method, ratio, seed):
    cfg = CFG_OURS if method == "ours" else CFG_REFILL
    cmd = [PY, os.path.join(REV, "tools", "rev_run_ext.py"),
           "--config", cfg, "--run-name", name, "--output-dir", OUT,
           "--seed", str(seed), "--fast-pro", "--timing-repeats", "1",
           "--set", "dataset.root=" + DATA[ds],
           "--set", "memory.ratio=%s" % ratio]
    for item in COMMON:
        cmd += ["--set", item]
    if method == "coreset_refill":
        for item in REFILL_EXTRA:
            cmd += ["--set", item]
    return cmd


def tasks():
    out = []
    # 先跑 MVTec，再跑 VisA；每个数据集内按 2%→3%、种子 43→44 交替策略，便于尽早拿到配对点
    for ds in ("mvtec", "visa"):
        for ratio in RATIOS:
            for seed in SEEDS:
                for method in ("ours", "coreset_refill"):
                    out.append((run_name(ds, method, ratio, seed), ds, method, ratio, seed))
    return out


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    pending = []
    for t in tasks():
        if only and only not in t[0]:
            continue
        if os.path.exists(os.path.join(OUT, t[0], "summary.csv")):
            log("[skip] " + t[0])
        else:
            pending.append(t)
    log("[plan] pending=%d workers=%d" % (len(pending), WORKERS))

    running = []
    while pending or running:
        while pending and len(running) < WORKERS:
            t = pending.pop(0)
            log("[start] " + t[0])
            fh = open(os.path.join(LOGS, t[0] + ".log"), "w", encoding="utf-8", errors="replace")
            running.append((t[0], subprocess.Popen(command(*t), stdout=fh,
                                                  stderr=subprocess.STDOUT), fh, time.time()))
        time.sleep(10)
        for item in list(running):
            name, proc, fh, started = item
            if proc.poll() is None:
                continue
            fh.close()
            running.remove(item)
            log("[end ] %s code=%s %.0fs" % (name, proc.returncode, time.time() - started))
            if proc.returncode != 0:
                with open(os.path.join(LOGS, "b23_4344_errors.txt"), "a", encoding="utf-8") as fh2:
                    fh2.write("%s code=%s\n" % (name, proc.returncode))
    log("[done]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
