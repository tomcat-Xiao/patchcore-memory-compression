# -*- coding: utf-8 -*-
"""批 A 驱动器（用 Python subprocess 串行执行，避免 PowerShell 管道挂起）。

用法：python the repository root\\batchA.py --phase all|g0|g1
断点续跑：目标目录已有 summary.csv 即跳过。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable
ROOT = REV
REV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REV, "outputs")
LOGS = os.path.join(REV, "logs")
CACHE = os.path.join(REV, "cache")
TORCH_HOME = os.path.join(REV, "torch_cache")
VISA_CATS = "candle,capsules,cashew,chewinggum,fryum,macaroni1,macaroni2,pcb1,pcb2,pcb3,pcb4,pipe_fryum"

MVTEC_CFG = {
    "full": "configs/ablation_full_gpu.yaml",
    "random": "configs/ablation_random_gpu.yaml",
    "coreset": "configs/ablation_coreset_gpu.yaml",
    "ours": "configs/ablation_ours_gpu.yaml",
}
MPDD_CFG = {
    "full": "configs/mpdd_full_gpu.yaml",
    "random": "configs/mpdd_random_10_gpu.yaml",
    "coreset": "configs/mpdd_coreset_10_gpu.yaml",
    "ours": "configs/mpdd_ours_10_gpu.yaml",
}
DATASETS = ("mvtec", "visa", "mpdd")


def log(msg: str) -> None:
    line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(os.path.join(LOGS, "progress.txt"), "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def build_runs(phase: str):
    runs = []
    if phase in ("g0", "all"):
        for ds in DATASETS:
            for method in ("full", "random", "coreset", "ours"):
                runs.append(("g0_%s_%s_s42" % (ds, method), ds, method, 42, 1, False))
    if phase in ("g1", "all"):
        for ds in DATASETS:
            runs.append(("g1_%s_full_s42" % ds, ds, "full", 42, 3, True))
            for seed in range(42, 52):
                runs.append(("g1_%s_random_s%d" % (ds, seed), ds, "random", seed, 5, True))
            for seed in range(42, 47):
                runs.append(("g1_%s_coreset_s%d" % (ds, seed), ds, "coreset", seed, 5, True))
                runs.append(("g1_%s_ours_s%d" % (ds, seed), ds, "ours", seed, 5, True))
    return runs


def run_one(run_name, dataset, method, seed, repeats, use_rev, script=None, fast_pro=False):
    target = Path(OUT) / run_name
    if (target / "summary.csv").exists():
        log("[skip ] %s" % run_name)
        return True
    cfg = (MPDD_CFG if dataset == "mpdd" else MVTEC_CFG)[method]
    log("[start] %s cfg=%s seed=%d rev=%s fast_pro=%s" % (run_name, cfg, seed, use_rev, fast_pro))
    log_path = os.path.join(LOGS, run_name + ".log")
    if use_rev:
        cmd = [PY, script or os.path.join(REV, "tools", "rev_run.py"),
               "--config", os.path.join(ROOT, cfg),
               "--run-name", run_name,
               "--output-dir", OUT,
               "--seed", str(seed),
               "--timing-repeats", str(repeats),
               "--set", "cache.dir=" + CACHE,
               "--set", "cache.torch_home=" + TORCH_HOME]
        if fast_pro:
            cmd.append("--fast-pro")
        if dataset == "visa":
            cmd += ["--set", "dataset.root=./VisA_20220922", "--categories", VISA_CATS]
    else:
        cmd = [PY, "-m", "patchcore_light.run",
               "--config", os.path.join(ROOT, cfg),
               "--device", "cuda",
               "--seed", str(seed),
               "--run-name", run_name,
               "--set", "output.dir=" + OUT,
               "--set", "cache.dir=" + CACHE,
               "--set", "cache.torch_home=" + TORCH_HOME]
        if dataset == "visa":
            cmd += ["--set", "dataset.root=./VisA_20220922"]
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT
    started = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as handle:
        code = subprocess.call(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, env=env)
    elapsed = time.time() - started
    if code != 0:
        log("[FAIL ] %s exit=%d elapsed=%.0fs" % (run_name, code, elapsed))
        with open(os.path.join(LOGS, "errors.txt"), "a", encoding="utf-8") as handle:
            handle.write("%s %s exit=%d\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), run_name, code))
        return False
    log("[done ] %s elapsed=%.0fs" % (run_name, elapsed))
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="all")
    parser.add_argument("--rev-script", default=None)
    parser.add_argument("--fast-pro", action="store_true")
    args = parser.parse_args()
    os.makedirs(LOGS, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    cache_count = len([name for name in os.listdir(CACHE) if name.endswith(".npz")])
    if cache_count < 66:
        log("[ABORT] cache files=%d lt 66" % cache_count)
        return 1
    log("[cache] files=%d dir=%s" % (cache_count, CACHE))
    runs = build_runs(args.phase)
    log("[plan ] phase=%s runs=%d" % (args.phase, len(runs)))
    for run_name, dataset, method, seed, repeats, use_rev in runs:
        run_one(run_name, dataset, method, seed, repeats, use_rev, args.rev_script, args.fast_pro)
    marker = os.path.join(REV, "BATCH_A_DONE.txt")
    with open(marker, "w", encoding="utf-8") as handle:
        handle.write("BATCH_A_DONE %s\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
    log("ALL DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
