# -*- coding: utf-8 -*-
"""G4 消融补全驱动器（MVTec，1% 与 10% 两预算，seed 42，快速 PRO）。

所有变体统一用 ablation_ours_gpu.yaml 为基底，仅改密度/边界/补充参数，
确保与主方法参数口径一致；Random/Coreset 在 1% 预算下补跑以补齐表 5。
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

PY = sys.executable
REV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REV, "outputs")
LOGS = os.path.join(REV, "logs")
ORIG_CFG = os.path.join(REV, "configs")
BASE = os.path.join(ORIG_CFG, "ablation_ours_gpu.yaml")
RANDOM_CFG = os.path.join(ORIG_CFG, "ablation_random_gpu.yaml")
CORESET_CFG = os.path.join(ORIG_CFG, "ablation_coreset_gpu.yaml")

COMMON = [
    "output.dir=" + OUT,
    "cache.dir=" + os.path.join(REV, "cache"),
    "cache.torch_home=" + os.path.join(REV, "torch_cache"),
]

OFF = ["memory.adaptive_balance=false"]
VARIANTS = [
    ("v_density", OFF + ["memory.density_fraction=0.45", "memory.boundary_fraction=0.0", "memory.hard_refill_fraction=0.0"]),
    ("v_diversity", OFF + ["memory.density_fraction=0.0", "memory.boundary_fraction=0.0", "memory.hard_refill_fraction=0.0"]),
    ("v_dens_div", OFF + ["memory.density_fraction=0.45", "memory.boundary_fraction=0.15", "memory.hard_refill_fraction=0.0"]),
    ("v_dens_refill", OFF + ["memory.density_fraction=0.45", "memory.boundary_fraction=0.0", "memory.hard_refill_fraction=0.15"]),
    ("v_div_refill", OFF + ["memory.density_fraction=0.0", "memory.boundary_fraction=0.0", "memory.hard_refill_fraction=0.15"]),
    ("v_ours_adaptive", ["memory.density_fraction=0.45", "memory.boundary_fraction=0.15", "memory.hard_refill_fraction=0.15"]),
]
RATIOS = [0.10, 0.01]


def log(message):
    line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), message)
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "g4_driver.log"), "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def run(name, config, overrides):
    target = os.path.join(OUT, name)
    if os.path.exists(os.path.join(target, "summary.csv")):
        log("[skip] " + name)
        return True
    command = [PY, os.path.join(REV, "tools", "rev_run.py"), "--config", config, "--run-name", name,
               "--output-dir", OUT, "--seed", "42", "--fast-pro", "--timing-repeats", "3"]
    for item in COMMON + overrides:
        command += ["--set", item]
    log("[start] " + name + " " + " ".join(overrides))
    started = time.time()
    with open(os.path.join(LOGS, name + ".log"), "w", encoding="utf-8") as handle:
        code = subprocess.call(command, stdout=handle, stderr=subprocess.STDOUT)
    elapsed = time.time() - started
    if code != 0:
        log("[fail ] %s code=%d %.1fs" % (name, code, elapsed))
        with open(os.path.join(LOGS, "errors.txt"), "a", encoding="utf-8") as handle:
            handle.write("%s %s code=%d\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), name, code))
        return False
    log("[done ] %s %.1fs" % (name, elapsed))
    return True


def main():
    plan = []
    for ratio in RATIOS:
        tag = "r%03d" % int(round(ratio * 100))
        for variant, overrides in VARIANTS:
            plan.append(("g4_%s_%s_s42" % (variant, tag), BASE, ["memory.ratio=%s" % ratio] + overrides))
        plan.append(("g4_random_%s_s42" % tag, RANDOM_CFG, ["memory.ratio=%s" % ratio]))
        plan.append(("g4_coreset_%s_s42" % tag, CORESET_CFG, ["memory.ratio=%s" % ratio]))
    log("[plan] runs=%d" % len(plan))
    failures = 0
    for name, config, overrides in plan:
        if not run(name, config, overrides):
            failures += 1
    log("[end  ] failures=%d" % failures)
    with open(os.path.join(REV, "G4_DONE.txt"), "w", encoding="utf-8") as handle:
        handle.write("G4_DONE failures=%d %s\n" % (failures, time.strftime("%Y-%m-%d %H:%M:%S")))


if __name__ == "__main__":
    main()
