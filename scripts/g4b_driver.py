# -*- coding: utf-8 -*-
"""G4b：Random+HardRefill 与 Coreset+HardRefill（10% 与 1%，MVTec；10% 加 MPDD）。"""
from __future__ import annotations

import os
import subprocess
import sys
import time

PY = sys.executable
REV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REV, "outputs")
LOGS = os.path.join(REV, "logs")
MVTEC = os.path.join(REV, "mvtec_anomaly_detection")
MPDD = os.path.join(REV, "MPDD", "MPDD")
RUNNER = os.path.join(REV, "tools", "rev_run_ext.py")

COMMON = ["output.dir=" + OUT, "cache.dir=" + os.path.join(REV, "cache"),
          "cache.torch_home=" + os.path.join(REV, "torch_cache")]
CORESET_EXTRA = ["memory.approximate=true", "memory.pool_size=8192",
                 "memory.selection_count=2048", "memory.selection_dim=64"]

PLAN = [
    ("g4b_random_refill_r010_s42", "g4b_random_refill.yaml", MVTEC, 0.10, []),
    ("g4b_coreset_refill_r010_s42", "g4b_coreset_refill.yaml", MVTEC, 0.10, CORESET_EXTRA),
    ("g4b_random_refill_r001_s42", "g4b_random_refill.yaml", MVTEC, 0.01, []),
    ("g4b_coreset_refill_r001_s42", "g4b_coreset_refill.yaml", MVTEC, 0.01, CORESET_EXTRA),
    ("g4b_random_refill_mpdd_r010_s42", "g4b_random_refill.yaml", MPDD, 0.10, []),
    ("g4b_coreset_refill_mpdd_r010_s42", "g4b_coreset_refill.yaml", MPDD, 0.10, CORESET_EXTRA),
]


def log(message):
    line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), message)
    print(line, flush=True)
    with open(os.path.join(LOGS, "g4b_driver.log"), "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def main():
    for name, config, root, ratio, extra in PLAN:
        if os.path.exists(os.path.join(OUT, name, "summary.csv")):
            log("[skip] " + name)
            continue
        command = [PY, RUNNER, "--config", os.path.join(REV, "configs", config),
                   "--run-name", name, "--output-dir", OUT, "--seed", "42",
                   "--fast-pro", "--timing-repeats", "3",
                   "--set", "dataset.root=" + root, "--set", "memory.ratio=%s" % ratio]
        for item in COMMON + extra:
            command += ["--set", item]
        log("[start] " + name)
        started = time.time()
        with open(os.path.join(LOGS, name + ".log"), "w", encoding="utf-8") as handle:
            code = subprocess.call(command, stdout=handle, stderr=subprocess.STDOUT)
        log("[end ] %s code=%d %.0fs" % (name, code, time.time() - started))
        if code != 0:
            with open(os.path.join(LOGS, "errors.txt"), "a", encoding="utf-8") as handle:
                handle.write("%s %s code=%d\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), name, code))
    with open(os.path.join(REV, "G4B_DONE.txt"), "w", encoding="utf-8") as handle:
        handle.write("G4B_DONE %s\n" % time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
