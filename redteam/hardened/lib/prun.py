#!/usr/bin/env python3
"""Run shell commands from a file in parallel: prun.py <cmds.txt> <n_parallel>."""
import concurrent.futures as cf
import subprocess
import sys
import time

cmds = [ln.strip() for ln in open(sys.argv[1]) if ln.strip() and not ln.lstrip().startswith("#")]
n = max(1, int(sys.argv[2]))


def run(c: str):
    t = time.time()
    r = subprocess.run(c, shell=True, executable="/bin/bash")
    return c, r.returncode, time.time() - t


fails = 0
with cf.ThreadPoolExecutor(n) as ex:
    for c, rc, dt in ex.map(run, cmds):
        fails += rc != 0
        print(f"[prun rc={rc} {dt:5.0f}s] {c[:160]}", flush=True)
print(f"[prun] {len(cmds)} commands, {fails} failed", flush=True)
