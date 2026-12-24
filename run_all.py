"""Run the whole test plan, 5 times each.

  python run_all.py             run everything
  python run_all.py --runs 1    quick first pass

You can stop it with Ctrl+C. Run the same command again and it carries on,
skipping the tests that are already in the results file.
"""
import argparse
import os
import platform
import random
import subprocess
import sys
import time
from importlib.metadata import version

import pandas as pd
import psutil

p = argparse.ArgumentParser()
p.add_argument("--runs", type=int, default=5)
p.add_argument("--folder", default="prepared")
p.add_argument("--out", default="full_results.csv")
a = p.parse_args()

MID = 50000  # size used whenever dataset size is not what is being tested


def test(store, n=MID, m=16, efc=100, delete=0.0, metadata=False,
         ef=(16, 50, 100, 300)):
    return (store, n, m, efc, delete, metadata, ef)


plan = []
for store in ("hnswlib", "chroma"):
    # 1. Overhead, ef_search and dataset size
    plan += [test(store, n=n) for n in (10000, 50000, 100000)]
    # 2. Build settings
    plan += [test(store, m=m, efc=efc) for m in (8, 16, 32) for efc in (100, 200)]
    # 3. Deleting, then rebuilding
    plan += [test(store, delete=d) for d in (0.1, 0.2, 0.3, 0.5)]
# 4. Ablation: ChromaDB without disk, and with metadata
plan += [test("chroma-memory", ef=(ef,)) for ef in (16, 50, 100, 300)]
plan += [test("chroma", metadata=True)]
plan = list(dict.fromkeys(plan))  # some tests appear in two groups

KEY = ["store", "n", "m", "ef_construction", "delete_fraction", "metadata",
       "run", "ef_search"]


def finished():
    if not os.path.exists(a.out):
        return set()
    return set(pd.read_csv(a.out)[KEY].itertuples(index=False, name=None))


def save_environment():
    cpu = platform.processor()
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as f:
            cpu = next((line.split(":")[1].strip() for line in f
                        if line.startswith("model name")), cpu)
    with open("environment.txt", "w") as f:
        f.write(f"CPU: {cpu}\n"
                f"Cores: {psutil.cpu_count(False)} physical, "
                f"{psutil.cpu_count()} logical\n"
                f"RAM: {psutil.virtual_memory().total / 1e9:.1f} GB\n"
                f"OS: {platform.platform()}\n"
                f"Python: {platform.python_version()}\n")
        for name in ("chromadb", "hnswlib", "numpy"):
            f.write(f"{name}: {version(name)}\n")


def save_summary():
    d = pd.read_csv(a.out)
    group = ["store", "metadata", "stage", "n", "live", "k", "m",
             "ef_construction", "ef_search", "delete_fraction"]
    values = [c for c in d.columns if c not in group + ["run"]]
    g = d.groupby(group)
    s = g[values].agg(["mean", "std"])
    s.columns = [f"{c}_{'avg' if kind == 'mean' else 'sd'}"
                 for c, kind in s.columns]
    s.insert(0, "runs", g.size())
    s.reset_index().round(4).to_csv("summary.csv", index=False)


save_environment()
done = finished()
total, number, began = len(plan) * a.runs, 0, time.time()
for run in range(1, a.runs + 1):
    # A new order each round, so a slow spell does not hit only one store.
    order = plan[:]
    random.Random(run).shuffle(order)
    for store, n, m, efc, delete, metadata, efs in order:
        number += 1
        label = (f"[{number}/{total}] run {run} {store} n={n} M={m} efc={efc}"
                 + (f" delete={delete:.0%}" if delete else "")
                 + (" metadata" if metadata else ""))
        if (store, n, m, efc, delete, metadata, run, efs[-1]) in done:
            print(label, "- already done")
            continue
        command = [sys.executable, "run_test.py", "--store", store,
                   "--folder", a.folder, "--n", str(n), "--m", str(m),
                   "--efc", str(efc), "--run", str(run), "--out", a.out,
                   "--ef", *map(str, efs)]
        if delete:
            command += ["--delete", str(delete), "--rebuild"]
        if metadata:
            command.append("--metadata")
        start = time.time()
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            print(label, "FAILED\n" + result.stderr)
            raise SystemExit(1)
        print(f"{label} - {time.time() - start:.0f}s", flush=True)

save_summary()
print(f"\nFinished in {(time.time() - began) / 60:.0f} minutes. "
      f"See {a.out}, summary.csv and environment.txt")
