"""
Run ONE test on ONE store and add the results to a CSV file.

Each command starts a fresh Python process, so RAM readings stay clean.
Run prepare.py first. Examples:
  python run_test.py --store hnswlib --n 10000 --run 1
  python run_test.py --store chroma  --n 10000 --run 1 --delete 0.2 --rebuild
"""
import argparse
import csv
import os
import shutil
import tempfile
import time

import numpy as np

from data import PeakRam, exact_answers, load_prepared, measure_queries, ram_mb

p = argparse.ArgumentParser()
p.add_argument("--store", required=True,
               choices=["hnswlib", "chroma", "chroma-memory"])
p.add_argument("--folder", default="prepared", help="made by prepare.py")
p.add_argument("--n", type=int, default=10000)
p.add_argument("--m", type=int, default=16)
p.add_argument("--efc", type=int, default=100)
p.add_argument("--ef", type=int, nargs="+", default=[16, 50, 100, 300])
p.add_argument("--metadata", action="store_true", help="ChromaDB only")
p.add_argument("--delete", type=float, default=0, help="0.2 deletes 20%%")
p.add_argument("--rebuild", action="store_true", help="rebuild after deleting")
p.add_argument("--run", type=int, default=1, help="repeat number, 1 to 5")
p.add_argument("--out", default="results.csv")
a = p.parse_args()

n_delete = round(a.n * a.delete)
if a.n % 1000 or n_delete % 1000:
    p.error("--n and the number of deleted vectors must be multiples of 1000")
if a.store == "chroma-memory" and len(a.ef) > 1:
    p.error("chroma-memory needs one --ef value per command, e.g. --ef 100")
if a.metadata and a.store == "hnswlib":
    p.error("hnswlib cannot store metadata")
if a.rebuild and not a.delete:
    p.error("--rebuild needs --delete")

x, q, truth = load_prepared(a.n, a.folder)
k = truth.shape[1]
if min(a.ef) < k:
    p.error(f"every --ef must be at least k ({k})")
ids = np.arange(a.n)
work = tempfile.mkdtemp(prefix="vector_bench_")
rows = []


def record(stage, store, truth, **extra):
    """Measure every ef value at this stage."""
    disk = store.disk_bytes()
    live = store.count()
    for ef in a.ef:
        store.set_ef(ef)
        rows.append({
            "store": a.store, "metadata": a.metadata, "stage": stage,
            "run": a.run, "n": a.n, "live": live, "k": k, "m": a.m,
            "ef_construction": a.efc, "ef_search": ef,
            "delete_fraction": a.delete,
            **measure_queries(store, q, truth, k),
            "disk_total_mb": disk["total"] / 1e6,
            "disk_sqlite_mb": disk["sqlite"] / 1e6,
            "disk_hnsw_mb": disk["hnsw"] / 1e6,
            "disk_vs_raw": disk["total"] / (live * x.shape[1] * 4),
            **extra,
        })


# RAM is counted from here, so the dataset itself is not included.
ram_start = ram_mb()
with PeakRam() as ram:
    folder = os.path.join(work, "original")
    if a.store == "hnswlib":
        from hnswlib_store import HnswlibStore
        store = HnswlibStore(folder, x.shape[1], a.n, a.m, a.efc, a.ef[0])
    else:
        from chroma_store import ChromaStore
        store = ChromaStore(folder, a.m, a.efc, a.ef[0],
                            persistent=a.store == "chroma",
                            metadata=a.metadata)
    ram_open = ram_mb()
    start = time.perf_counter()
    store.add(ids, x)
    store.save()
    build_s = time.perf_counter() - start

built = {"build_s": build_s, "insert_per_s": a.n / build_s,
         "ram_library_mb": ram_open - ram_start,
         "ram_peak_mb": ram.peak - ram_start}
record("built", store, truth, **built)

if a.metadata:
    # Done after measuring, so the update does not change the disk size.
    start = time.perf_counter()
    store.update_metadata(ids[:1000], version=2)
    update_ms = (time.perf_counter() - start) * 1000
    for row in rows:
        row["update_1000_ms"] = update_ms

if n_delete:
    gone = np.random.default_rng(a.run).choice(a.n, n_delete, replace=False)
    start = time.perf_counter()
    store.delete(gone)
    delete_ms = (time.perf_counter() - start) * 1000
    store.save()
    live = np.setdiff1d(ids, gone)
    truth = exact_answers(x, q, live, k)
    record("deleted", store, truth, delete_ms=delete_ms)

    if a.rebuild:
        start = time.perf_counter()
        new = store.rebuild(os.path.join(work, "rebuilt"))
        rebuild_s = time.perf_counter() - start
        assert new.live_ids() == live.tolist(), "rebuild lost some vectors"
        store.close()
        store = new
        record("rebuilt", store, truth, rebuild_s=rebuild_s)

store.close()
shutil.rmtree(work, ignore_errors=True)

fields = ["store", "metadata", "stage", "run", "n", "live", "k", "m",
          "ef_construction", "ef_search", "delete_fraction", "recall_mean",
          "recall_p5", "recall_p1", "latency_mean_ms", "latency_p95_ms",
          "qps_single_client", "disk_total_mb", "disk_sqlite_mb",
          "disk_hnsw_mb", "disk_vs_raw", "build_s", "insert_per_s",
          "ram_library_mb", "ram_peak_mb", "update_1000_ms", "delete_ms",
          "rebuild_s"]
is_new = not os.path.exists(a.out)
with open(a.out, "a", newline="") as f:
    writer = csv.DictWriter(f, fields)
    if is_new:
        writer.writeheader()
    for row in rows:
        writer.writerow({key: round(v, 4) if isinstance(v, float) else v
                         for key, v in row.items()})

for r in rows:
    print(f"{r['store']:<14}{r['stage']:<9}ef={r['ef_search']:<4}"
          f"recall={r['recall_mean']:.3f}  mean={r['latency_mean_ms']:.3f}ms  "
          f"p95={r['latency_p95_ms']:.3f}ms  disk={r['disk_total_mb']:.1f}MB")
print(f"Saved {len(rows)} rows to {a.out}")
