"""Print the results as one small table per test. Changes nothing.

  python show_results.py
"""
import sys

import pandas as pd

d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "full_results.csv")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

NAMES = {
    "recall_mean": "recall", "recall_p5": "recall_P5", "recall_p1": "recall_P1",
    "latency_mean_ms": "latency_ms", "latency_p95_ms": "p95_ms",
    "qps_single_client": "queries/s", "build_s": "build_s",
    "insert_per_s": "inserts/s", "ram_peak_mb": "RAM_MB",
    "disk_total_mb": "disk_MB", "disk_sqlite_mb": "sqlite_MB",
    "disk_hnsw_mb": "hnsw_MB", "disk_vs_raw": "x_raw_size",
    "delete_ms": "delete_ms", "rebuild_s": "rebuild_s",
}
standard = ((d.m == 16) & (d.ef_construction == 100)
            & (d.delete_fraction == 0) & ~d.metadata)
no_memory = d.store != "chroma-memory"


def show(title, rows, by, columns):
    table = rows.groupby(by)[columns].mean().rename(columns=NAMES).round(3)
    print(f"\n=== {title} ===\n{table.to_string()}")


print(f"Average of {d.run.nunique()} round(s)")

show("1. Overhead: hnswlib vs ChromaDB (50k, ef_search=100)",
     d[standard & no_memory & (d.n == 50000) & (d.ef_search == 100)], ["store"],
     ["recall_mean", "latency_mean_ms", "latency_p95_ms", "build_s",
      "ram_peak_mb", "disk_total_mb"])

show("2. ef_search (50k)",
     d[standard & no_memory & (d.n == 50000)], ["store", "ef_search"],
     ["recall_mean", "recall_p5", "recall_p1", "latency_mean_ms",
      "latency_p95_ms", "qps_single_client"])

show("3. Build settings (50k, ef_search=100)",
     d[(d.stage == "built") & no_memory & ~d.metadata & (d.n == 50000)
       & (d.delete_fraction == 0) & (d.ef_search == 100)],
     ["store", "m", "ef_construction"],
     ["recall_mean", "latency_mean_ms", "build_s", "ram_peak_mb",
      "disk_total_mb"])

show("4. Dataset size (ef_search=100)",
     d[standard & no_memory & (d.ef_search == 100)], ["store", "n"],
     ["recall_mean", "latency_mean_ms", "build_s", "insert_per_s",
      "ram_peak_mb"])

with_metadata = d.metadata & (d.stage == "built") & (d.delete_fraction == 0)
show("5. Disk storage (metadata was only tested at 50k)",
     d[(standard | with_metadata) & no_memory & (d.ef_search == 100)],
     ["store", "metadata", "n"],
     ["disk_total_mb", "disk_sqlite_mb", "disk_hnsw_mb", "disk_vs_raw"])

speed = pd.DataFrame({
    "inserts/s": d[standard & no_memory & (d.n == 50000)
                   ].groupby("store").insert_per_s.mean(),
    "update_1000_metadata_ms": d.groupby("store").update_1000_ms.mean(),
    "delete_10000_vectors_ms": d[(d.delete_fraction == 0.2)
                                 ].groupby("store").delete_ms.mean(),
}).loc[["chroma", "hnswlib"]].round(1)
print("\n=== 6. Insert, update and delete speed (50k) ===")
print(speed.to_string(na_rep="-"))

deletes = d[(d.delete_fraction > 0) & (d.ef_search == 100)].copy()
deletes["stage"] = pd.Categorical(deletes.stage,
                                  ["built", "deleted", "rebuilt"], ordered=True)
print("\n=== 7 and 8. Deleting, then rebuilding (50k, ef_search=100) ===")
table = deletes.groupby(["store", "delete_fraction", "stage"], observed=True)[
    ["recall_mean", "latency_mean_ms", "disk_total_mb", "delete_ms",
     "rebuild_s"]].mean().rename(columns=NAMES).round(3)
print(table.to_string(na_rep="-"))

ablation = d[(d.stage == "built") & (d.n == 50000) & (d.m == 16)
             & (d.ef_construction == 100) & (d.delete_fraction == 0)
             & (d.ef_search == 100)].copy()
ablation["version"] = ablation.store.map({
    "hnswlib": "1 hnswlib", "chroma-memory": "2 ChromaDB in memory",
    "chroma": "3 ChromaDB on disk"})
ablation.loc[ablation.metadata, "version"] = "4 ChromaDB on disk + metadata"
show("9. Ablation (50k, ef_search=100)", ablation, ["version"],
     ["recall_mean", "latency_mean_ms", "build_s", "ram_peak_mb",
      "disk_total_mb"])
