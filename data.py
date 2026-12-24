"""
    Helper functions used by other files. 

    - Loads the prepared data for computing the results
    - Finds the true nearest vectors for each query (ground truth)
    - And measures:
        > recall
        > latency and queries per second
        > RAM
"""

import os
import threading
import time

import numpy as np
import psutil


# Loads vectors, queries and exact answers made by prepare.py:
    # vectors.npy - contains the 10k, 50k and 100k batches of data vectors used for testing
    # queries.npy - contains 1000 vectors used to query the database
    # truth.npy - contains the nearest 10 results of each query
def load_prepared(n, folder="prepared"):
    path = os.path.join(folder, str(n))
    if not os.path.isdir(path):
        raise SystemExit(f"No data for n={n}. Run: python prepare.py --n {n}")
    return [np.load(os.path.join(path, f"{name}.npy"))
            for name in ("vectors", "queries", "truth")]


# Returning k only shows the top 10 most relevant results, but it doesn't prove those results are correct/accurate
# exact_answers does a full check against the series of 10k, 50k or 100k vectors, to find the true top 10 most relevant results
def exact_answers(x, q, live_ids, k):
    # True top-k ids for each query, found by checking every live vector.
    live_ids = np.asarray(live_ids)
    live = x[live_ids]
    answers = []
    for start in range(0, len(q), 100):
        scores = q[start:start + 100] @ live.T
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        answers.append(live_ids[top])
    return np.vstack(answers)


# Performs 200 warm up searches first to ensure test results stays accurate, and also determines how many of top 10 returned queries were actually accurate
def measure_queries(store, q, truth, k, warmup=200):
    # Run queries one at a time. Return recall, latency and throughput.
    for vector in q[:warmup]:
        store.search(vector, k)

    results, times = [], []
    for vector in q:
        start = time.perf_counter()
        ids = store.search(vector, k)
        times.append(time.perf_counter() - start)
        results.append(ids)

    recall = np.array([len(set(r) & set(t.tolist())) / k
                       for r, t in zip(results, truth)])
    ms = np.array(times) * 1000
    return {
        "recall_mean": recall.mean(),
        "recall_p5": np.percentile(recall, 5),
        "recall_p1": np.percentile(recall, 1),
        "latency_mean_ms": ms.mean(),
        "latency_p95_ms": np.percentile(ms, 95),
        "qps_single_client": 1000 / ms.mean(),
    }


# Determine how much RAM we are using
def ram_mb():
    return psutil.Process().memory_info().rss / 1e6


# Determines peak RAM usage by monitoring every 5ms
class PeakRam:
    # Use as `with PeakRam() as r:` then read r.peak (MB).

    def __enter__(self):
        self.peak = ram_mb()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()
        return self

    def _watch(self):
        while not self._stop.wait(0.005):
            self.peak = max(self.peak, ram_mb())

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, ram_mb())
