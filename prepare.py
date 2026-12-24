"""
    Run once. Cuts GloVe-100 into the test sizes and finds the exact answers.

    To run: python prepare.py
"""
import argparse
import os

import h5py
import numpy as np

from data import exact_answers

# Settings for the test (Shosen dataset, Test sizes, Number of queries, Number of nearest vectors returned (k), Stored in disk)
p = argparse.ArgumentParser()
p.add_argument("--data", default="glove-100-angular.hdf5")
p.add_argument("--n", type=int, nargs="+", default=[10000, 50000, 100000])
p.add_argument("--queries", type=int, default=1000)
p.add_argument("--k", type=int, default=10)
p.add_argument("--folder", default="prepared")
a = p.parse_args()


# Scales each vector to legnth 1, to more efficiently compute results (simpler and faster)
def unit_length(x):
    x = x.astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


# Reads vectors from dataset, finds the correct answers, and then saves them into vectors.npy, queries.npy and truth.npy
for n in a.n:
    # 10k set, 50k set = 10k set + addition 40k, 100k set = 50k set + additional 50k
    with h5py.File(a.data, "r") as f:
        if n > len(f["train"]):
            raise SystemExit(f"Dataset has only {len(f['train'])} vectors")
        x = unit_length(f["train"][:n])
        q = unit_length(f["test"][:a.queries])
    path = os.path.join(a.folder, str(n))
    os.makedirs(path, exist_ok=True)
    np.save(os.path.join(path, "vectors.npy"), x)
    np.save(os.path.join(path, "queries.npy"), q)
    np.save(os.path.join(path, "truth.npy"),
            exact_answers(x, q, np.arange(n), a.k))
    print(f"Prepared {n} vectors, {len(q)} queries, {x.shape[1]} dimensions")
