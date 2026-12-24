"""Show the prepared data as readable numbers and compare it with GloVe.

  python inspect_data.py
"""
import argparse

import h5py
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--data", default="glove-100-angular.hdf5")
p.add_argument("--n", type=int, default=10000)
p.add_argument("--folder", default="prepared")
a = p.parse_args()

x, q, truth = [np.load(f"{a.folder}/{a.n}/{name}.npy")
               for name in ("vectors", "queries", "truth")]
with h5py.File(a.data, "r") as f:
    raw = f["train"][:a.n].astype(np.float64)
    raw_q = f["test"][:len(q)].astype(np.float64)

print("vectors:", x.shape, " queries:", q.shape, " answers:", truth.shape)
print("\nFirst vector in the original GloVe file (first 5 numbers):")
print(raw[0, :5])
print("Same vector in vectors.npy, scaled to length 1:")
print(x[0, :5])

unit = raw / np.linalg.norm(raw, axis=1, keepdims=True)
unit_q = raw_q / np.linalg.norm(raw_q, axis=1, keepdims=True)
print("\nAll vectors match GloVe:", np.allclose(unit, x, atol=1e-5))
print("All queries match GloVe:", np.allclose(unit_q, q, atol=1e-5))

# Work out the answers again from the original file with a plain full sort.
same = 0
for i in range(100):
    again = np.argsort(-(unit @ unit_q[i]))[:truth.shape[1]]
    same += set(again.tolist()) == set(truth[i].tolist())
print(f"Correct answers recalculated from GloVe: {same}/100 queries match")
