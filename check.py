"""Check that both stores are correct before you trust any timings.

Uses small random data, so it does not need the GloVe file.
"""
import os
import shutil
import tempfile

import numpy as np

from chroma_store import ChromaStore
from data import exact_answers
from hnswlib_store import HnswlibStore

N, DIM, K = 5000, 32, 10
rng = np.random.default_rng(0)
x = rng.normal(size=(N, DIM)).astype(np.float32)
x /= np.linalg.norm(x, axis=1, keepdims=True)
q = x[:100]
ids = np.arange(N)
gone = np.arange(0, N, 5)          # 1,000 vectors
live = np.setdiff1d(ids, gone)
work = tempfile.mkdtemp(prefix="vector_check_")


def check(name, ok):
    print(("PASS  " if ok else "FAIL  ") + name)
    if not ok:
        raise SystemExit(1)


def recall(store, truth):
    return np.mean([len(set(store.search(v, K)) & set(t.tolist())) / K
                    for v, t in zip(q, truth)])


for name in ("hnswlib", "chroma"):
    folder = os.path.join(work, name)
    if name == "hnswlib":
        store = HnswlibStore(folder, DIM, N, 16, 100, 300)
    else:
        store = ChromaStore(folder, 16, 100, 300, metadata=True)
    store.add(ids, x)
    store.save()
    check(f"{name}: holds {N} vectors", store.count() == N)

    truth = exact_answers(x, q, ids, K)
    high = recall(store, truth)
    store.set_ef(10)
    low = recall(store, truth)
    store.set_ef(300)
    check(f"{name}: recall is high at ef=300 ({high:.3f})", high > 0.95)
    check(f"{name}: changing ef works ({low:.3f} at ef=10)", low < high)

    store.delete(gone)
    store.save()
    check(f"{name}: count drops after deleting", store.count() == len(live))
    seen = {i for v in q for i in store.search(v, K)}
    check(f"{name}: deleted vectors never appear", not seen & set(gone.tolist()))

    new = store.rebuild(folder + "_new")
    check(f"{name}: rebuild keeps every live vector",
          new.live_ids() == live.tolist())
    check(f"{name}: rebuild uses less disk",
          new.disk_bytes()["total"] < store.disk_bytes()["total"])
    check(f"{name}: recall is still high after rebuild",
          recall(new, exact_answers(x, q, live, K)) > 0.95)

    if name == "chroma":
        hits = new.search(q[1], K, where={"category": 3})
        check("chroma: metadata filter works",
              len(hits) == K and all(i % 10 == 3 for i in hits))
        new.update_metadata([1], version=2)
        got = new.collection.get(ids=["1"])["metadatas"][0]
        check("chroma: metadata update works",
              got == {"category": 1, "version": 2})
        import subprocess
        import sys
        new.close()
        code = ("import chromadb,sys;"
                "print(chromadb.PersistentClient(sys.argv[1])"
                ".get_collection('vectors').count())")
        out = subprocess.run([sys.executable, "-c", code, folder + "_new"],
                             capture_output=True, text=True)
        check("chroma: data survives a restart",
              out.stdout.strip().endswith(str(len(live))))
    store.close()

shutil.rmtree(work, ignore_errors=True)
print("\nAll checks passed.")
