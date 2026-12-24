"""Standalone hnswlib. The index lives in memory and is saved as one file."""
import os

import hnswlib
import numpy as np

BATCH = 1000


class HnswlibStore:
    # Creates an empty index with M (max number of neighbours per vector), ef_construction and ef_search
    def __init__(self, folder, dim, max_items, m, ef_construction, ef_search):
        os.makedirs(folder, exist_ok=True)
        self.path = os.path.join(folder, "index.bin")
        self.settings = (dim, m, ef_construction, ef_search)
        self.index = hnswlib.Index(space="cosine", dim=dim)
        self.index.init_index(max_elements=max_items, M=m,
                              ef_construction=ef_construction, random_seed=100)
        self.set_ef(ef_search)
        self.deleted = set()

    # Sets ef_search value
    def set_ef(self, ef):
        self.index.set_ef(ef)

    # Insert vectors 1000 at a time
    def add(self, ids, vectors):
        # One thread and the same batch size as ChromaDB, to keep it fair.
        for i in range(0, len(ids), BATCH):
            self.index.add_items(vectors[i:i + BATCH], ids[i:i + BATCH],
                                 num_threads=1)

    # Writes the index to one file
    def save(self):
        self.index.save_index(self.path)

    # Returns the top-k ids
    def search(self, vector, k):
        labels, _ = self.index.knn_query(vector, k=k, num_threads=1)
        return labels[0].tolist()

    # Marks vectors as deleted
    def delete(self, ids):
        # hnswlib only marks items as deleted. It does not remove them.
        for i in ids:
            self.index.mark_deleted(int(i))
        self.deleted.update(int(i) for i in ids)

    # Returns a list of ids for the vectors that have not been deleted
    def live_ids(self):
        return sorted(set(self.index.get_ids_list()) - self.deleted)

    # Returns the number of live ids there are
    def count(self):
        return self.index.get_current_count() - len(self.deleted)

    # Only copies the remaining live vectors and builds a new index, only rebuilds after deletion has been measured
    def rebuild(self, new_folder):
        """Copy only the live vectors into a new index."""
        ids = np.array(self.live_ids())
        dim, m, efc, ef = self.settings
        new = HnswlibStore(new_folder, dim, len(ids), m, efc, ef)
        new.add(ids, np.asarray(self.index.get_items(ids), dtype=np.float32))
        new.save()
        return new

    # Returns disk size at the moment it is called
    def disk_bytes(self):
        return {"total": os.path.getsize(self.path), "sqlite": 0,
                "hnsw": os.path.getsize(self.path)}

    def close(self):
        self.index = None
