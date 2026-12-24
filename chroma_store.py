"""ChromaDB, either saved on disk (persistent=True) or in memory only."""
import os

import chromadb
import numpy as np
from chromadb.config import Settings

# ChromaDB writes its index to disk once this many changes have built up.
# Keep dataset sizes and deletion counts at multiples of 1000, or the last
# few changes will be missing from the index files when you measure disk size.
BATCH = 1000


class ChromaStore:
    # Sets up a new database every test using the same settings as hnswlib
    def __init__(self, folder, m, ef_construction, ef_search,
                 persistent=True, metadata=False):
        self.folder = folder
        self.persistent = persistent
        self.metadata = metadata
        self.settings = (m, ef_construction, ef_search)
        self._open()
        self.collection = self.client.create_collection(
            "vectors",
            embedding_function=None,
            configuration={"hnsw": {
                "space": "cosine",          # ChromaDB's default is l2
                "max_neighbors": m,         # called M in hnswlib
                "ef_construction": ef_construction,
                "ef_search": ef_search,
                "sync_threshold": BATCH,
            }},
        )

    # Iinitializes the database in either persistent (saves entries on disk) or ephemeral (saves entries in memory) state
    def _open(self):
        options = Settings(anonymized_telemetry=False)
        if self.persistent:
            self.client = chromadb.PersistentClient(self.folder,
                                                    settings=options)
        else:
            self.client = chromadb.EphemeralClient(settings=options)

    # Updates ef_search value for each tests by closing and reopening the database
    def set_ef(self, ef):
        if ef == self.settings[2]:
            return
        if not self.persistent:
            raise ValueError("In-memory ChromaDB cannot change ef after it is "
                             "created. Run one ef value per command.")
        # ChromaDB 1.5.9 accepts a new ef_search, but keeps using the old value
        # until the database is closed and opened again.
        self.collection.modify(configuration={"hnsw": {"ef_search": ef}})
        self.client.close()
        self._open()
        self.collection = self.client.get_collection("vectors",
                                                     embedding_function=None)
        self.settings = (*self.settings[:2], ef)

    # Adds optional metadatas to database entries, synthetic metadata is added during the ablation test to simulate storage costs
    def add(self, ids, vectors, metadatas=None):
        for i in range(0, len(ids), BATCH):
            part = ids[i:i + BATCH]
            if metadatas is not None:
                meta = metadatas[i:i + BATCH]
            elif self.metadata:
                # Made-up fields, because GloVe has no metadata of its own.
                meta = [{"category": int(x) % 10, "version": 1} for x in part]
            else:
                meta = None
            self.collection.add(ids=[str(x) for x in part],
                                embeddings=vectors[i:i + BATCH],
                                metadatas=meta)

    # The hnswlib database requires this function to work properly, run_test.py calls this function when running tests for both hnswlib and ChromaDB
    # But since ChromaDB saves data entries by default, this function exists only as a placeholder so run_test.py runs smoothly
    def save(self):
        pass  # ChromaDB saves by itself while adding

    # Returns the top-k ids
    def search(self, vector, k, where=None):
        found = self.collection.query(query_embeddings=[vector], n_results=k,
                                      where=where, include=["distances"])
        return [int(x) for x in found["ids"][0]]

    # Update metadatas of existing records
    def update_metadata(self, ids, version):
        for i in range(0, len(ids), BATCH):
            part = ids[i:i + BATCH]
            self.collection.update(ids=[str(x) for x in part],
                                   metadatas=[{"version": version}] * len(part))

    # Marks vectors as deleted
    def delete(self, ids):
        for i in range(0, len(ids), BATCH):
            self.collection.delete(ids=[str(x) for x in ids[i:i + BATCH]])

    # Returns a list of ids for the vectors that have not been deleted
    def live_ids(self):
        return sorted(int(x) for x in self.collection.get(include=[])["ids"])

    # Returns the number of live ids there are
    def count(self):
        return self.collection.count()

    # Only copies the remaining live vectors and builds a new index, only rebuilds after deletion has been measured
    def rebuild(self, new_folder):
        """Copy only the live records into a new database folder.

        A new folder is used because ChromaDB does not free the old
        collection's files straight away when a collection is deleted.
        """
        new = ChromaStore(new_folder, *self.settings,
                          persistent=self.persistent, metadata=self.metadata)
        ids = self.live_ids()
        for i in range(0, len(ids), BATCH):
            got = self.collection.get(ids=[str(x) for x in ids[i:i + BATCH]],
                                      include=["embeddings", "metadatas"])
            new.add([int(x) for x in got["ids"]],
                    np.asarray(got["embeddings"], dtype=np.float32),
                    got["metadatas"] if self.metadata else None)
        return new


    # ChromaDB stores data in sqlite3 and HNSW files seperately
    # so disk_bytes measures their file sizes seperately
    def disk_bytes(self):
        sqlite = hnsw = 0
        if self.persistent:
            for root, _, files in os.walk(self.folder):
                for name in files:
                    size = os.path.getsize(os.path.join(root, name))
                    if name.startswith("chroma.sqlite3"):
                        sqlite += size
                    else:
                        hnsw += size
        return {"total": sqlite + hnsw, "sqlite": sqlite, "hnsw": hnsw}

    def close(self):
        self.client.close()
