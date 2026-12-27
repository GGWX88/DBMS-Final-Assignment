# hnswlib vs ChromaDB benchmark

This project measures what a vector database costs compared with a bare vector
index. It runs the same data, settings and queries on two systems:

- **hnswlib**: a library that only does HNSW similarity search
- **ChromaDB**: a vector database that adds metadata, filtering and automatic
  saving to disk around an HNSW index

It also measures the disk space left behind by deleted vectors ("tombstones"),
and what is gained by rebuilding the index afterwards.

Made for the SEG2102 Database Management Systems final assessment.

## What is tested

| Test | Values |
|---|---|
| Overhead of ChromaDB over hnswlib | Same settings on both |
| `ef_search` | 16, 50, 100, 300 |
| Build settings | `M` 8, 16, 32 with `ef_construction` 100, 200 |
| Dataset size | 10,000, 50,000 and 100,000 vectors |
| Disk storage | SQLite and HNSW files measured separately |
| Insert, update and delete speed | 50,000 inserts, 1,000 metadata updates, 10,000 deletes |
| Deleting, then rebuilding | 10%, 20%, 30% and 50% deleted |
| Ablation | ChromaDB in memory, on disk, and on disk with metadata |

There are 29 tests. Each is repeated 5 times, which makes 145 in total. Unless
a test says otherwise, it uses 50,000 vectors, `M` = 16, `ef_construction` = 100,
cosine distance and the top 10 results (k = 10).

## Files

| File | Purpose |
|---|---|
| `prepare.py` | Cuts the dataset into the three sizes and finds the ground truth |
| `run_all.py` | Runs the whole test plan |
| `run_test.py` | Runs one test on one system |
| `show_results.py` | Prints the results as one table per test |
| `plot_results.py` | Draws the charts used in the report |
| `check.py` | Checks that both systems work correctly |
| `inspect_data.py` | Checks that the prepared data matches the original dataset |
| `hnswlib_store.py` | hnswlib: add, search, delete, rebuild |
| `chroma_store.py` | ChromaDB: add, search, delete, rebuild |
| `data.py` | Shared code for loading data and measuring recall, latency and RAM |

## Setup

The benchmark was run on Linux with Python 3.12. The exact hardware and
software versions are in `environment.txt`.

1. Download the code and install the packages:

   ```bash
   git clone https://github.com/GGWX88/DBMS-Final-Assignment.git
   cd DBMS-Final-Assignment
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

   On Windows, use `venv\Scripts\activate`. If hnswlib fails to install there,
   install Microsoft C++ Build Tools first.

2. Download the GloVe-100 dataset into the same folder. It is a few hundred MB,
   so it is not included in this repository.

   ```bash
   wget http://ann-benchmarks.com/glove-100-angular.hdf5
   ```

3. Check the systems, prepare the data, then check the data:

   ```bash
   python check.py
   python prepare.py
   python inspect_data.py
   ```

   `check.py` should end with `All checks passed.` `inspect_data.py` should
   print `True` twice, then `100/100 queries match`.

## Running the benchmark

Plug in the computer, turn off sleep mode and close all other programs. Other
programs slow down the timings.

```bash
python run_all.py --runs 1    # one round, to try it out
python run_all.py             # all 5 rounds
```

All 5 rounds took 47 minutes on our laptop. You can stop with Ctrl+C and run the
same command again. It continues where it stopped.

Then print the results and draw the charts:

```bash
python show_results.py
python plot_results.py
```

Both only read `full_results.csv`. They do not run any tests, so you can run
them again at any time.

### Output files

| File | Contents |
|---|---|
| `full_results.csv` | Every measurement from every round |
| `summary.csv` | Average (`_avg`) and standard deviation (`_sd`) across rounds |
| `environment.txt` | CPU, RAM, operating system and software versions |
| `figures/` | Charts, as PNG files |

Recall should be close to ours. Latency, build time and RAM depend on the
computer, so compare the pattern rather than the exact numbers.

## Running it again from the start

`run_all.py` skips every test that is already in `full_results.csv`. To measure
everything again, **move or delete that file first**:

```bash
mv full_results.csv full_results_old.csv    # keep a backup
python run_all.py
```

To delete it instead of keeping a backup, use `rm full_results.csv`.

| File or folder | Delete before running again? |
|---|---|
| `full_results.csv` | **Yes.** Otherwise every test says "already done" |
| `summary.csv` | No. It is replaced at the end of the run |
| `environment.txt` | No. It is replaced at the start of the run |
| `figures/` | No. Run `python plot_results.py` again to replace the charts |
| `prepared/` | No. Keep it, unless you change the settings in `prepare.py` |
| `glove-100-angular.hdf5` | No. Keep it, or you must download it again |

Other cases:

- **You changed the code or test settings:** delete `full_results.csv`, so old
  and new results are not mixed.
- **You changed the settings in `prepare.py`:** run `python prepare.py` again,
  then delete `full_results.csv`.
- **You stopped a run and want to continue it:** delete nothing. Run
  `python run_all.py` again.
- **You stopped a test with Ctrl+C:** its temporary database may be left behind.
  On Linux, remove it with `rm -rf /tmp/vector_bench_*` while no test is running.

## Running a single test

```bash
python run_test.py --store hnswlib --n 10000
python run_test.py --store chroma --n 50000 --delete 0.2 --rebuild
```

The results are added to `results.csv`, separate from the main results. Run
`python run_test.py --help` to see every option.

## How the measurements work

- **Ground truth:** every query is compared with every stored vector to find the
  true 10 nearest. Recall is the share of those that the system returned.
- **Scaling:** all vectors are scaled to length 1. This does not change cosine
  similarity rankings.
- **Latency:** 200 warm-up searches are run first and not counted. Then 1,000
  queries are timed one at a time.
- **RAM:** the peak while building, not counting the dataset itself.
- **Isolation:** every test runs in a new Python process with a new, empty
  database in a temporary folder. The order of tests is shuffled each round.

## Good to know

- In ChromaDB 1.5.9, a changed `ef_search` is accepted but not used until the
  database is reopened. `chroma_store.py` closes and reopens it.
- Our settings make ChromaDB write its index to disk every 1,000 changes.
  Dataset sizes and deletion counts must be multiples of 1,000 so that disk
  sizes are correct.
- Delete times in hnswlib only cover marking vectors as deleted in memory. In
  ChromaDB, they also include writing the change to disk.
- hnswlib is limited to one thread while building. ChromaDB's thread use could
  not be controlled, so build times are not directly comparable.
- GloVe has no metadata, so the metadata test uses made-up values.

## Limitations

- Queries come from one client at a time.
- Only metadata updates are tested. Replacing vectors is not.
- The largest test uses 100,000 vectors on one computer.
- Rebuilding is started by the test. Neither system does it automatically here.

## References

- C. Zhang and R. J. Miller, "Distribution-Aware Exploration for Adaptive HNSW
  Search," *Proc. ACM Manag. Data*, vol. 4, no. 1, art. 25, 2026,
  doi: 10.1145/3786639. This is our base paper. Its code is at
  https://github.com/chaozhang-cs/hnsw-ada-ef and is not used here.
- J. Pennington, R. Socher, and C. D. Manning, "GloVe: Global Vectors for Word
  Representation," in *Proc. EMNLP*, 2014, pp. 1532-1543,
  doi: 10.3115/v1/D14-1162.
- hnswlib: https://github.com/nmslib/hnswlib
- ChromaDB: https://github.com/chroma-core/chroma
- Dataset file: https://github.com/erikbern/ann-benchmarks
