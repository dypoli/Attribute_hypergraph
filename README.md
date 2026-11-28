# Attributed Hypergraph Community Search

This repository contains the final implementations of:

- **Advanced Exact Search (AES)** for exact attributed-hypergraph community
  search; and
- **HDN-Index**, including complete multilayer index construction and
  index-based community search.

Given an attributed hypergraph, a query vertex `q`, a structural parameter
`k`, and an attribute weight `alpha`, both search pipelines look for a
community that contains `q`, forms a connected hyper-`k`-truss, and minimizes
the query-centric average attribute distance.

## Repository Layout

```text
.
|-- Data/                       # Dataset directories
|-- Exact/
|   |-- advanced.py             # AES command-line entry point
|   |-- aes.py                  # Exact search and support maintenance
|   |-- data_io.py              # Dataset and DenseTruss readers
|   |-- preprocessing.py        # Automatic preprocessing
|   |-- test_aes.py             # Regression tests
|   |-- requirements.txt
|   `-- native/                 # Optional native support counter
`-- Index/
    |-- BuildIndex.py            # Complete HDN-Index construction
    |-- Search.py                # Complete HDN-Index search
    |-- requirements.txt
    `-- support/                 # Internal Python and native dependencies
```

All datasets are placed under `Data`. The `Exact` and `Index` directories do
not require files elsewhere in the repository.

## Requirements

- Python 3.10 or later
- NumPy 1.26 or later
- Optional for AES preprocessing: a C++17 compiler (`g++` or `clang++`)
- For the bundled Windows index preprocessor: the Windows C++ runtime

Install the Python dependency for both implementations:

```powershell
python -m pip install -r Exact\requirements.txt
python -m pip install -r Index\requirements.txt
```

## Dataset Format

A raw dataset directory initially needs three SciPy CSR-compatible NPZ files:

```text
Data/<dataset>/
|-- Hypergraph.npz
|-- VertexAttribute.npz
`-- HyperedgeAttribute.npz
```

Each archive must contain at least the CSR arrays `shape`, `indptr`, `indices`,
and `data`.

| File | Rows | Columns | Meaning |
| --- | --- | --- | --- |
| `Hypergraph.npz` | hyperedges | vertices | Nonzero entries indicate incidence |
| `VertexAttribute.npz` | vertices | vertex features | Intrinsic vertex attributes |
| `HyperedgeAttribute.npz` | hyperedges | hyperedge features | Hyperedge attributes |

For every vertex, the algorithms use its intrinsic vertex-attribute vector and
the mean attribute vector of its incident hyperedges. Their Euclidean
distances are normalized by the corresponding dataset diameters and combined
using `alpha`. A constant attribute space contributes zero normalized distance.

The dataset argument accepted by the programs can be:

- a dataset name under `Data`;
- a relative path to a dataset directory; or
- an absolute dataset path.

## DenseTruss Preprocessing

The search implementations use the following generated files:

```text
Data/<dataset>/DenseTruss/
|-- Adjacent.txt
|-- Complex.txt
|-- Dense_Support.txt
|-- Dense_SupportInfo.txt
`-- Dense_Trussness.txt
```

They contain hyperedge adjacency, duplicate dense-hyper-triangle counts,
original supports, support losses recorded during peeling, and hyper-truss
numbers. When required preprocessing is missing, the construction or exact
search pipeline generates it from the three raw NPZ inputs.

AES uses the bundled C++ source when a working compiler is available and
otherwise falls back to a portable Python implementation. The Python fallback
produces the same file format but is slower on large datasets.

## Exact Search (AES)

AES includes three search-space optimizations:

1. ordered vertex deletion;
2. mean-based candidate filtering; and
3. bound-based early termination.

Support maintenance uses lower and upper support bounds, exact calculation
only when the bounds are inconclusive, lazy pending-loss bitmaps, cascading
hyperedge deletion, and in-place DFS with undo-log rollback.

Run AES from the repository root:

```powershell
python Exact\advanced.py <dataset> `
  --query <query_vertex> `
  --k <k> `
  --alpha 0.5 `
  --workers 1
```

Example:

```powershell
python Exact\advanced.py query --query 127 --k 945 --alpha 0.5 --workers 8
```

### AES arguments

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `dataset` | Yes | - | Dataset name or directory path |
| `--query` | Yes | - | Query vertex ID |
| `--k` | Yes | - | Hyper-truss parameter; at least 2 |
| `--alpha` | No | `0.5` | Vertex-attribute weight in `[0, 1]` |
| `--workers` | No | `1` | First-level worker processes |
| `--distance-block-size` | No | `1024` | Exact diameter block size |
| `--output` | No | None | Complete JSON output path |
| `--force-preprocess` | No | Off | Rebuild all DenseTruss files |

To regenerate preprocessing explicitly:

```powershell
python Exact\advanced.py <dataset> --query <q> --k <k> --force-preprocess
```

Without `--output`, AES prints a concise JSON summary containing the selected
parameters, distance, community size, search time, and support-maintenance
statistics. With `--output`, the saved result also contains all returned
vertex and hyperedge IDs.

### AES tests

```powershell
python -m unittest discover -s Exact -p "test_aes.py" -v
```

The tests cover bound-pruning correctness, branch elimination, rollback,
support reconstruction, hyper-truss feasibility, constant-attribute
normalization, and the minimum feasible community-size bound.

## HDN-Index Construction

`Index/BuildIndex.py` implements the complete construction rather than the
sampled fast variant. It builds the initial alpha-aware dynamic navigation
graph and then constructs every hyper-truss layer with locked-edge repair.

Run complete construction:

```powershell
python Index\BuildIndex.py <dataset>
```

The multilayer index and entry points are written to:

```text
Data/<dataset>/Index/MultiLayer_DEG_without_range_Index.txt
Data/<dataset>/Index/MultiLayer_DEG_without_range_Seeds.txt
```

If the required adjacency or trussness files are unavailable, construction
runs the bundled preprocessing program before building the index.

## HDN-Index Search

`Index/Search.py` is the complete search paired with `BuildIndex.py`.

Set the query parameters near the top of `Index/Search.py`:

```python
MANUAL_QUERY_VERTEX_ID = 99
MANUAL_K_VALUE = 3
real_alpha = 0.75
ratio = 0.1
```

Then run:

```powershell
python Index\Search.py <dataset>
```

The program reads the selected dataset's DenseTruss files, multilayer index,
and layer entry points. Search timing results are appended to
`Index/SearchWithIndex_results.txt`.

## Performance Notes

- AES is exact and may explore exponentially many candidate communities in
  the worst case.
- AES parallelism distributes first-level deletion branches. Workers do not
  share a changing incumbent, preserving correctness but sometimes weakening
  pruning relative to sequential search.
- Exact dataset-diameter computation is quadratic. Reducing
  `--distance-block-size` lowers temporary memory usage without changing the
  result.
- Native preprocessing is recommended for large datasets.
- The complete HDN-Index constructs every effective layer and can require
  substantial construction time and storage on large datasets.

## Reproducibility

For reproducible experiments, record:

- the dataset name and version;
- query vertex, `k`, `alpha`, and retrieval ratio;
- worker count and distance block size;
- whether DenseTruss preprocessing was regenerated;
- Python, NumPy, and compiler/runtime versions; and
- the complete output statistics or saved JSON result.
