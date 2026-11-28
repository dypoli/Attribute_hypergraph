# Exact Community Search on Attributed Hypergraphs (AES)

This directory contains the final, self-contained implementation of Advanced
Exact Search (AES) for community search on attributed hypergraphs.

Given an attributed hypergraph, a query vertex `q`, a structural parameter
`k`, and an attribute weight `alpha`, the program returns a community that:

1. contains the query vertex;
2. is a connected hyper `k`-truss; and
3. minimizes the query-centric average attribute distance.

The implementation includes automatic DenseTruss preprocessing, exact support
maintenance, all three search-space optimizations, optional first-level
parallelism, regression tests, and JSON result output.

## 1. Algorithm Overview

AES applies the following search-space optimizations:

1. **Ordered vertex deletion** eliminates duplicate communities produced by
   different deletion orders.
2. **Mean-based candidate filtering** considers a vertex for deletion only
   when its distance to the query is greater than the current community's
   average distance.
3. **Bound-based early termination** stops a DFS branch when its attribute
   distance lower bound is not smaller than the best solution found so far.

Hyper-truss maintenance uses:

- lower and upper bounds on hyperedge support;
- exact support calculation only when the bounds are inconclusive;
- lazy pending-loss bitmaps;
- cascading hyperedge deletion;
- in-place depth-first search with undo-log rollback; and
- optional process-based parallelism over first-level deletion branches.

## 2. Repository Layout

```text
FinalVersion/
├── Data/                       # Dataset directories
├── Exact/
│   ├── advanced.py             # Command-line entry point and result output
│   ├── aes.py                  # AES search and support maintenance
│   ├── data_io.py              # NPZ and DenseTruss input readers
│   ├── preprocessing.py        # Automatic DenseTruss preprocessing
│   ├── test_aes.py             # Regression tests
│   ├── requirements.txt        # Python dependencies
│   └── native/
│       ├── Dense_Support_count.cpp
│       ├── HelperFunc.h
│       └── read_data.cpp
└── Index/                       # Index-based search implementation
```

## 3. Requirements

- Python 3.10 or later
- NumPy 1.26 or later
- Optional: a C++17 compiler (`g++` or `clang++`)

Install the Python dependency:

```powershell
python -m pip install -r requirements.txt
```

A C++ compiler is optional. When a working compiler is available, the program
compiles and uses the native support counter. Otherwise, it automatically uses
the portable pure-Python implementation. The Python fallback produces the same
files but is slower on large hypergraphs.

## 4. Dataset Format

A dataset directory initially needs only these three files:

```text
<dataset>/
├── Hypergraph.npz
├── VertexAttribute.npz
└── HyperedgeAttribute.npz
```

Each file must be a SciPy CSR-compatible NPZ archive containing at least:

```text
shape.npy
indptr.npy
indices.npy
data.npy
```

The expected matrix layouts are:

| File | Rows | Columns | Meaning |
| --- | --- | --- | --- |
| `Hypergraph.npz` | hyperedges | vertices | A nonzero entry indicates incidence |
| `VertexAttribute.npz` | vertices | vertex features | Intrinsic vertex attributes |
| `HyperedgeAttribute.npz` | hyperedges | hyperedge features | Hyperedge attributes |

For every vertex, the program uses two representations:

- its intrinsic vertex-attribute vector; and
- the mean attribute vector of its incident hyperedges.

The two Euclidean distances are normalized by their dataset diameters and
combined using `alpha`. If an attribute space is constant and its diameter is
zero, its normalized distance is defined as zero.

## 5. Automatic DenseTruss Preprocessing

Before search, the program checks for:

```text
<dataset>/DenseTruss/
├── Adjacent.txt
├── Complex.txt
├── Dense_Support.txt
├── Dense_SupportInfo.txt
└── Dense_Trussness.txt
```

If any required file is missing or empty, all five files are regenerated:

- `Adjacent.txt`: adjacent hyperedges for every hyperedge;
- `Complex.txt`: duplicate dense-hyper-triangle counts for adjacent pairs;
- `Dense_Support.txt`: original hyperedge support values;
- `Dense_SupportInfo.txt`: directed support losses recorded during peeling;
- `Dense_Trussness.txt`: the hyper-truss number of every hyperedge.

The preprocessing pipeline is:

```text
NPZ incidence matrix
        |
        v
Hypergraph.txt
        |
        v
adjacency, support, and overcount computation
        |
        v
dense hyper-truss decomposition
        |
        v
DenseTruss files
```

When possible, support counting uses the bundled C++17 source. If compilation
or native execution is unavailable, preprocessing falls back to Python.

To regenerate all preprocessing files explicitly:

```powershell
python advanced.py query --query 127 --k 945 --force-preprocess
```

`--force-preprocess` removes and rebuilds the existing DenseTruss outputs for
the selected dataset.

## 6. Running AES

### From this directory

```powershell
python advanced.py query --query 127 --k 945 --alpha 0.5 --workers 8
```

### From the project root

```powershell
python FinalCode\FinalVersion\Exact\advanced.py query `
  --query 127 `
  --k 945 `
  --alpha 0.5 `
  --workers 8
```

The positional `dataset` argument can be:

- a dataset name under `FinalVersion/Data`;
- a relative path to a dataset directory; or
- an absolute path to a dataset directory.

### Command-Line Arguments

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `dataset` | Yes | - | Dataset name or directory path |
| `--query` | Yes | - | Query vertex ID |
| `--k` | Yes | - | Hyper-truss parameter; must be at least 2 |
| `--alpha` | No | `0.5` | Vertex-attribute weight in `[0, 1]` |
| `--workers` | No | `1` | Number of first-level worker processes |
| `--distance-block-size` | No | `1024` | Block size for exact diameter computation |
| `--output` | No | None | Path for the complete JSON result |
| `--force-preprocess` | No | Off | Rebuild all DenseTruss files |

Display command help:

```powershell
python advanced.py --help
```

## 7. Output

Without `--output`, the program prints a concise JSON summary:

```json
{
  "dataset": "query",
  "query_vertex": 127,
  "k": 945,
  "alpha": 0.5,
  "workers": 8,
  "preprocessing_generated": false,
  "distance": 0.2134,
  "vertex_count": 18,
  "hyperedge_count": 42,
  "search_seconds": 12.34,
  "stats": {
    "maintenance_calls": 120,
    "support_maintenance_events": 4500,
    "exact_support_calculations": 35,
    "exact_support_avoided": 4465,
    "avoided_by_upper_bound": 200,
    "avoided_by_lower_bound": 4265,
    "candidate_communities": 86,
    "bound_pruned_branches": 14
  }
}
```

When `--output` is provided, the saved JSON also contains:

- `vertex_ids`: vertex IDs in the returned community;
- `hyperedge_ids`: hyperedge IDs in the returned community.

Example:

```powershell
python advanced.py query --query 127 --k 945 --output result.json
```

`search_seconds` measures AES search only. It excludes dataset loading,
DenseTruss preprocessing, attribute aggregation, distance normalization, and
initial hyper-`k`-truss construction.

## 8. Testing

Run the complete test suite:

```powershell
python -m unittest -v test_aes.py
```

The tests cover:

- equivalence of optimal results with and without bound-based pruning;
- actual branch elimination by the attribute-distance lower bound;
- complete search-state restoration after rollback;
- hyper-truss feasibility of returned communities;
- reconstruction of exact support at different truss layers using
  `Dense_SupportInfo`;
- constant-attribute normalization without division by zero; and
- the minimum feasible community-size lower bound.

The preprocessing and search pipeline has also been validated end to end from
raw NPZ inputs through DenseTruss generation and AES execution.

## 9. Performance Notes

- AES is exact and can still explore an exponential number of candidate
  communities in the worst case.
- Parallel execution distributes only first-level deletion branches. Workers
  do not share a changing incumbent, which preserves correctness but may make
  parallel pruning slightly weaker than sequential pruning.
- Dataset diameters are computed exactly according to the objective. This is a
  quadratic-time operation; `--distance-block-size` controls temporary memory
  usage but does not change total computational complexity.
- A working C++17 compiler is strongly recommended for preprocessing large
  datasets. The Python support counter is intended primarily as a portable
  fallback.
- More workers do not always produce a faster run. Choose `--workers` based on
  available CPU cores, memory, and the number of first-level branches.

## 10. Troubleshooting

### The query vertex is not in a hyper-k-truss

Use a smaller `--k` value or select a query vertex with a larger hyper-truss
number.

### Preprocessing is very slow

Check whether `g++ --version` or `clang++ --version` runs successfully. Without
a working compiler, preprocessing uses the slower Python fallback.

### Diameter computation runs out of memory

Reduce `--distance-block-size`. This decreases the size of temporary distance
blocks without changing the exact result.

### Multiprocessing fails on Windows

Run the program through `advanced.py`, not from an interactive interpreter.
Use `--workers 1` first to validate the dataset and query parameters.

### Existing preprocessing must be rebuilt

Run:

```powershell
python advanced.py <dataset> --query <q> --k <k> --force-preprocess
```

## 11. Reproducibility

For reproducible experiments, record:

- the dataset name and version;
- `query`, `k`, and `alpha`;
- `workers` and `distance-block-size`;
- whether preprocessing was regenerated;
- Python, NumPy, and compiler versions; and
- the complete `stats` object from the JSON output.

