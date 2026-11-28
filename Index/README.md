# HDN-Index Construction and Search

This directory contains the complete HDN-Index construction and index-based
community-search implementation. It is self-contained except for Python,
NumPy, a C++ runtime for the bundled Windows preprocessing executable, and the
dataset files.

## Directory layout

```text
FinalVersion/
|-- Data/
|   `-- <dataset>/
`-- Index/
    |-- BuildIndex.py
    |-- Search.py
    |-- requirements.txt
    `-- support/
        |-- data_io.py
        |-- index_helpers.py
        |-- aes_helpers.py
        |-- candidate_truss.py
        |-- preprocessing.py
        `-- native/
            |-- Dense_Support_count.exe
            |-- Dense_Support_count.cpp
            |-- HelperFunc.h
            `-- read_data.cpp
```

## Requirements

- Python 3.10 or later
- NumPy 1.26 or later
- Windows C++ runtime required by `Dense_Support_count.exe`

Install the Python dependency from this directory:

```powershell
python -m pip install -r requirements.txt
```

## Dataset location and format

The default data root is:

```text
FinalCode/FinalVersion/Data
```

Pass either a dataset name under that directory or an absolute dataset path.
A raw dataset directory must initially contain:

```text
<dataset>/
|-- Hypergraph.npz
|-- VertexAttribute.npz
`-- HyperedgeAttribute.npz
```

The construction program creates `Hypergraph.txt` and the `DenseTruss`
preprocessing files when `Adjacent.txt` or `Dense_Trussness.txt` is missing.

## Build the complete HDN-Index

From the project root:

```powershell
python FinalCode\FinalVersion\Index\BuildIndex.py <dataset>
```

The complete multilayer index is written to:

```text
FinalVersion/Data/<dataset>/Index/MultiLayer_DEG_without_range_Index.txt
FinalVersion/Data/<dataset>/Index/MultiLayer_DEG_without_range_Seeds.txt
```

## Run the complete index search

Set the query parameters near the top of `Search.py`:

```python
MANUAL_QUERY_VERTEX_ID = 99
MANUAL_K_VALUE = 3
real_alpha = 0.75
ratio = 0.1
```

Then run:

```powershell
python FinalCode\FinalVersion\Index\Search.py <dataset>
```

The search reads the multilayer index, its entry-point file, and the
`DenseTruss` files from the selected dataset directory. Search timing results
are appended to `SearchWithIndex_results.txt` in this directory.

## Notes

- `BuildIndex.py` is the complete construction, not the sampled fast variant.
- `Search.py` is the complete search paired with that index.
- The two public entry points stay in the `Index` root. All internal Python and
  native dependencies are consolidated under `support`.
- Generated `DenseTruss` and `Index` directories belong inside each dataset;
  no files outside `FinalVersion/Index` and the selected dataset are required.
