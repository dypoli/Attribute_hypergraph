from __future__ import annotations

from pathlib import Path

import numpy as np


PREPROCESSED_FILES = {
    "adjacency": "Adjacent.txt",
    "trussness": "Dense_Trussness.txt",
    "support": "Dense_Support.txt",
    "support_delete": "Dense_SupportInfo.txt",
    "overcount": "Complex.txt",
}


def resolve_dataset_dir(dataset: str | Path) -> Path:
    """Resolve a dataset path or a name under FinalVersion/Data."""
    candidate = Path(dataset)
    if candidate.is_dir():
        return candidate.resolve()

    data_root = Path(__file__).resolve().parents[1] / "Data"
    named_candidate = data_root / candidate
    if named_candidate.is_dir():
        return named_candidate.resolve()

    if data_root.is_dir() and len(candidate.parts) == 1:
        matches = [
            path
            for path in data_root.iterdir()
            if path.is_dir() and path.name.casefold() == candidate.name.casefold()
        ]
        if len(matches) == 1:
            return matches[0].resolve()

    raise FileNotFoundError(
        f"Dataset directory not found: {dataset}. Pass an absolute path or a "
        "dataset name under FinalVersion/Data."
    )


def _load_csr(path: Path) -> tuple[tuple[int, int], np.ndarray, np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Required matrix not found: {path}")

    with np.load(path, allow_pickle=False) as archive:
        required = {"shape", "indptr", "indices", "data"}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"{path} is missing CSR arrays: {sorted(missing)}")
        shape_values = np.asarray(archive["shape"]).reshape(-1)
        if shape_values.size != 2:
            raise ValueError(f"Invalid matrix shape in {path}: {shape_values!r}")
        shape = (int(shape_values[0]), int(shape_values[1]))
        indptr = np.asarray(archive["indptr"], dtype=np.int64)
        indices = np.asarray(archive["indices"], dtype=np.int64)
        values = np.asarray(archive["data"], dtype=np.float64)

    if indptr.size != shape[0] + 1:
        raise ValueError(f"Invalid indptr length in {path}")
    if indices.size != values.size or indptr[0] != 0 or indptr[-1] != indices.size:
        raise ValueError(f"Invalid CSR boundaries in {path}")
    return shape, indptr, indices, values


def load_hypergraph(path: Path) -> tuple[list[list[int]], list[list[int]]]:
    """Load the hyperedge-by-vertex CSR incidence matrix."""
    (edge_count, vertex_count), indptr, indices, values = _load_csr(path)
    edge_to_vertices: list[list[int]] = []
    vertex_to_edges: list[list[int]] = [[] for _ in range(vertex_count)]

    for edge in range(edge_count):
        start, end = int(indptr[edge]), int(indptr[edge + 1])
        vertices = sorted(
            {
                int(indices[position])
                for position in range(start, end)
                if values[position] != 0.0
            }
        )
        if not vertices:
            raise ValueError(f"Hyperedge {edge} is empty")
        if vertices[0] < 0 or vertices[-1] >= vertex_count:
            raise ValueError(f"Hyperedge {edge} contains an out-of-range vertex")
        edge_to_vertices.append(vertices)
        for vertex in vertices:
            vertex_to_edges[vertex].append(edge)

    return edge_to_vertices, vertex_to_edges


def load_feature_matrix(path: Path) -> np.ndarray:
    """Load an NPY array or a SciPy-compatible CSR NPZ as a dense matrix."""
    if not path.is_file():
        raise FileNotFoundError(f"Required attribute matrix not found: {path}")

    if path.suffix.casefold() == ".npy":
        matrix = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
        if matrix.ndim == 1:
            matrix = matrix[:, None]
        if matrix.ndim != 2:
            raise ValueError(f"Attribute matrix must be 1D or 2D: {path}")
        return matrix

    if path.suffix.casefold() != ".npz":
        raise ValueError(f"Unsupported attribute file: {path}")

    (row_count, column_count), indptr, indices, values = _load_csr(path)
    matrix = np.zeros((row_count, column_count), dtype=np.float64)
    for row in range(row_count):
        start, end = int(indptr[row]), int(indptr[row + 1])
        matrix[row, indices[start:end]] = values[start:end]
    return matrix


def load_dataset(
    dataset_dir: Path,
) -> tuple[list[list[int]], list[list[int]], np.ndarray, np.ndarray]:
    edge_to_vertices, vertex_to_edges = load_hypergraph(
        dataset_dir / "Hypergraph.npz"
    )
    vertex_features = load_feature_matrix(dataset_dir / "VertexAttribute.npz")
    edge_features = load_feature_matrix(dataset_dir / "HyperedgeAttribute.npz")

    if vertex_features.shape[0] != len(vertex_to_edges):
        raise ValueError("Vertex attribute count does not match the hypergraph")
    if edge_features.shape[0] != len(edge_to_vertices):
        raise ValueError("Hyperedge attribute count does not match the hypergraph")
    if not np.isfinite(vertex_features).all() or not np.isfinite(edge_features).all():
        raise ValueError("Attribute matrices must contain only finite values")

    return edge_to_vertices, vertex_to_edges, vertex_features, edge_features


def write_hypergraph_text(
    dataset_dir: Path, edge_to_vertices: list[list[int]]
) -> Path:
    """Write the comma-separated input consumed by the native support counter."""
    output = dataset_dir / "Hypergraph.txt"
    output.write_text(
        "".join(",".join(map(str, vertices)) + "\n" for vertices in edge_to_vertices),
        encoding="utf-8",
    )
    return output


def read_int_rows(path: Path, expected_rows: int | None = None) -> list[list[int]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required preprocessing file not found: {path}")
    rows = [
        [int(value) for value in line.split()]
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    if expected_rows is not None and len(rows) != expected_rows:
        raise ValueError(
            f"{path.name} has {len(rows)} rows; expected {expected_rows}"
        )
    return rows


def read_indexed_values(path: Path, expected_count: int) -> list[int]:
    if not path.is_file():
        raise FileNotFoundError(f"Required preprocessing file not found: {path}")
    values: list[int] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"Malformed line {line_number} in {path}")
        item_id, value = int(parts[0]), int(parts[1])
        if item_id != len(values):
            raise ValueError(
                f"Expected item id {len(values)}, got {item_id} in {path}"
            )
        values.append(value)
    if len(values) != expected_count:
        raise ValueError(
            f"{path.name} has {len(values)} entries; expected {expected_count}"
        )
    return values


def load_preprocessed(dataset_dir: Path, edge_count: int) -> dict[str, object]:
    dense_dir = dataset_dir / "DenseTruss"
    missing = [
        filename
        for filename in PREPROCESSED_FILES.values()
        if not (dense_dir / filename).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing DenseTruss inputs: " + ", ".join(sorted(missing))
        )

    adjacency = read_int_rows(dense_dir / PREPROCESSED_FILES["adjacency"], edge_count)
    support_delete = read_int_rows(
        dense_dir / PREPROCESSED_FILES["support_delete"], edge_count
    )
    overcount = read_int_rows(dense_dir / PREPROCESSED_FILES["overcount"], edge_count)
    for edge in range(edge_count):
        expected = len(adjacency[edge])
        if len(support_delete[edge]) != expected or len(overcount[edge]) != expected:
            raise ValueError(
                f"Preprocessing row length mismatch for hyperedge {edge}"
            )

    return {
        "adjacency": adjacency,
        "trussness": read_indexed_values(
            dense_dir / PREPROCESSED_FILES["trussness"], edge_count
        ),
        "support": read_indexed_values(
            dense_dir / PREPROCESSED_FILES["support"], edge_count
        ),
        "support_delete": support_delete,
        "overcount": overcount,
    }
