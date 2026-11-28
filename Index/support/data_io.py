from __future__ import annotations

import ast
import struct
import sys
import zipfile
from pathlib import Path
from typing import Any


FINAL_VERSION_DIR = Path(__file__).resolve().parents[2]
DATA_ROOT = FINAL_VERSION_DIR / "Data"
DEFAULT_DATASET = "DBLP"
DEFAULT_DATASET_DIR = DATA_ROOT / DEFAULT_DATASET
DEFAULT_HYPERGRAPH_NPZ = DEFAULT_DATASET_DIR / "Hypergraph.npz"
DEFAULT_VERTEX_ATTRIBUTES_NPZ = DEFAULT_DATASET_DIR / "VertexAttribute.npz"
DEFAULT_HYPEREDGE_ATTRIBUTES_NPZ = DEFAULT_DATASET_DIR / "HyperedgeAttribute.npz"


def resolve_dataset_dir(dataset: str | Path | None = None) -> Path:
    """Resolve a dataset name or path against FinalVersion/Data."""
    candidate = Path(dataset or DEFAULT_DATASET)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    elif candidate.parts and candidate.parts[0].casefold() == "data":
        resolved = (FINAL_VERSION_DIR / candidate).resolve()
    elif candidate.parts and candidate.parts[0].casefold() == "finalversion":
        resolved = (FINAL_VERSION_DIR.parent / candidate).resolve()
    elif candidate.parts and candidate.parts[0].casefold() == "finalcode":
        resolved = (FINAL_VERSION_DIR.parent.parent / candidate).resolve()
    else:
        resolved = (DATA_ROOT / candidate).resolve()

    if not resolved.is_dir() and len(candidate.parts) == 1:
        matching_dirs = [
            path for path in DATA_ROOT.iterdir()
            if path.is_dir() and path.name.casefold() == candidate.name.casefold()
        ]
        if len(matching_dirs) == 1:
            resolved = matching_dirs[0].resolve()

    if not resolved.is_dir():
        available = ", ".join(sorted(path.name for path in DATA_ROOT.iterdir() if path.is_dir()))
        raise FileNotFoundError(
            f"Dataset directory not found: {resolved}. Available datasets: {available}"
        )
    return resolved


def resolve_path(path: str | Path | None, default: Path) -> Path:
    if path is None:
        path = default
    path = Path(path)
    if not path.is_absolute():
        path = (FINAL_VERSION_DIR / path).resolve()
    return path


def resolve_hypergraph_path(path: str | Path | None = None) -> Path:
    return resolve_path(path, DEFAULT_HYPERGRAPH_NPZ)


def resolve_vertex_attributes_path(path: str | Path | None = None) -> Path:
    resolved = resolve_path(path, DEFAULT_VERTEX_ATTRIBUTES_NPZ)
    if not resolved.exists() and resolved.suffix.lower() == ".npy":
        alt_path = resolved.with_suffix(".npz")
        if alt_path.exists():
            return alt_path
    return resolved


def resolve_hyperedge_attributes_path(path: str | Path | None = None) -> Path:
    return resolve_path(path, DEFAULT_HYPEREDGE_ATTRIBUTES_NPZ)


resolve_attributes_path = resolve_vertex_attributes_path


def parse_npy_header(raw: bytes) -> tuple[dict, int]:
    if raw[:6] != b"\x93NUMPY":
        raise ValueError("Not a .npy payload")

    major = raw[6]
    if major == 1:
        header_len = struct.unpack_from("<H", raw, 8)[0]
        header_offset = 10
    elif major in (2, 3):
        header_len = struct.unpack_from("<I", raw, 8)[0]
        header_offset = 12
    else:
        raise ValueError(f"Unsupported .npy version: {major}")

    header_text = raw[header_offset : header_offset + header_len].decode("latin1").strip()
    header = ast.literal_eval(header_text)
    return header, header_offset + header_len


def element_count(shape: tuple[int, ...]) -> int:
    total = 1
    for dim in shape:
        total *= dim
    return total


def reshape_flat_values(values: list[Any], shape: tuple[int, ...]):
    """Reshape a flat list into nested Python lists according to shape."""
    if len(shape) == 0:
        if not values:
            raise ValueError("Cannot reshape an empty scalar payload")
        return values[0]

    if len(shape) == 1:
        return list(values[: shape[0]])

    step = element_count(shape[1:])
    return [
        reshape_flat_values(values[i * step : (i + 1) * step], shape[1:])
        for i in range(shape[0])
    ]


def decode_npy_payload(raw_data: bytes, descr: str, shape: tuple[int, ...]):
    count = element_count(shape)
    if count == 0:
        return []

    if descr.startswith("|S"):
        itemsize = int(descr[2:])
        values = [
            raw_data[i * itemsize : (i + 1) * itemsize]
            .rstrip(b"\x00")
            .decode("utf-8", errors="replace")
            for i in range(count)
        ]
        return reshape_flat_values(values, shape)

    kind = descr[1]
    itemsize = int(descr[2:])
    type_map = {
        "i": {1: "b", 2: "h", 4: "i", 8: "q"},
        "u": {1: "B", 2: "H", 4: "I", 8: "Q"},
        "f": {4: "f", 8: "d"},
        "b": {1: "?"},
    }
    if kind not in type_map or itemsize not in type_map[kind]:
        raise ValueError(f"Unsupported dtype: {descr}")

    endian = descr[0]
    if endian == "|":
        endian = "<"
    fmt = endian + (type_map[kind][itemsize] * count)
    values = struct.unpack_from(fmt, raw_data, 0)
    return reshape_flat_values(list(values), shape)


def read_npy_file(path: str | Path) -> tuple[Any, dict]:
    path = Path(path)
    if not path.is_absolute():
        path = (FINAL_VERSION_DIR / path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    raw = path.read_bytes()
    header, data_offset = parse_npy_header(raw)
    value = decode_npy_payload(raw[data_offset:], header["descr"], tuple(header["shape"]))
    return value, header


def read_npy_member(archive: zipfile.ZipFile, member_name: str):
    raw = archive.read(member_name)
    header, data_offset = parse_npy_header(raw)
    value = decode_npy_payload(raw[data_offset:], header["descr"], tuple(header["shape"]))
    return value, header


def read_csr_matrix(npz_path: str | Path, default_path: Path) -> tuple[tuple[int, int], list[int], list[int], list[float]]:
    path = resolve_path(npz_path, default_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with zipfile.ZipFile(path) as archive:
        members = {info.filename for info in archive.infolist()}
        required = {"indices.npy", "indptr.npy", "shape.npy", "data.npy"}
        missing = required - members
        if missing:
            raise ValueError(f"Missing npy members in archive: {sorted(missing)}")

        indices, _ = read_npy_member(archive, "indices.npy")
        indptr, _ = read_npy_member(archive, "indptr.npy")
        shape, _ = read_npy_member(archive, "shape.npy")
        data, _ = read_npy_member(archive, "data.npy")

        if "format.npy" in members:
            fmt, _ = read_npy_member(archive, "format.npy")
            if str(fmt).lower() != "csr":
                raise ValueError(f"Only CSR format is supported, got: {fmt!r}")

    if not isinstance(shape, (list, tuple)) or len(shape) != 2:
        raise ValueError(f"Unexpected matrix shape: {shape!r}")

    rows = int(shape[0])
    cols = int(shape[1])
    return (
        (rows, cols),
        [int(x) for x in indptr],
        [int(x) for x in indices],
        [float(x) for x in data],
    )


def load_hypergraph(npz_path: str | Path | None = None) -> tuple[list[list[int]], list[list[int]]]:
    """
    Read Hypergraph.npz and return:
    - hyperedge_to_vertices: list where index = hyperedge id, value = sorted vertex ids
    - vertex_to_hyperedges: list where index = vertex id, value = sorted hyperedge ids
    """
    (num_hyperedges, num_vertices), indptr, indices, data = read_csr_matrix(
        npz_path or DEFAULT_HYPERGRAPH_NPZ,
        DEFAULT_HYPERGRAPH_NPZ,
    )

    if len(indptr) != num_hyperedges + 1:
        raise ValueError(
            f"indptr length mismatch: expected {num_hyperedges + 1}, got {len(indptr)}"
        )
    if len(indices) != len(data):
        raise ValueError(f"indices/data length mismatch: {len(indices)} vs {len(data)}")
    if indptr[0] != 0 or indptr[-1] != len(indices):
        raise ValueError("indptr boundaries do not match indices length")

    hyperedge_to_vertices: list[list[int]] = []
    vertex_to_hyperedges: list[list[int]] = [[] for _ in range(num_vertices)]

    for hyperedge_id in range(num_hyperedges):
        start = indptr[hyperedge_id]
        end = indptr[hyperedge_id + 1]

        vertices = sorted(
            {
                int(indices[pos])
                for pos in range(start, end)
                if data[pos] != 0.0
            }
        )
        hyperedge_to_vertices.append(vertices)

        for vertex_id in vertices:
            if vertex_id < 0 or vertex_id >= num_vertices:
                raise ValueError(
                    f"Vertex id out of range: {vertex_id} not in [0, {num_vertices})"
                )
            vertex_to_hyperedges[vertex_id].append(hyperedge_id)

    for incident_edges in vertex_to_hyperedges:
        incident_edges.sort()

    return hyperedge_to_vertices, vertex_to_hyperedges


def write_hyperedge_to_vertices_txt(
    hyperedge_to_vertices: list[list[int]],
    hypergraph_path: str | Path | None = None,
    txt_path: str | Path | None = None,
) -> Path:
    """
    Write hyperedge_to_vertices to a txt file, one hyperedge per line.

    By default the file is written next to Hypergraph.npz using the same stem,
    for example: FinalVersion/Data/DBLP/Hypergraph.txt
    """
    source_path = resolve_hypergraph_path(hypergraph_path)
    output_path = Path(txt_path) if txt_path is not None else source_path.with_suffix(".txt")
    if not output_path.is_absolute():
        output_path = (Path(__file__).resolve().parent / output_path).resolve()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for vertices in hyperedge_to_vertices:
            f.write(",".join(str(vertex_id) for vertex_id in vertices))
            f.write("\n")

    return output_path


def load_feature_matrix(attributes_path: str | Path, default_path: Path):
    """
    Load a vertex or hyperedge feature matrix from NPZ/NPY.

    Returns:
    - 1D file: list of scalars
    - 2D file: list of row vectors

    CSR matrices are returned as dense lists of row vectors.
    """
    path = resolve_path(attributes_path, default_path)

    suffix = path.suffix.lower()
    if suffix == ".npz":
        (num_vertices, num_features), indptr, indices, data = read_csr_matrix(
            path,
            default_path,
        )
        dense = [[0.0] * num_features for _ in range(num_vertices)]
        for vertex_id in range(num_vertices):
            start = indptr[vertex_id]
            end = indptr[vertex_id + 1]
            row = dense[vertex_id]
            for pos in range(start, end):
                row[indices[pos]] = data[pos]
        return dense

    if suffix == ".npy":
        value, header = read_npy_file(path)
        shape = tuple(header["shape"])
        if len(shape) == 0:
            return value
        if len(shape) == 1:
            return list(value)
        if len(shape) == 2:
            return [list(row) for row in value]
        raise ValueError(f"Unsupported feature array shape: {shape!r}")

    raise ValueError(f"Unsupported attributes file type: {path.suffix!r}")


def load_vertex_features(attributes_path: str | Path | None = None):
    return load_feature_matrix(
        attributes_path or DEFAULT_VERTEX_ATTRIBUTES_NPZ,
        DEFAULT_VERTEX_ATTRIBUTES_NPZ,
    )


def load_hyperedge_features(attributes_path: str | Path | None = None):
    return load_feature_matrix(
        attributes_path or DEFAULT_HYPEREDGE_ATTRIBUTES_NPZ,
        DEFAULT_HYPEREDGE_ATTRIBUTES_NPZ,
    )


def _as_feature_row(row: Any) -> list[float]:
    if isinstance(row, (list, tuple)):
        return [float(x) for x in row]
    return [float(row)]


def load_hypergraph_with_features(
    hypergraph_path: str | Path | None = None,
    vertex_attributes_path: str | Path | None = None,
    hyperedge_attributes_path: str | Path | None = None,
):
    """
    Convenience wrapper that returns:
    - hyperedge_to_vertices
    - vertex_to_hyperedges
    - vertex_features
    - hyperedge_features
    """
    hyperedge_to_vertices, vertex_to_hyperedges = load_hypergraph(hypergraph_path)
    vertex_features = load_vertex_features(vertex_attributes_path)
    hyperedge_features = load_hyperedge_features(hyperedge_attributes_path)

    if len(vertex_features) != len(vertex_to_hyperedges):
        raise ValueError(
            f"Vertex feature count mismatch: {len(vertex_features)} vs {len(vertex_to_hyperedges)}"
        )

    if len(hyperedge_features) != len(hyperedge_to_vertices):
        raise ValueError(
            f"Hyperedge feature count mismatch: {len(hyperedge_features)} vs "
            f"{len(hyperedge_to_vertices)}"
        )
    return hyperedge_to_vertices, vertex_to_hyperedges, vertex_features, hyperedge_features


def main() -> None:
    dataset_dir = resolve_dataset_dir(sys.argv[1] if len(sys.argv) > 1 else None)
    hypergraph_path = dataset_dir / "Hypergraph.npz"
    vertex_attributes_path = dataset_dir / "VertexAttribute.npz"
    hyperedge_attributes_path = dataset_dir / "HyperedgeAttribute.npz"

    (
        hyperedge_to_vertices,
        vertex_to_hyperedges,
        vertex_features,
        hyperedge_features,
    ) = load_hypergraph_with_features(
        hypergraph_path,
        vertex_attributes_path,
        hyperedge_attributes_path,
    )
    output_txt_path = write_hyperedge_to_vertices_txt(hyperedge_to_vertices, hypergraph_path)

    print(f"Loaded hypergraph: {hypergraph_path}")
    print(f"Loaded vertex attributes: {vertex_attributes_path}")
    print(f"Loaded hyperedge attributes: {hyperedge_attributes_path}")
    print(f"Saved hyperedge list: {output_txt_path}")
    print(f"Hyperedges: {len(hyperedge_to_vertices)}")
    print(f"Vertices: {len(vertex_to_hyperedges)}")

    if hyperedge_to_vertices:
        print(f"First hyperedge vertices: {hyperedge_to_vertices[0]}")
    if vertex_to_hyperedges:
        print(f"First vertex incident hyperedges: {vertex_to_hyperedges[0]}")
    if vertex_features:
        first_vertex_feature = _as_feature_row(vertex_features[0])
        print(f"Vertex feature dim: {len(first_vertex_feature)}")
        print(f"First vertex feature preview: {first_vertex_feature[:10]}")
    if hyperedge_features:
        print(f"Hyperedge feature dim: {len(hyperedge_features[0])}")
        print(f"First hyperedge feature preview: {hyperedge_features[0][:10]}")


if __name__ == "__main__":
    main()
