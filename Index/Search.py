from __future__ import annotations

import json
import heapq
import math
import sys
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
import numpy as np
import time

FINAL_VERSION_DIR = Path(__file__).resolve().parent.parent

if __package__:
    from .support import data_io as rd
    from .support import index_helpers as hf
    from .support import aes_helpers as advanced_hf
    from .support import candidate_truss as candidate_truss_hf
else:
    from support import data_io as rd
    from support import index_helpers as hf
    from support import aes_helpers as advanced_hf
    from support import candidate_truss as candidate_truss_hf



#############  This is the hypergraph version of the dense model, which is used to find the hypergraph community that is most similar to the query vertex.  #############
# True: use the two manual values below. False: derive k from the percentage
# of the dataset's maximum trussness and automatically select a query vertex.
USE_MANUAL_K_AND_QUERY = True
MANUAL_QUERY_VERTEX_ID = 99
MANUAL_K_VALUE =3
K_MAX_PERCENTAGE = 1.0  # Can also be supplied as the second CLI argument.

query_vertex_id = MANUAL_QUERY_VERTEX_ID
k_value = MANUAL_K_VALUE
real_alpha=0.75
ratio = 0.1

# True: keep the current expansion rule and select every hyperedge with
# trussness >= k that contains at least one retrieved candidate vertex.
# False: select a hyperedge only when all of its vertices are retrieved
# candidate vertices.  retrieval_ratio=1.0 always bypasses both rules and
# uses the complete maximal k-truss component containing the query vertex.
USE_ANY_VERTEX_HYPEREDGE_EXPANSION = False

# Keep the Python process alive so static dataset/index files are loaded once.
# Enter "query_vertex k" repeatedly; enter "auto" to use the configured
# percentage mode, or "q" to exit.
INTERACTIVE_QUERY_MODE = False

# Keep the same dataset selection convention as MultiLayer_DEG.py.
DATA_DIR = (
    sys.argv[1]
    if __name__ == "__main__" and len(sys.argv) > 1
    else rd.DEFAULT_DATASET
)
DATASET_DIR = rd.resolve_dataset_dir(DATA_DIR)
INDEX_DIR = DATASET_DIR / "Index"
Truss_DIR = DATASET_DIR / "DenseTruss"

DEFAULT_HYPERGRAPH_NPZ = DATASET_DIR / "Hypergraph.npz"
DEFAULT_VERTEX_ATTRIBUTES_NPZ = DATASET_DIR / "VertexAttribute.npz"
DEFAULT_HYPEREDGE_ATTRIBUTES_NPZ = DATASET_DIR / "HyperedgeAttribute.npz"
DEFAULT_ADJACENT_TXT = DATASET_DIR / "DenseTruss/Adjacent.txt"
DEFAULT_TRUSSNESS_TXT = DATASET_DIR / "DenseTruss/Dense_Trussness.txt"
DEFAULT_SUPPORT_TXT = DATASET_DIR / "DenseTruss/Dense_Support.txt"
DEFAULT_SUPPORT_INFO_TXT = DATASET_DIR / "DenseTruss/Dense_SupportInfo.txt"
DEFAULT_MULTILAYER_DEG_INDEX_TXT = INDEX_DIR / "MultiLayer_DEG_without_range_Index.txt"
DEFAULT_MULTILAYER_DEG_SEEDS_TXT = INDEX_DIR / "MultiLayer_DEG_without_range_Seeds.txt"
DEFAULT_COMPLEX_TXT = Truss_DIR/"Complex.txt"
SEARCH_RESULTS_PATH = Path(__file__).resolve().parent / "SearchWithIndex_results.txt"


#############  The data directory for the hypergraph  #############
PARALLE_OR_NOT = True  # True enables first-level process parallelism.
THREAD_NUM = 1  # Maximum number of worker processes when PARALLE_OR_NOT is True.
PROGRESS_UPDATE_SECONDS = 30.0  # Print a heartbeat when no branch finishes.


def _format_duration(seconds: float | None) -> str:
    """Format a duration for progress and ETA messages."""

    if seconds is None or not math.isfinite(seconds):
        return "calculating"
    rounded_seconds = max(0, round(seconds))
    hours, remainder = divmod(rounded_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:d}h {minutes:02d}m {seconds:02d}s"
    if minutes:
        return f"{minutes:d}m {seconds:02d}s"
    return f"{seconds:d}s"


def _average_vertex_distance(
    vertex_ids: list[int],
    distance_list: list[float],
    query_vertex: int,
) -> float | None:
    """Return the mean query distance, excluding the query vertex itself."""

    distances = [
        float(distance_list[vertex_id])
        for vertex_id in vertex_ids
        if vertex_id != query_vertex
    ]
    if not distances:
        return None
    return math.fsum(distances) / len(distances)


def _format_average_distance(value: float | None) -> str:
    """Format a distance consistently in the prominent result summary."""

    return "None" if value is None else f"{value:.12f}"


def _print_search_progress(
    completed_tasks: int,
    total_tasks: int,
    progress_start: float,
    search_start: float,
    *,
    final: bool = False,
) -> None:
    """Print completed branches, elapsed time, and an approximate ETA."""

    now = time.perf_counter()
    progress_elapsed = now - progress_start
    search_elapsed = now - search_start
    if completed_tasks > 0 and completed_tasks < total_tasks:
        completion_rate = completed_tasks / progress_elapsed
        eta = (total_tasks - completed_tasks) / completion_rate
    elif total_tasks == 0 or completed_tasks >= total_tasks:
        eta = 0.0
    else:
        eta = None
    percentage = (
        100.0 if total_tasks == 0 else 100.0 * completed_tasks / total_tasks
    )
    print(
        f"[Search Progress] {completed_tasks}/{total_tasks} branches | "
        f"{percentage:.2f}% | elapsed={_format_duration(search_elapsed)} | "
        f"ETA={_format_duration(eta)}",
        end="\n" if final else "\r",
        flush=True,
    )


def _append_search_result(
    search_start: float,
    initial_distance: float | None,
    result_distance: float | None,
    status: str,
) -> float:
    """Append one search result without replacing any existing records."""

    elapsed = time.perf_counter() - search_start
    header = (
        "dataset\tquery_vertex\tk_value\tsearch_time_seconds\t"
        "initial_truss_average_distance\tresult_average_distance\tstatus\n"
    )
    needs_header = (
        not SEARCH_RESULTS_PATH.exists()
        or SEARCH_RESULTS_PATH.stat().st_size == 0
    )
    with SEARCH_RESULTS_PATH.open("a", encoding="utf-8", newline="\n") as output:
        if needs_header:
            output.write(header)
        output.write(
            f"{DATASET_DIR.name}\t{query_vertex_id}\t{k_value}\t"
            f"{elapsed:.6f}\t{initial_distance}\t{result_distance}\t"
            f"{status}\n"
        )

    print(f"[SearchWithIndex] Search time: {elapsed:.6f} s")
    print(f"[SearchWithIndex] Result appended to: {SEARCH_RESULTS_PATH}")
    return elapsed

@dataclass(frozen=True)
class SearchConfig:
    """Files required to initialize a multilayer DEG search process."""

    hypergraph_path: str | Path = DEFAULT_HYPERGRAPH_NPZ
    vertex_attributes_path: str | Path = DEFAULT_VERTEX_ATTRIBUTES_NPZ
    hyperedge_attributes_path: str | Path = DEFAULT_HYPEREDGE_ATTRIBUTES_NPZ
    adjacent_path: str | Path = DEFAULT_ADJACENT_TXT
    trussness_path: str | Path = DEFAULT_TRUSSNESS_TXT
    support_path: str | Path = DEFAULT_SUPPORT_TXT
    support_info_path: str | Path = DEFAULT_SUPPORT_INFO_TXT
    complex_path: str | Path = DEFAULT_COMPLEX_TXT
    multilayer_index_path: str | Path = DEFAULT_MULTILAYER_DEG_INDEX_TXT
    multilayer_seeds_path: str | Path = DEFAULT_MULTILAYER_DEG_SEEDS_TXT


@dataclass(frozen=True)
class LayeredDEGEdge:
    """A directed DEG edge and the inclusive layers where it exists."""

    k_min: int
    k_max: int

    def is_active(self, layer: int) -> bool:
        return self.k_min <= layer <= self.k_max


LayeredDEGGraph = list[dict[int, LayeredDEGEdge]]
SelectedDEGIndex = list[list[int]]



def _init_tree_worker(
    data: dict[str, Any],
    k_value: int,
    query_info: dict[str, Any],
    community_info: dict[str, Any],
) -> None:
    """Initialize one process with a read-only copy of the root search state."""
    global _WORKER_DATA
    global _WORKER_K_VALUE
    global _WORKER_QUERY_INFO
    global _WORKER_COMMUNITY_INFO

    _WORKER_DATA = data
    _WORKER_K_VALUE = k_value
    _WORKER_QUERY_INFO = query_info
    _WORKER_COMMUNITY_INFO = community_info


def _build_process(v_id: int) -> dict[str, float | list[int]]:
    """Build one first-level search branch in a worker process."""
    if (
        _WORKER_DATA is None
        or _WORKER_K_VALUE is None
        or _WORKER_QUERY_INFO is None
        or _WORKER_COMMUNITY_INFO is None
    ):
        raise RuntimeError("Tree worker has not been initialized")

    result = advanced_hf.Tree_Building_Dense_Model_Adv_3(
        _WORKER_DATA,
        _WORKER_K_VALUE,
        v_id,
        _WORKER_QUERY_INFO,
        _WORKER_COMMUNITY_INFO,
    )
    return result
 

def _resolve_path(path: str | Path) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = FINAL_VERSION_DIR / resolved
    return resolved.resolve()


def _require_nonempty_file(path: str | Path, description: str) -> Path:
    resolved = _resolve_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Missing {description}: {resolved}")
    if resolved.stat().st_size == 0:
        raise ValueError(f"{description} is empty: {resolved}")
    return resolved


def _json_object(line: str, path: Path, line_no: int) -> dict[str, Any]:
    try:
        value = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Malformed JSON in {path} at line {line_no}: {exc.msg}"
        ) from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path} at line {line_no}")
    return value


def _integer_field(
    record: dict[str, Any], key: str, context: str, minimum: int = 0,
) -> int:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(
            f"{context}.{key} must be an integer greater than or equal to {minimum}"
        )
    return value


def _finite_float_field(
    record: dict[str, Any], key: str, context: str,
) -> float:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context}.{key} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{context}.{key} must be a finite number")
    return result


def _read_nonempty_lines(path: Path):
    with path.open("r", encoding="utf-8") as source:
        for line_no, line in enumerate(source, start=1):
            stripped = line.strip()
            if stripped:
                yield line_no, stripped


def ReadMultiLayerDEGIndex(
    index_path: str | Path = DEFAULT_MULTILAYER_DEG_INDEX_TXT,
) -> tuple[dict[str, Any], LayeredDEGGraph, list[int]]:
    """Read and validate MultiLayer_DEG_without_range_Index.txt."""

    path = _require_nonempty_file(index_path, "multilayer DEG index")
    lines = _read_nonempty_lines(path)
    try:
        metadata_line_no, metadata_text = next(lines)
    except StopIteration as exc:
        raise ValueError(f"Multilayer DEG index is empty: {path}") from exc

    metadata = _json_object(metadata_text, path, metadata_line_no)
    if metadata.get("format") != "Multilayer-DEG-without-range-1":
        raise ValueError(
            f"Unsupported multilayer DEG format in {path}: {metadata.get('format')!r}"
        )
    if metadata.get("distance") != "normalized_euclidean":
        raise ValueError(
            f"Unsupported distance in {path}: {metadata.get('distance')!r}"
        )

    vertex_count = _integer_field(metadata, "vertex_count", "metadata", 1)
    maximum_layer = _integer_field(metadata, "maximum_layer", "metadata")
    max_edges = _integer_field(metadata, "max_edges", "metadata", 1)
    _integer_field(metadata, "ef_construction", "metadata", 1)
    e_max = _finite_float_field(metadata, "e_max", "metadata")
    s_max = _finite_float_field(metadata, "s_max", "metadata")
    threshold = _finite_float_field(
        metadata, "selection_range", "metadata",
    )
    if e_max < 0.0 or s_max < 0.0:
        raise ValueError("metadata.e_max and metadata.s_max cannot be negative")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("metadata.selection_range must be in [0, 1]")

    expected_feature_order = ["vertex", "average_incident_hyperedge"]
    if metadata.get("feature_order") != expected_feature_order:
        raise ValueError(
            "metadata.feature_order must be "
            f"{expected_feature_order}, got {metadata.get('feature_order')!r}"
        )
    feature_dimensions = metadata.get("feature_dimensions")
    if (
        not isinstance(feature_dimensions, list)
        or len(feature_dimensions) != 2
        or any(
            isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or dimension < 0
            for dimension in feature_dimensions
        )
    ):
        raise ValueError(
            "metadata.feature_dimensions must contain two nonnegative integers"
        )

    raw_statistics = metadata.get("layer_statistics", {})
    if not isinstance(raw_statistics, dict):
        raise ValueError("metadata.layer_statistics must be an object")
    layer_statistics: dict[int, dict[str, Any]] = {}
    for raw_layer, statistics in raw_statistics.items():
        try:
            layer = int(raw_layer)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid layer_statistics key: {raw_layer!r}"
            ) from exc
        if layer < 0 or str(layer) != str(raw_layer):
            raise ValueError(f"Invalid layer_statistics key: {raw_layer!r}")
        if not isinstance(statistics, dict):
            raise ValueError(f"layer_statistics[{layer}] must be an object")
        layer_statistics[layer] = statistics
    if layer_statistics and set(layer_statistics) != set(range(maximum_layer + 1)):
        raise ValueError(
            "metadata.layer_statistics must contain every layer from 0 through "
            f"{maximum_layer}"
        )
    metadata["layer_statistics"] = layer_statistics

    rows: dict[int, tuple[int, dict[int, LayeredDEGEdge]]] = {}
    for line_no, text in lines:
        row = _json_object(text, path, line_no)
        context = f"index line {line_no}"
        vertex_id = _integer_field(row, "vertex_id", context)
        if vertex_id >= vertex_count:
            raise ValueError(
                f"{context}.vertex_id {vertex_id} is outside [0, {vertex_count})"
            )
        if vertex_id in rows:
            raise ValueError(f"Duplicate vertex_id {vertex_id} in {path}")
        max_trussness = _integer_field(row, "max_trussness", context)

        raw_neighbors = row.get("neighbors")
        if not isinstance(raw_neighbors, list):
            raise ValueError(f"{context}.neighbors must be a list")
        neighbors: dict[int, LayeredDEGEdge] = {}
        for position, raw_neighbor in enumerate(raw_neighbors):
            edge_context = f"{context}.neighbors[{position}]"
            if not isinstance(raw_neighbor, dict):
                raise ValueError(f"{edge_context} must be an object")
            neighbor = _integer_field(raw_neighbor, "vertex_id", edge_context)
            if neighbor >= vertex_count:
                raise ValueError(
                    f"{edge_context}.vertex_id {neighbor} is outside "
                    f"[0, {vertex_count})"
                )
            if neighbor == vertex_id:
                raise ValueError(f"Self edge {vertex_id}->{neighbor} is not allowed")
            if neighbor in neighbors:
                raise ValueError(
                    f"Duplicate edge {vertex_id}->{neighbor} in index line {line_no}"
                )

            k_min = _integer_field(raw_neighbor, "k_min", edge_context)
            k_max = _integer_field(raw_neighbor, "k_max", edge_context)
            if k_min > k_max:
                raise ValueError(f"{edge_context} has k_min greater than k_max")

            neighbors[neighbor] = LayeredDEGEdge(
                k_min=k_min,
                k_max=k_max,
            )
        rows[vertex_id] = max_trussness, neighbors

    expected_vertices = set(range(vertex_count))
    if set(rows) != expected_vertices:
        missing = sorted(expected_vertices - set(rows))
        raise ValueError(
            f"Index must contain one row per vertex; missing vertex IDs: {missing[:10]}"
        )

    graph = [rows[vertex][1] for vertex in range(vertex_count)]
    vertex_trussness = [rows[vertex][0] for vertex in range(vertex_count)]
    if max(vertex_trussness, default=0) != maximum_layer:
        raise ValueError(
            "metadata.maximum_layer does not match the vertex max-trussness values"
        )

    for source, neighbors in enumerate(graph):
        degree_events: dict[int, int] = {}
        for neighbor, edge in neighbors.items():
            expected_k_max = min(
                vertex_trussness[source], vertex_trussness[neighbor],
            )
            if edge.k_max != expected_k_max:
                raise ValueError(
                    f"Edge {source}->{neighbor} has k_max={edge.k_max}, expected "
                    f"{expected_k_max}"
                )
            degree_events[edge.k_min] = degree_events.get(edge.k_min, 0) + 1
            end_event = edge.k_max + 1
            degree_events[end_event] = degree_events.get(end_event, 0) - 1

        active_degree = 0
        for layer in sorted(degree_events):
            active_degree += degree_events[layer]
            if active_degree > max_edges:
                raise ValueError(
                    f"Vertex {source} has {active_degree} active edges at layer "
                    f"{layer}, exceeding max_edges={max_edges}"
                )

    return metadata, graph, vertex_trussness


def ReadMultiLayerDEGSeeds(
    seeds_path: str | Path = DEFAULT_MULTILAYER_DEG_SEEDS_TXT,
    *,
    vertex_trussness: list[int],
    maximum_layer: int,
) -> dict[int, list[int]]:
    """Read and validate the entry points saved for every truss layer."""

    path = _require_nonempty_file(seeds_path, "multilayer DEG entry points")
    layer_entry_points: dict[int, list[int]] = {}
    vertex_count = len(vertex_trussness)

    for line_no, text in _read_nonempty_lines(path):
        row = _json_object(text, path, line_no)
        context = f"seed line {line_no}"
        layer = _integer_field(row, "k", context)
        if layer > maximum_layer:
            raise ValueError(
                f"{context}.k {layer} exceeds maximum layer {maximum_layer}"
            )
        if layer in layer_entry_points:
            raise ValueError(f"Duplicate seed layer {layer} in {path}")
        raw_entry_points = row.get("entry_points")
        if not isinstance(raw_entry_points, list) or not raw_entry_points:
            raise ValueError(f"{context}.entry_points must be a nonempty list")

        entry_points: list[int] = []
        seen: set[int] = set()
        for position, entry_point in enumerate(raw_entry_points):
            if (
                isinstance(entry_point, bool)
                or not isinstance(entry_point, int)
                or not 0 <= entry_point < vertex_count
            ):
                raise ValueError(
                    f"{context}.entry_points[{position}] is not a valid vertex ID"
                )
            if entry_point in seen:
                raise ValueError(
                    f"Duplicate entry point {entry_point} for layer {layer}"
                )
            if vertex_trussness[entry_point] < layer:
                raise ValueError(
                    f"Entry point {entry_point} does not exist at layer {layer}"
                )
            seen.add(entry_point)
            entry_points.append(entry_point)
        layer_entry_points[layer] = entry_points

    expected_layers = set(range(maximum_layer + 1))
    if set(layer_entry_points) != expected_layers:
        missing = sorted(expected_layers - set(layer_entry_points))
        extra = sorted(set(layer_entry_points) - expected_layers)
        raise ValueError(
            "Entry-point file must contain every layer from 0 through "
            f"{maximum_layer}; missing={missing[:10]}, extra={extra[:10]}"
        )
    return layer_entry_points


def ActiveNeighborsAtLayer(
    graph: LayeredDEGGraph,
    vertex: int,
    layer: int,
) -> list[int]:
    """Return one vertex's neighbors active at the requested truss layer."""

    if not 0 <= vertex < len(graph):
        raise IndexError(f"Vertex {vertex} is outside [0, {len(graph)})")
    if layer < 0:
        raise ValueError("layer cannot be negative")
    return sorted(
        neighbor
        for neighbor, edge in graph[vertex].items()
        if edge.is_active(layer)
    )


def ExtractDEGIndex(
    graph: LayeredDEGGraph,
    vertex_trussness: list[int],
    layer: int,
    alpha: float,
) -> tuple[SelectedDEGIndex, list[int]]:
    """Extract one fixed-k index and its 0/1 vertex mask.

    Alpha is still validated for the query-distance calculation, but without-
    range edges are selected only by their layer bounds.
    """

    if len(graph) != len(vertex_trussness):
        raise ValueError("Graph and vertex trussness counts do not match")
    if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
        raise ValueError("k_value must be a nonnegative integer")
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(float(alpha))
        or not 0.0 <= float(alpha) <= 1.0
    ):
        raise ValueError("real_alpha must be a finite number in [0, 1]")

    selected_index: SelectedDEGIndex = [[] for _ in graph]
    selected_vertices = [0] * len(graph)
    for vertex, max_trussness in enumerate(vertex_trussness):
        if max_trussness < layer:
            continue
        selected_vertices[vertex] = 1
        selected_index[vertex] = ActiveNeighborsAtLayer(
            graph,
            vertex,
            layer,
        )
    return selected_index, selected_vertices


def CalculateQueryDistanceList(
    vertex_combined_features: list[list[list[float]]],
    query_vertex: int,
    alpha: float,
    normalizers: tuple[float, float],
) -> list[float]:
    """Calculate Equation 1 distance from the query to every vertex."""

    vertex_count = len(vertex_combined_features)
    if (
        isinstance(query_vertex, bool)
        or not isinstance(query_vertex, int)
        or not 0 <= query_vertex < vertex_count
    ):
        raise IndexError(
            f"query_vertex_id={query_vertex} is outside [0, {vertex_count})"
        )
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(float(alpha))
        or not 0.0 <= float(alpha) <= 1.0
    ):
        raise ValueError("real_alpha must be a finite number in [0, 1]")
    if len(normalizers) != 2 or any(
        not math.isfinite(float(value)) or float(value) < 0.0
        for value in normalizers
    ):
        raise ValueError("Distance normalizers must contain two finite values >= 0")

    fixed_alpha = float(alpha)
    query_features = vertex_combined_features[query_vertex]
    if len(query_features) != 2:
        raise ValueError("The query vertex must have exactly two feature vectors")

    distance_list: list[float] = []
    for vertex, features in enumerate(vertex_combined_features):
        if len(features) != 2:
            raise ValueError(
                f"Vertex {vertex} must have exactly two feature vectors"
            )
        normalized_distances = []
        for modality in (0, 1):
            distance = math.dist(
                query_features[modality],
                features[modality],
            )
            if not math.isfinite(distance):
                raise ValueError(
                    f"Distance from query vertex to vertex {vertex} is not finite"
                )
            normalizer = float(normalizers[modality])
            normalized_distances.append(
                distance / normalizer if normalizer > 0.0 else 0.0
            )
        distance_list.append(
            fixed_alpha * normalized_distances[0]
            + (1.0 - fixed_alpha) * normalized_distances[1]
        )
    return distance_list


def SearchRelatedVertices(
    selected_vertices: list[int],
    selected_deg_index: SelectedDEGIndex,
    selected_entry_points: list[int],
    distance_list: list[float],
    query_vertex: int,
    ratio: float,
) -> list[int]:
    """Search the fixed DEG index and return the chosen vertices as a 0/1 mask."""

    vertex_count = len(selected_vertices)
    if len(selected_deg_index) != vertex_count:
        raise ValueError("Selected DEG index and vertex-mask sizes do not match")
    if len(distance_list) != vertex_count:
        raise ValueError("Distance list and vertex-mask sizes do not match")
    if any(
        isinstance(selected, bool)
        or not isinstance(selected, int)
        or selected not in (0, 1)
        for selected in selected_vertices
    ):
        raise ValueError("selected_vertices must be a 0/1 integer mask")
    if (
        isinstance(query_vertex, bool)
        or not isinstance(query_vertex, int)
        or not 0 <= query_vertex < vertex_count
    ):
        raise IndexError(
            f"query_vertex_id={query_vertex} is outside [0, {vertex_count})"
        )
    if selected_vertices[query_vertex] != 1:
        raise ValueError("The query vertex is not present in the selected k layer")
    if (
        isinstance(ratio, bool)
        or not isinstance(ratio, (int, float))
        or not math.isfinite(float(ratio))
        or not 0.0 < float(ratio) <= 1.0
    ):
        raise ValueError("ratio must be a finite number in (0, 1]")
    for vertex, distance in enumerate(distance_list):
        if (
            isinstance(distance, bool)
            or not isinstance(distance, (int, float))
            or not math.isfinite(float(distance))
            or float(distance) < 0.0
        ):
            raise ValueError(
                f"distance_list[{vertex}] must be a finite nonnegative number"
            )
    for source, neighbors in enumerate(selected_deg_index):
        if selected_vertices[source] == 0 and neighbors:
            raise ValueError(
                f"Inactive vertex {source} has neighbors in selected_deg_index"
            )
        for neighbor in neighbors:
            if (
                isinstance(neighbor, bool)
                or not isinstance(neighbor, int)
                or not 0 <= neighbor < vertex_count
            ):
                raise IndexError(
                    f"Vertex {source} has invalid selected neighbor {neighbor}"
                )
            if selected_vertices[neighbor] != 1:
                raise ValueError(
                    f"Vertex {source} has inactive selected neighbor {neighbor}"
                )

    layer_vertex_count = sum(selected_vertices)
    if layer_vertex_count == 0:
        raise ValueError("The selected k layer contains no vertices")

    # The user-requested full-layer case does not run graph search.
    if float(ratio) == 1.0:
        return list(selected_vertices)

    result_limit = max(1, math.ceil(float(ratio) * layer_vertex_count))
    candidate_heap: list[tuple[float, int]] = []
    # Python has a min-heap. Negative values make this a max-heap whose root
    # is the currently worst result; larger vertex IDs lose distance ties.
    result_heap: list[tuple[float, int]] = []
    visited: set[int] = set()

    if not selected_entry_points:
        raise ValueError("No entry points are available for the selected k layer")
    for entry_point in selected_entry_points:
        if (
            isinstance(entry_point, bool)
            or not isinstance(entry_point, int)
            or not 0 <= entry_point < vertex_count
        ):
            raise IndexError(f"Invalid selected entry point {entry_point}")
        if selected_vertices[entry_point] != 1:
            raise ValueError(
                f"Entry point {entry_point} is not present in the selected k layer"
            )
        if entry_point in visited:
            continue
        visited.add(entry_point)
        distance = float(distance_list[entry_point])
        heapq.heappush(candidate_heap, (distance, entry_point))
        heapq.heappush(result_heap, (-distance, -entry_point))
        if len(result_heap) > result_limit:
            heapq.heappop(result_heap)

    while candidate_heap:
        current_distance, current_vertex = heapq.heappop(candidate_heap)
        worst_result_distance = -result_heap[0][0]
        if (
            len(result_heap) >= result_limit
            and current_distance > worst_result_distance
        ):
            break

        for neighbor in selected_deg_index[current_vertex]:
            if neighbor in visited:
                continue
            visited.add(neighbor)
            neighbor_distance = float(distance_list[neighbor])

            should_add = len(result_heap) < result_limit
            if not should_add:
                worst_distance = -result_heap[0][0]
                worst_vertex = -result_heap[0][1]
                should_add = (neighbor_distance, neighbor) < (
                    worst_distance,
                    worst_vertex,
                )
            if not should_add:
                continue

            heapq.heappush(candidate_heap, (neighbor_distance, neighbor))
            heapq.heappush(result_heap, (-neighbor_distance, -neighbor))
            if len(result_heap) > result_limit:
                heapq.heappop(result_heap)

    query_related_vertices = [0] * vertex_count
    for _, negative_vertex in result_heap:
        query_related_vertices[-negative_vertex] = 1
    return query_related_vertices


@lru_cache(maxsize=4)
def _load_hypergraph_and_features_cached(
    hypergraph_path: str,
    vertex_attributes_path: str,
    hyperedge_attributes_path: str,
) -> tuple[
    list[list[int]],
    list[list[int]],
    Any,
    Any,
    Any,
]:
    """Load immutable hypergraph/feature data once per file combination."""

    print("[Data Cache] Loading hypergraph and feature files...", flush=True)
    (
        hyperedge_to_vertices,
        vertex_to_hyperedges,
        vertex_features,
        hyperedge_features,
    ) = rd.load_hypergraph_with_features(
        Path(hypergraph_path),
        Path(vertex_attributes_path),
        Path(hyperedge_attributes_path),
    )
    vertex_combined_features = hf.build_vertex_features_from_loaded_attributes(
        vertex_features,
        hyperedge_features,
        vertex_to_hyperedges,
    )
    return (
        hyperedge_to_vertices,
        vertex_to_hyperedges,
        vertex_features,
        hyperedge_features,
        vertex_combined_features,
    )


@lru_cache(maxsize=16)
def _read_adjacency_cached(path: str) -> list[list[int]]:
    print(f"[Data Cache] Parsing adjacency data: {path}", flush=True)
    return hf.ReadAdjacentList_without_delete(Path(path))


@lru_cache(maxsize=8)
def _read_support_cached(path: str) -> list[int]:
    print(f"[Data Cache] Parsing support data: {path}", flush=True)
    return hf.ReadSupport_without_delete(Path(path))


@lru_cache(maxsize=4)
def _read_multilayer_index_cached(
    path: str,
) -> tuple[dict[str, Any], LayeredDEGGraph, list[int]]:
    print(f"[Data Cache] Parsing multilayer DEG index: {path}", flush=True)
    return ReadMultiLayerDEGIndex(Path(path))


@lru_cache(maxsize=4)
def _read_multilayer_seeds_cached(
    path: str,
    vertex_trussness: tuple[int, ...],
    maximum_layer: int,
) -> list[list[int]]:
    print(f"[Data Cache] Parsing multilayer DEG seeds: {path}", flush=True)
    return ReadMultiLayerDEGSeeds(
        Path(path),
        vertex_trussness=list(vertex_trussness),
        maximum_layer=maximum_layer,
    )


@lru_cache(maxsize=4)
def _validate_adjacency_cached(path: str, hyperedge_count: int) -> None:
    """Run the full adjacency bounds scan only on the first query."""

    adjacency = _read_adjacency_cached(path)
    if len(adjacency) != hyperedge_count:
        raise ValueError(
            "Adjacent.txt row count does not match the hyperedge count: "
            f"{len(adjacency)} vs {hyperedge_count}"
        )
    for hyperedge, adjacent_hyperedges in enumerate(adjacency):
        for adjacent_hyperedge in adjacent_hyperedges:
            if not 0 <= adjacent_hyperedge < hyperedge_count:
                raise ValueError(
                    f"Hyperedge {hyperedge} has invalid adjacent hyperedge "
                    f"{adjacent_hyperedge}"
                )


@lru_cache(maxsize=4)
def _vertex_max_trussness_cached(
    hypergraph_path: str,
    vertex_attributes_path: str,
    hyperedge_attributes_path: str,
    trussness_path: str,
) -> tuple[int, ...]:
    _, vertex_to_hyperedges, _, _, _ = (
        _load_hypergraph_and_features_cached(
            hypergraph_path,
            vertex_attributes_path,
            hyperedge_attributes_path,
        )
    )
    hyperedge_trussness = _read_support_cached(trussness_path)
    return tuple(
        max(
            (hyperedge_trussness[edge] for edge in incident_hyperedges),
            default=0,
        )
        for incident_hyperedges in vertex_to_hyperedges
    )


@lru_cache(maxsize=4)
def _feature_dimensions_cached(
    hypergraph_path: str,
    vertex_attributes_path: str,
    hyperedge_attributes_path: str,
) -> tuple[int, int]:
    _, _, _, _, combined_features = _load_hypergraph_and_features_cached(
        hypergraph_path,
        vertex_attributes_path,
        hyperedge_attributes_path,
    )
    if not combined_features:
        raise ValueError("The dataset contains no vertex features")
    expected = tuple(
        len(combined_features[0][modality]) for modality in (0, 1)
    )
    for vertex, features in enumerate(combined_features):
        dimensions = tuple(len(features[modality]) for modality in (0, 1))
        if dimensions != expected:
            raise ValueError(
                f"Vertex {vertex} has feature dimensions {dimensions}; "
                f"expected {expected}"
            )
    return expected


@lru_cache(maxsize=4)
def _edge_record_count_cached(index_path: str) -> int:
    _, graph, _ = _read_multilayer_index_cached(index_path)
    return sum(len(neighbors) for neighbors in graph)


def _select_fast_query_vertex(
    k: int,
    hyperedge_trussness: list[int],
    vertex_trussness: list[int],
    eligible_vertices: list[int],
    hyperedge_to_vertices: list[list[int]],
    vertex_to_hyperedges: list[list[int]],
    hyperedge_adjacency: list[list[int]],
) -> tuple[int, dict[str, int]]:
    """Select a deterministic query from a small maximal-k component."""

    hyperedge_count = len(hyperedge_to_vertices)
    if len(hyperedge_adjacency) != hyperedge_count:
        raise ValueError(
            "Hyperedge adjacency row count does not match hyperedge count"
        )

    active_hyperedge = bytearray(
        trussness >= k for trussness in hyperedge_trussness
    )
    eligible_set = set(eligible_vertices)
    visited = bytearray(hyperedge_count)
    best_vertex: int | None = None
    best_score: tuple[int, int, int, int, int, int] | None = None
    best_info: dict[str, int] | None = None
    eligible_component_count = 0

    for start_hyperedge in range(hyperedge_count):
        if visited[start_hyperedge] or not active_hyperedge[start_hyperedge]:
            continue

        queue = deque([start_hyperedge])
        visited[start_hyperedge] = 1
        component_hyperedge_count = 0
        component_vertices: set[int] = set()

        while queue:
            hyperedge = queue.popleft()
            component_hyperedge_count += 1
            component_vertices.update(hyperedge_to_vertices[hyperedge])
            for neighbor in hyperedge_adjacency[hyperedge]:
                if active_hyperedge[neighbor] and not visited[neighbor]:
                    visited[neighbor] = 1
                    queue.append(neighbor)

        component_candidates = component_vertices & eligible_set
        if not component_candidates:
            continue
        eligible_component_count += 1

        candidate = min(
            component_candidates,
            key=lambda vertex: (
                sum(
                    active_hyperedge[hyperedge]
                    for hyperedge in vertex_to_hyperedges[vertex]
                ),
                vertex_trussness[vertex],
                len(vertex_to_hyperedges[vertex]),
                vertex,
            ),
        )
        active_incident_count = sum(
            active_hyperedge[hyperedge]
            for hyperedge in vertex_to_hyperedges[candidate]
        )
        score = (
            component_hyperedge_count,
            active_incident_count,
            len(component_vertices),
            vertex_trussness[candidate],
            len(vertex_to_hyperedges[candidate]),
            candidate,
        )
        if best_score is None or score < best_score:
            best_score = score
            best_vertex = candidate
            best_info = {
                "component_vertices": len(component_vertices),
                "component_hyperedges": component_hyperedge_count,
                "active_incident_hyperedges": active_incident_count,
            }

    if best_vertex is None or best_info is None:
        raise ValueError(f"No eligible query vertex was found for k={k}")
    best_info["eligible_components"] = eligible_component_count
    return best_vertex, best_info


def main(
    config: SearchConfig | None = None,
    *,
    query_vertex_override: int | None = None,
    k_value_override: int | None = None,
) -> dict[str, Any] | None:
    """Load all data needed by the future multilayer DEG query algorithm."""

    global ratio
    global query_vertex_id
    global k_value
    global K_MAX_PERCENTAGE
    runtime_config = config or SearchConfig()

    if (query_vertex_override is None) != (k_value_override is None):
        raise ValueError(
            "query_vertex_override and k_value_override must be supplied together"
        )

    if (
        not USE_MANUAL_K_AND_QUERY
        and __name__ == "__main__"
        and len(sys.argv) > 2
    ):
        try:
            K_MAX_PERCENTAGE = float(sys.argv[2])
        except ValueError as error:
            raise ValueError(
                "k maximum percentage must be a number from 0 to 100"
            ) from error

    configured_paths = {
        "hypergraph": runtime_config.hypergraph_path,
        "vertex_attributes": runtime_config.vertex_attributes_path,
        "hyperedge_attributes": runtime_config.hyperedge_attributes_path,
        "adjacency": runtime_config.adjacent_path,
        "trussness": runtime_config.trussness_path,
        "support": runtime_config.support_path,
        "support_info": runtime_config.support_info_path,
        "complex": runtime_config.complex_path,
        "multilayer_index": runtime_config.multilayer_index_path,
        "multilayer_seeds": runtime_config.multilayer_seeds_path,
    }
    print("[Startup Parameters] ----------------------------------------")
    print(f"[Startup Parameters] dataset={DATASET_DIR}")
    print(
        "[Startup Parameters] query_mode="
        f"{'manual' if USE_MANUAL_K_AND_QUERY else 'maximum_k_percentage'}"
    )
    print(
        f"[Startup Parameters] manual_query_vertex="
        f"{MANUAL_QUERY_VERTEX_ID}"
    )
    print(f"[Startup Parameters] manual_k={MANUAL_K_VALUE}")
    print(
        f"[Startup Parameters] k_max_percentage="
        f"{K_MAX_PERCENTAGE:g}%"
    )
    print(f"[Startup Parameters] alpha={real_alpha}")
    print(f"[Startup Parameters] retrieval_ratio={ratio}")
    print(
        "[Startup Parameters] candidate_hyperedge_mode="
        + (
            "contains_at_least_one_candidate_vertex"
            if USE_ANY_VERTEX_HYPEREDGE_EXPANSION
            else "all_vertices_are_candidate_vertices"
        )
    )
    print(f"[Startup Parameters] parallel={PARALLE_OR_NOT}")
    print(f"[Startup Parameters] thread_num={THREAD_NUM}")
    print(
        f"[Startup Parameters] effective_worker_processes="
        f"{THREAD_NUM if PARALLE_OR_NOT else 1}"
    )
    print(
        f"[Startup Parameters] progress_update_seconds="
        f"{PROGRESS_UPDATE_SECONDS}"
    )
    for name, path in configured_paths.items():
        print(f"[Startup Parameters] {name}_path={_resolve_path(path)}")
    print(
        f"[Startup Parameters] results_path="
        f"{SEARCH_RESULTS_PATH.resolve()}"
    )
    print("[Startup Parameters] ----------------------------------------", flush=True)

    hypergraph_path = _require_nonempty_file(
        runtime_config.hypergraph_path, "hypergraph file",
    )
    vertex_attributes_path = _require_nonempty_file(
        runtime_config.vertex_attributes_path, "vertex attribute file",
    )
    hyperedge_attributes_path = _require_nonempty_file(
        runtime_config.hyperedge_attributes_path, "hyperedge attribute file",
    )
    adjacent_path = _require_nonempty_file(
        runtime_config.adjacent_path, "hyperedge adjacency file",
    )
    trussness_path = _require_nonempty_file(
        runtime_config.trussness_path, "hyperedge trussness file",
    )
    support_path = _require_nonempty_file(
        runtime_config.support_path, "hyperedge support file",
    )
    support_info_path = _require_nonempty_file(
        runtime_config.support_info_path, "support deletion information file",
    )
    complex_path = _require_nonempty_file(
        runtime_config.complex_path, "complex triangle information file",
    )
    index_path = _require_nonempty_file(
        runtime_config.multilayer_index_path, "multilayer DEG index",
    )
    seeds_path = _require_nonempty_file(
        runtime_config.multilayer_seeds_path, "multilayer DEG entry points",
    )

    static_load_start = time.perf_counter()
    (
        hyperedge_to_vertices,
        vertex_to_hyperedges,
        vertex_features,
        hyperedge_features,
        vertex_combined_features,
    ) = _load_hypergraph_and_features_cached(
        str(hypergraph_path),
        str(vertex_attributes_path),
        str(hyperedge_attributes_path),
    )
    hyperedge_to_hyperedges = _read_adjacency_cached(str(adjacent_path))
    hyperedge_trussness = _read_support_cached(str(trussness_path))
    origin_hyperedge_support = _read_support_cached(str(support_path))
    support_delete_num = _read_adjacency_cached(str(support_info_path))
    complex_triangle_num = _read_adjacency_cached(str(complex_path))
    metadata, graph, indexed_vertex_trussness = (
        _read_multilayer_index_cached(str(index_path))
    )

    hyperedge_count = len(hyperedge_to_vertices)
    if len(hyperedge_to_hyperedges) != hyperedge_count:
        raise ValueError(
            "Adjacent.txt row count does not match the hyperedge count: "
            f"{len(hyperedge_to_hyperedges)} vs {hyperedge_count}"
        )
    if len(hyperedge_trussness) != hyperedge_count:
        raise ValueError(
            "Dense_Trussness.txt row count does not match the hyperedge count: "
            f"{len(hyperedge_trussness)} vs {hyperedge_count}"
        )
    if len(origin_hyperedge_support) != hyperedge_count:
        raise ValueError(
            "Dense_Support.txt row count does not match the hyperedge count: "
            f"{len(origin_hyperedge_support)} vs {hyperedge_count}"
        )
    if len(support_delete_num) != hyperedge_count:
        raise ValueError(
            "Dense_SupportInfo.txt row count does not match the hyperedge "
            f"count: {len(support_delete_num)} vs {hyperedge_count}"
        )
    if len(complex_triangle_num) != hyperedge_count:
        raise ValueError(
            "Complex.txt row count does not match the hyperedge count: "
            f"{len(complex_triangle_num)} vs {hyperedge_count}"
        )
    _validate_adjacency_cached(str(adjacent_path), hyperedge_count)

    vertex_count = len(vertex_to_hyperedges)
    if len(graph) != vertex_count:
        raise ValueError(
            "Multilayer DEG vertex count does not match the hypergraph: "
            f"{len(graph)} vs {vertex_count}"
        )

    vertex_max_trussness = list(
        _vertex_max_trussness_cached(
            str(hypergraph_path),
            str(vertex_attributes_path),
            str(hyperedge_attributes_path),
            str(trussness_path),
        )
    )
    if indexed_vertex_trussness != vertex_max_trussness:
        mismatch = next(
            vertex
            for vertex, (indexed, current) in enumerate(
                zip(indexed_vertex_trussness, vertex_max_trussness)
            )
            if indexed != current
        )
        raise ValueError(
            "The multilayer index and Dense_Trussness.txt disagree at vertex "
            f"{mismatch}: index={indexed_vertex_trussness[mismatch]}, "
            f"current={vertex_max_trussness[mismatch]}"
        )

    actual_feature_dimensions = list(
        _feature_dimensions_cached(
            str(hypergraph_path),
            str(vertex_attributes_path),
            str(hyperedge_attributes_path),
        )
    )
    if metadata["feature_dimensions"] != actual_feature_dimensions:
        raise ValueError(
            "The multilayer index was built with different feature dimensions: "
            f"index={metadata['feature_dimensions']}, "
            f"current={actual_feature_dimensions}"
        )

    maximum_layer = metadata["maximum_layer"]
    maximum_k = max(hyperedge_trussness, default=0)
    query_selection_start = time.perf_counter()
    if query_vertex_override is not None and k_value_override is not None:
        if (
            isinstance(query_vertex_override, bool)
            or not isinstance(query_vertex_override, int)
            or not 0 <= query_vertex_override < vertex_count
        ):
            raise ValueError(
                f"query vertex must be an integer in [0, {vertex_count - 1}]"
            )
        if (
            isinstance(k_value_override, bool)
            or not isinstance(k_value_override, int)
            or k_value_override < 0
        ):
            raise ValueError("k must be a non-negative integer")
        query_vertex_id = query_vertex_override
        k_value = k_value_override
        print(
            f"[Query Parameters] mode=interactive, k={k_value}, "
            f"query_vertex={query_vertex_id}"
        )
    elif USE_MANUAL_K_AND_QUERY:
        if (
            isinstance(MANUAL_K_VALUE, bool)
            or not isinstance(MANUAL_K_VALUE, int)
            or MANUAL_K_VALUE < 0
        ):
            raise ValueError("MANUAL_K_VALUE must be a non-negative integer")
        if (
            isinstance(MANUAL_QUERY_VERTEX_ID, bool)
            or not isinstance(MANUAL_QUERY_VERTEX_ID, int)
            or not 0 <= MANUAL_QUERY_VERTEX_ID < vertex_count
        ):
            raise ValueError(
                "MANUAL_QUERY_VERTEX_ID must be an integer in "
                f"[0, {vertex_count - 1}]"
            )
        k_value = MANUAL_K_VALUE
        query_vertex_id = MANUAL_QUERY_VERTEX_ID
        print(
            f"[Query Parameters] mode=manual, k={k_value}, "
            f"query_vertex={query_vertex_id}"
        )
    else:
        if (
            not math.isfinite(K_MAX_PERCENTAGE)
            or not 0.0 <= K_MAX_PERCENTAGE <= 100.0
        ):
            raise ValueError(
                "K_MAX_PERCENTAGE must be a number from 0 to 100"
            )

        k_value = math.ceil(maximum_k * K_MAX_PERCENTAGE / 100.0)
        eligible_query_vertices = [
            vertex
            for vertex, trussness in enumerate(vertex_max_trussness)
            if trussness >= k_value
        ]
        if not eligible_query_vertices:
            raise ValueError(
                f"No vertex has trussness greater than or equal to k={k_value} "
                f"({K_MAX_PERCENTAGE:g}% of maximum k={maximum_k})"
            )
        query_vertex_id, selection_info = _select_fast_query_vertex(
            k_value,
            hyperedge_trussness,
            vertex_max_trussness,
            eligible_query_vertices,
            hyperedge_to_vertices,
            vertex_to_hyperedges,
            hyperedge_to_hyperedges,
        )
        print(
            f"[Query Parameters] mode=maximum_k_percentage, "
            f"maximum_k={maximum_k}, "
            f"k_percentage={K_MAX_PERCENTAGE:g}%, k={k_value}, "
            f"eligible_vertices={len(eligible_query_vertices)}, "
            f"query_vertex={query_vertex_id}, "
            f"query_vertex_trussness="
            f"{vertex_max_trussness[query_vertex_id]}, "
            f"component_vertices={selection_info['component_vertices']}, "
            f"component_hyperedges={selection_info['component_hyperedges']}, "
            f"active_incident_hyperedges="
            f"{selection_info['active_incident_hyperedges']}, "
            f"eligible_components={selection_info['eligible_components']}"
        )
    print(
        "[Query Parameters] selection elapsed="
        f"{_format_duration(time.perf_counter() - query_selection_start)}"
    )

    layer_entry_points = _read_multilayer_seeds_cached(
        str(seeds_path),
        tuple(vertex_max_trussness),
        maximum_layer,
    )
    edge_record_count = _edge_record_count_cached(str(index_path))
    print(
        "[Data Cache] Static data ready: "
        f"elapsed={_format_duration(time.perf_counter() - static_load_start)}. "
        "Subsequent queries in this process reuse the cached objects."
    )

    # Time all query-dependent work after the static dataset/index files have
    # been loaded: layer extraction, distance calculation, retrieval, and the
    # final community search are all included.
    search_start = time.perf_counter()

    # Extract the exact graph used by the later query search. Vertex IDs remain
    # unchanged, so vertices outside layer k have an empty adjacency list.
    selected_deg_index, selected_vertices = ExtractDEGIndex(
        graph,
        vertex_max_trussness,
        k_value,
        real_alpha,
    )
    if k_value > maximum_layer:
        raise ValueError(
            f"k_value={k_value} exceeds the maximum index layer "
            f"{maximum_layer}"
        )
    selected_entry_points = list(layer_entry_points[k_value])
    selected_edge_count = sum(
        len(neighbors) for neighbors in selected_deg_index
    )

    if (
        isinstance(query_vertex_id, bool)
        or not isinstance(query_vertex_id, int)
        or not 0 <= query_vertex_id < vertex_count
    ):
        raise IndexError(
            f"query_vertex_id={query_vertex_id} is outside [0, {vertex_count})"
        )
    if vertex_max_trussness[query_vertex_id] < k_value:
        raise ValueError(
            f"Query vertex {query_vertex_id} has max trussness "
            f"{vertex_max_trussness[query_vertex_id]} < k_value={k_value}"
        )
    normalizers = (
        float(metadata["e_max"]),
        float(metadata["s_max"]),
    )
    distance_list = CalculateQueryDistanceList(
        vertex_combined_features,
        query_vertex_id,
        real_alpha,
        normalizers,
    )

    data: dict[str, Any] = {
        "hyperedge_to_vertices": hyperedge_to_vertices,
        "vertex_to_hyperedges": vertex_to_hyperedges,
        "vertex_features": vertex_features,
        "hyperedge_features": hyperedge_features,
        "vertex_combined_features": vertex_combined_features,
        "hyperedge_to_hyperedges": hyperedge_to_hyperedges,
        "hyperedge_trussness": hyperedge_trussness,
        "vertex_trussness": vertex_max_trussness,
        "selected_k_value": k_value,
        "selected_alpha": float(real_alpha),
        "selected_vertices": selected_vertices,
        "selected_deg_index": selected_deg_index,
        "selected_entry_points": selected_entry_points,
        "query_vertex_id": query_vertex_id,
        "distance_list": distance_list,
        "deg_normalizers": {
            "e_max": normalizers[0],
            "s_max": normalizers[1],
        },
        "complex_triangle_num": complex_triangle_num,
    }
    V=len(vertex_to_hyperedges)
    sorted_vertex_ids = sorted(range(V), key=lambda i: (distance_list[i], i), reverse=True)
    # 生成顶点id到其在排序列表中索引的映射（index = vertex id -> rank）
    vertex_rank = [0] * V
    for rank, vid in enumerate(sorted_vertex_ids):
        vertex_rank[vid] = rank

    data["sorted_vertex_ids"] = sorted_vertex_ids
    data["vertex_rank"] = vertex_rank
    
    # Generate list where each index is a hyperedge and value is the vertex_id with minimum vertex_rank in that hyperedge
    min_rank_vertex_per_hyperedge = []
    for hyperedge_id, vertices in enumerate(hyperedge_to_vertices):
        min_vertex_id = min(vertices, key=lambda v: vertex_rank[v])
        min_rank_vertex_per_hyperedge.append(min_vertex_id)
    
    data["min_rank_vertex_per_hyperedge"] = min_rank_vertex_per_hyperedge
    '''
    query_related_vertices = SearchRelatedVertices(
        selected_vertices=data["selected_vertices"],
        selected_deg_index=data["selected_deg_index"],
        selected_entry_points=data["selected_entry_points"],
        distance_list=data["distance_list"],
        query_vertex=data["query_vertex_id"],
        ratio=ratio,
    )
    '''
    
    
    print(
        f"[CHC-Search] Recovering the maximal {k_value}-truss from "
        "precomputed support data...",
        flush=True,
    )
    maximal_truss_start = time.perf_counter()
    prepared_maximal_k_truss = candidate_truss_hf.prepare_maximal_k_truss(
        k_value,
        data["query_vertex_id"],
        data,
        hyperedge_to_hyperedges,
        origin_support=origin_hyperedge_support,
        trussness=hyperedge_trussness,
        support_delete_num=support_delete_num,
    )
    maximal_truss_elapsed = time.perf_counter() - maximal_truss_start
    if prepared_maximal_k_truss is None:
        print(
            f"[CHC-Search] No maximal {k_value}-truss component contains "
            f"query vertex {data['query_vertex_id']} "
            f"(elapsed={_format_duration(maximal_truss_elapsed)})."
        )
    else:
        maximal_edge_count = sum(prepared_maximal_k_truss[0])
        print(
            f"[CHC-Search] Maximal {k_value}-truss query component ready: "
            f"edges={maximal_edge_count}, "
            f"elapsed={_format_duration(maximal_truss_elapsed)}"
        )

    retrieval_ratio = ratio
    while True:
        layer = k_value
        if retrieval_ratio >= 1.0:
            if prepared_maximal_k_truss is None:
                selected_hyperedge = [0] * len(hyperedge_to_vertices)
            else:
                selected_hyperedge = list(prepared_maximal_k_truss[0])

            selected_vertex = [0] * len(vertex_to_hyperedges)
            for hyperedge, is_selected in enumerate(selected_hyperedge):
                if is_selected == 0:
                    continue
                for vertex in hyperedge_to_vertices[hyperedge]:
                    selected_vertex[vertex] = 1
            candidate_vertices = [
                vertex_id
                for vertex_id, is_selected in enumerate(selected_vertex)
                if is_selected == 1
            ]
            print(
                "[CHC-Search] retrieval_ratio=1.0; bypassing candidate "
                f"hyperedge filtering and using the complete maximal "
                f"{k_value}-truss query component directly: "
                f"vertices={len(candidate_vertices)}, "
                f"hyperedges={sum(selected_hyperedge)}"
            )
        else:
            query_related_vertices = SearchRelatedVertices(
                selected_vertices=data["selected_vertices"],
                selected_deg_index=data["selected_deg_index"],
                selected_entry_points=data["selected_entry_points"],
                distance_list=data["distance_list"],
                query_vertex=data["query_vertex_id"],
                ratio=retrieval_ratio,
            )
            candidate_vertices = [
                vertex_id
                for vertex_id, is_related in enumerate(query_related_vertices)
                if is_related == 1
            ]

            candidate_converter = (
                hf.VertexList_to_HyperedgeList_AnyVertex
                if USE_ANY_VERTEX_HYPEREDGE_EXPANSION
                else hf.VertexList_to_HyperedgeList
            )
            selected_hyperedge, selected_vertex = candidate_converter(
                k_value,
                data,
                candidate_vertices,
            )

        candidate_hyperedge_mode = (
            "complete_maximal_k_truss"
            if retrieval_ratio >= 1.0
            else (
                "contains_at_least_one_candidate_vertex"
                if USE_ANY_VERTEX_HYPEREDGE_EXPANSION
                else "all_vertices_are_candidate_vertices"
            )
        )
        
        Community_info = {
            "selected_hyperedge": selected_hyperedge,
            "selected_vertex": selected_vertex,
            "hyperedge_adj": hyperedge_to_hyperedges,
            "vertex_removal": [
                0 for _ in range(len(vertex_to_hyperedges))
            ],
        }
        candidate_start = time.perf_counter()
        print(
            f"[CHC-Search] Validating index candidate: "
            f"retrieval_ratio={retrieval_ratio}, "
            f"mode={candidate_hyperedge_mode}, "
            f"vertices={len(candidate_vertices)}, "
            f"hyperedges={sum(selected_hyperedge)}...",
            flush=True,
        )
        if prepared_maximal_k_truss is None:
            hyperedge_sup = None
        else:
            hyperedge_sup = (
                candidate_truss_hf.initialize_index_candidate_truss_adv3(
                    k_value,
                    data["query_vertex_id"],
                    data,
                    Community_info,
                    origin_support=origin_hyperedge_support,
                    trussness=hyperedge_trussness,
                    support_delete_num=support_delete_num,
                    prepared_maximal_k_truss=prepared_maximal_k_truss,
                )
            )
        candidate_elapsed = time.perf_counter() - candidate_start

        if hyperedge_sup is not None:
            Community_info["hyperedge_sup"] = hyperedge_sup
            candidate_stats = Community_info["index_candidate_stats"]
            retrieved_vertex_average_distance = _average_vertex_distance(
                candidate_vertices,
                distance_list,
                data["query_vertex_id"],
            )
            recovered_truss_vertices = [
                vertex_id
                for vertex_id, is_selected in enumerate(
                    Community_info["selected_vertex"]
                )
                if is_selected == 1
            ]
            recovered_truss_average_distance = _average_vertex_distance(
                recovered_truss_vertices,
                distance_list,
                data["query_vertex_id"],
            )
            print(
                f"[CHC-Search] A valid {k_value}-truss candidate "
                f"was found with retrieval_ratio={retrieval_ratio}: "
                f"edges={candidate_stats['result_edges']}, "
                f"removed={candidate_stats['removed_edges']}, "
                f"exact_support_recomputations="
                f"{candidate_stats['exact_support_recomputations']}, "
                f"elapsed={_format_duration(candidate_elapsed)}"
            )
            summary_border = "=" * 88
            print("\n" + summary_border)
            print("*** DISTANCE RESULT: INDEX-RETRIEVED VERTICES ***")
            print(
                f"query_vertex={data['query_vertex_id']} | "
                f"k={k_value} | alpha={float(real_alpha)} | "
                f"retrieval_ratio={float(retrieval_ratio)}"
            )
            print(
                f"retrieved_vertices={len(candidate_vertices)} | "
                "AVERAGE_DISTANCE="
                f"{_format_average_distance(retrieved_vertex_average_distance)}"
            )
            print("-" * 88)
            print("*** DISTANCE RESULT: RECOVERED LEGAL K-TRUSS ***")
            print(
                f"truss_vertices={len(recovered_truss_vertices)} | "
                f"truss_hyperedges={sum(Community_info['selected_hyperedge'])} | "
                "AVERAGE_DISTANCE="
                f"{_format_average_distance(recovered_truss_average_distance)}"
            )
            print("(Both averages exclude the query vertex itself.)")
            print(summary_border + "\n", flush=True)
            break

        if retrieval_ratio >= 1.0:
            print(
                f"[CHC-Search] No {k_value}-truss containing query "
                f"vertex {data['query_vertex_id']} was found even with "
                f"retrieval_ratio=1.0"
            )
            _append_search_result(
                search_start, None, None, "no_valid_initial_truss"
            )
            return None

        next_retrieval_ratio = min(1.0, retrieval_ratio * 2.0)
        print(
            f"[CHC-Search] No valid {k_value}-truss at "
            f"retrieval_ratio={retrieval_ratio} "
            f"(elapsed={_format_duration(candidate_elapsed)}); retrying with "
            f"retrieval_ratio={next_retrieval_ratio}"
        )
        retrieval_ratio = next_retrieval_ratio
        
    
    data["selected_vertices"] = []
    
    

    print(
        "[SearchWithIndex] Initialization complete: "
        f"vertices={vertex_count}, hyperedges={hyperedge_count}, "
        f"layers=0..{maximum_layer}, edge_records={edge_record_count}"
    )
    print(f"[SearchWithIndex] Index: {index_path}")
    print(f"[SearchWithIndex] Entry points: {seeds_path}")
    print(
        "[SearchWithIndex] Selected index: "
        f"k={k_value}, alpha={float(real_alpha)}, "
        f"vertices={sum(selected_vertices)}, edges={selected_edge_count}, "
        f"entry_points={selected_entry_points}"
    )
    print(
        "[SearchWithIndex] Query distances: "
        f"query={query_vertex_id}, count={len(distance_list)}, "
        f"min={min(distance_list)}, max={max(distance_list)}"
    )
    print(
        "[SearchWithIndex] Related vertices: "
        f"ratio={float(retrieval_ratio)}, selected={len(candidate_vertices)}/"
        f"{sum(selected_vertices)}, average_distance="
        f"{_format_average_distance(retrieved_vertex_average_distance)}"
    )
    
    
    
    
    query_info={
        "query_vertex": query_vertex_id,
        "query_hyperedges_set": set(),
    }
    
    print(
        "[SearchWithIndex] Search engine: Advanced_3 "
        "(lazy bitmap + rollback DFS)"
    )
    initial_truss_vertex_count = sum(Community_info["selected_vertex"])
    initial_truss_hyperedge_count = sum(Community_info["selected_hyperedge"])
    print(
        f"[SearchWithIndex] Initial valid {k_value}-truss search scope: "
        f"vertices={initial_truss_vertex_count}, "
        f"hyperedges={initial_truss_hyperedge_count}, average_distance="
        f"{_format_average_distance(recovered_truss_average_distance)}",
        flush=True,
    )
    
    
    # The candidate initializer already restricted the result to the query
    # component and produced the complete reusable Advanced-3 root state.
    
    
    ##############################################  counting code start here  ##########################################
    if PARALLE_OR_NOT:
        import concurrent.futures

        current_distance=hf.ComputeGraphDistance(data, query_info, Community_info) 
            
        print ("initial hyper k-truss distance is: ", current_distance)
        
        if(current_distance is None or Community_info["selected_vertex"][query_vertex_id] != 1):
            Result_community={
                "distance": None,
                "subgraph": [],
            }
            print ("the graph distance is: ", Result_community["distance"])
            _append_search_result(
                search_start,
                current_distance,
                Result_community["distance"],
                "early_exit",
            )
            return Result_community
        
        
        selected_hyperedge = Community_info["selected_hyperedge"]
        selected_vertex = Community_info["selected_vertex"]
        current_community={
            "distance": current_distance,
            "subgraph": selected_hyperedge,
        }
        
        enumerate_vertex=[]
        for selected_vertex_id, is_selected in enumerate(selected_vertex):
            if is_selected == 1 and query_vertex_id!=selected_vertex_id:
                enumerate_vertex.append(selected_vertex_id)
        print(
            f"[Search Setup] Collected {len(enumerate_vertex)} first-level "
            "vertex-removal branches; sorting them by vertex rank...",
            flush=True,
        )
        enumerate_vertex.sort(key=lambda vertex_id: data["vertex_rank"][vertex_id],reverse=True)
        total_tasks = len(enumerate_vertex)
        completed_tasks = 0
        progress_start = time.perf_counter()
        last_report = progress_start
        report_interval = max(1, math.ceil(total_tasks / 100))
        next_report = report_interval
        print(
            f"[Search Setup] Branch order ready: total={total_tasks}, "
            f"workers={THREAD_NUM}",
            flush=True,
        )
        _print_search_progress(
            0,
            total_tasks,
            progress_start,
            search_start,
            final=total_tasks == 0,
        )

        # Only this first level is parallel. Tree_Building_Dense_Model_Adv_3
        # receives a concrete vertex in each worker and recurses sequentially,
        # so no nested process pools are created.
        if THREAD_NUM <= 1:
            print(
                "[Search Setup] THREAD_NUM=1; running branches in the main "
                "process to avoid Windows worker startup and full-state "
                "serialization.",
                flush=True,
            )
            for branch_number, vid in enumerate(enumerate_vertex, start=1):
                if branch_number == 1:
                    print(
                        f"[Search Branch] Starting branch 1/{total_tasks}: "
                        f"remove_vertex={vid}",
                        flush=True,
                    )
                new_community = advanced_hf.Tree_Building_Dense_Model_Adv_3(
                    data,
                    k_value,
                    vid,
                    query_info,
                    Community_info,
                )
                completed_tasks += 1
                if new_community["distance"] < current_community["distance"]:
                    current_community = new_community
                now = time.perf_counter()
                should_report = (
                    completed_tasks >= next_report
                    or now - last_report >= PROGRESS_UPDATE_SECONDS
                    or completed_tasks == total_tasks
                )
                if should_report:
                    _print_search_progress(
                        completed_tasks,
                        total_tasks,
                        progress_start,
                        search_start,
                        final=completed_tasks == total_tasks,
                    )
                    last_report = now
                    next_report = (
                        completed_tasks // report_interval + 1
                    ) * report_interval
        else:
            print(
                "[Search Setup] Starting worker processes and submitting "
                f"{total_tasks} first-level branches...",
                flush=True,
            )
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=THREAD_NUM,
                initializer=_init_tree_worker,
                initargs=(data, k_value, query_info, Community_info),
            ) as exe:
                futures = {
                    exe.submit(_build_process, vid): vid
                    for vid in enumerate_vertex
                }
                print(
                    f"[Search Setup] Submitted all {len(futures)} branches; "
                    "waiting for results...",
                    flush=True,
                )
                pending = set(futures)
                while pending:
                    done, pending = concurrent.futures.wait(
                        pending,
                        timeout=PROGRESS_UPDATE_SECONDS,
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )
                    for fut in done:
                        new_community = fut.result()
                        completed_tasks += 1
                        if (
                            new_community["distance"]
                            < current_community["distance"]
                        ):
                            current_community = new_community
                    now = time.perf_counter()
                    should_report = (
                        completed_tasks >= next_report
                        or now - last_report >= PROGRESS_UPDATE_SECONDS
                        or not pending
                    )
                    if should_report:
                        _print_search_progress(
                            completed_tasks,
                            total_tasks,
                            progress_start,
                            search_start,
                            final=not pending,
                        )
                        last_report = now
                        next_report = (
                            completed_tasks // report_interval + 1
                        ) * report_interval
        if current_community["distance"] == float('inf'):
            current_community["distance"] = None
    else:
        current_distance = hf.ComputeGraphDistance(
            data, query_info, Community_info
        )
        print("initial hyper k-truss distance is: ", current_distance)
        progress_start = time.perf_counter()
        _print_search_progress(
            0, 1, progress_start, search_start
        )

        current_community = advanced_hf.Tree_Building_Dense_Model_Adv_3(
            data, k_value, None, query_info, Community_info
        )

        _print_search_progress(
            1, 1, progress_start, search_start, final=True
        )
        
        
    Result_community=current_community
    
    print ("the graph distance is: ", Result_community["distance"])
    _append_search_result(
        search_start,
        current_distance,
        Result_community["distance"],
        "completed",
    )

    return Result_community


def run_interactive(config: SearchConfig | None = None) -> None:
    """Run multiple query/k searches while retaining all static data in RAM."""

    print(
        "[Interactive Search] Static data will be loaded for the first query "
        "and reused for every later query."
    )
    print(
        "[Interactive Search] Enter: query_vertex k  |  auto  |  q"
    )
    while True:
        try:
            command = input("[Interactive Search] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[Interactive Search] Exiting.")
            return

        if not command:
            continue
        if command.casefold() in {"q", "quit", "exit"}:
            print("[Interactive Search] Exiting.")
            return

        try:
            if command.casefold() == "auto":
                main(config)
                continue

            fields = command.replace(",", " ").split()
            if len(fields) != 2:
                raise ValueError(
                    "Enter exactly two integers: query_vertex k"
                )
            query = int(fields[0])
            selected_k = int(fields[1])
            print(
                "[Interactive Search] Confirm parameters: "
                f"query_vertex={query}, k={selected_k}",
                flush=True,
            )
            main(
                config,
                query_vertex_override=query,
                k_value_override=selected_k,
            )
        except (ValueError, IndexError) as error:
            print(f"[Interactive Search] Invalid query: {error}")


if __name__ == "__main__":
    if INTERACTIVE_QUERY_MODE:
        run_interactive()
    else:
        main()
