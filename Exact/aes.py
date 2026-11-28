from __future__ import annotations

from array import array
from bisect import bisect_left
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import math
from typing import Any

import numpy as np


STAT_KEYS = (
    "maintenance_calls",
    "support_maintenance_events",
    "exact_support_calculations",
    "exact_support_avoided",
    "avoided_by_upper_bound",
    "avoided_by_lower_bound",
    "candidate_communities",
    "bound_pruned_branches",
)


def new_stats() -> dict[str, int]:
    return {key: 0 for key in STAT_KEYS}


def merge_stats(target: dict[str, int], source: dict[str, int]) -> None:
    for key in STAT_KEYS:
        target[key] += int(source.get(key, 0))


@dataclass(slots=True)
class Problem:
    edge_to_vertices: list[list[int]]
    vertex_to_edges: list[list[int]]
    adjacency: list[list[int]]
    overcount: list[list[int]]
    distances: list[float]
    vertices_by_priority: list[int]
    vertex_rank: list[int]
    min_rank_vertex_per_edge: list[int]


@dataclass(slots=True)
class SearchResult:
    distance: float
    selected_edges: bytes
    stats: dict[str, int]


class UndoLog:
    """Record branch-local mutations and restore them after DFS recursion."""

    def __init__(self) -> None:
        self._changes: list[tuple[int, Any, Any, Any]] = []

    def checkpoint(self) -> int:
        return len(self._changes)

    def set_item(self, container: Any, index: Any, value: Any) -> None:
        old_value = container[index]
        if old_value != value:
            self._changes.append((0, container, index, old_value))
            container[index] = value

    def append(self, values: list[int], value: int) -> None:
        self._changes.append((1, values, None, None))
        values.append(value)

    def clear(self, values: list[int]) -> None:
        if values:
            self._changes.append((2, values, None, values.copy()))
            values.clear()

    def rollback(self, checkpoint: int) -> None:
        while len(self._changes) > checkpoint:
            operation, container, index, old_value = self._changes.pop()
            if operation == 0:
                container[index] = old_value
            elif operation == 1:
                container.pop()
            else:
                container.extend(old_value)


class SearchRuntime:
    def __init__(self, edge_count: int) -> None:
        self.seen_stamp = array("I", [0]) * edge_count
        self.stamp = 0

    def next_stamp(self) -> int:
        self.stamp += 1
        if self.stamp >= 4_000_000_000:
            self.seen_stamp = array("I", [0]) * len(self.seen_stamp)
            self.stamp = 1
        return self.stamp


def build_vertex_hyperedge_features(
    vertex_features: np.ndarray,
    edge_features: np.ndarray,
    vertex_to_edges: list[list[int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return intrinsic vertex features and mean incident-edge features."""
    if vertex_features.ndim != 2 or edge_features.ndim != 2:
        raise ValueError("Feature matrices must be two-dimensional")
    if vertex_features.shape[0] != len(vertex_to_edges):
        raise ValueError("Vertex feature count does not match the incidence lists")

    averaged = np.zeros(
        (len(vertex_to_edges), edge_features.shape[1]), dtype=np.float64
    )
    for vertex, incident_edges in enumerate(vertex_to_edges):
        if incident_edges:
            averaged[vertex] = edge_features[incident_edges].mean(axis=0)
    return np.asarray(vertex_features, dtype=np.float64), averaged


def _maximum_pairwise_distance(matrix: np.ndarray, block_size: int) -> float:
    item_count = matrix.shape[0]
    if item_count < 2 or matrix.shape[1] == 0:
        return 0.0

    maximum_squared = 0.0
    for row_start in range(0, item_count, block_size):
        row_block = matrix[row_start : row_start + block_size]
        row_norms = np.einsum("ij,ij->i", row_block, row_block)
        for column_start in range(row_start, item_count, block_size):
            column_block = matrix[column_start : column_start + block_size]
            column_norms = np.einsum("ij,ij->i", column_block, column_block)
            squared = (
                row_norms[:, None]
                + column_norms[None, :]
                - 2.0 * row_block @ column_block.T
            )
            np.maximum(squared, 0.0, out=squared)
            maximum_squared = max(maximum_squared, float(np.max(squared)))
    return math.sqrt(maximum_squared)


def compute_normalized_query_distances(
    vertex_features: np.ndarray,
    averaged_edge_features: np.ndarray,
    query_vertex: int,
    alpha: float,
    block_size: int = 1024,
) -> list[float]:
    """Compute the paper's normalized weighted Euclidean distance."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if not 0 <= query_vertex < vertex_features.shape[0]:
        raise IndexError("query vertex is out of range")
    if vertex_features.shape[0] != averaged_edge_features.shape[0]:
        raise ValueError("The two feature spaces have different vertex counts")

    vertex_diameter = _maximum_pairwise_distance(vertex_features, block_size)
    edge_diameter = _maximum_pairwise_distance(averaged_edge_features, block_size)
    vertex_distances = np.linalg.norm(
        vertex_features - vertex_features[query_vertex], axis=1
    )
    edge_distances = np.linalg.norm(
        averaged_edge_features - averaged_edge_features[query_vertex], axis=1
    )

    if vertex_diameter > 0.0:
        vertex_distances /= vertex_diameter
    else:
        vertex_distances.fill(0.0)
    if edge_diameter > 0.0:
        edge_distances /= edge_diameter
    else:
        edge_distances.fill(0.0)

    return (
        alpha * vertex_distances + (1.0 - alpha) * edge_distances
    ).tolist()


def create_problem(
    edge_to_vertices: list[list[int]],
    vertex_to_edges: list[list[int]],
    adjacency: list[list[int]],
    overcount: list[list[int]],
    distances: list[float],
) -> Problem:
    edge_count = len(edge_to_vertices)
    if len(adjacency) != edge_count or len(overcount) != edge_count:
        raise ValueError("Preprocessing edge count does not match the hypergraph")
    if len(distances) != len(vertex_to_edges):
        raise ValueError("Distance count does not match the vertex count")

    vertices_by_priority = sorted(
        range(len(vertex_to_edges)),
        key=lambda vertex: (distances[vertex], vertex),
        reverse=True,
    )
    vertex_rank = [0] * len(vertex_to_edges)
    for rank, vertex in enumerate(vertices_by_priority):
        vertex_rank[vertex] = rank

    min_rank_vertex_per_edge = [
        min(vertices, key=lambda vertex: vertex_rank[vertex])
        for vertices in edge_to_vertices
    ]
    return Problem(
        edge_to_vertices=edge_to_vertices,
        vertex_to_edges=vertex_to_edges,
        adjacency=adjacency,
        overcount=overcount,
        distances=distances,
        vertices_by_priority=vertices_by_priority,
        vertex_rank=vertex_rank,
        min_rank_vertex_per_edge=min_rank_vertex_per_edge,
    )


def _query_component_edges(
    problem: Problem, selected_edges: bytearray, query_vertex: int
) -> bytearray:
    connected = bytearray(len(selected_edges))
    queue: deque[int] = deque()
    for edge in problem.vertex_to_edges[query_vertex]:
        if selected_edges[edge] and not connected[edge]:
            connected[edge] = 1
            queue.append(edge)
    while queue:
        edge = queue.popleft()
        for neighbor in problem.adjacency[edge]:
            if selected_edges[neighbor] and not connected[neighbor]:
                connected[neighbor] = 1
                queue.append(neighbor)
    return connected


def initialize_state(
    problem: Problem,
    trussness: list[int],
    global_support: list[int],
    support_delete: list[list[int]],
    k_value: int,
    query_vertex: int,
) -> dict[str, Any]:
    """Build the maximal connected hyper-k-truss containing the query."""
    if k_value < 2:
        raise ValueError("k must be at least 2")
    if not 0 <= query_vertex < len(problem.vertex_to_edges):
        raise IndexError("query vertex is out of range")
    edge_count = len(problem.edge_to_vertices)
    if len(trussness) != edge_count or len(global_support) != edge_count:
        raise ValueError("Trussness/support count does not match the hypergraph")

    selected = bytearray(
        1 if trussness[edge] >= k_value else 0 for edge in range(edge_count)
    )
    support = list(global_support)
    for edge in range(edge_count):
        if not selected[edge]:
            support[edge] = -1
            continue
        for position, neighbor in enumerate(problem.adjacency[edge]):
            if trussness[neighbor] < k_value:
                support[edge] -= support_delete[edge][position]

    connected = _query_component_edges(problem, selected, query_vertex)
    if not any(connected[edge] for edge in problem.vertex_to_edges[query_vertex]):
        raise ValueError(
            f"Query vertex {query_vertex} is not contained in a hyper-{k_value}-truss"
        )
    for edge in range(edge_count):
        if not connected[edge]:
            selected[edge] = 0
            support[edge] = -1

    vertex_degree = [0] * len(problem.vertex_to_edges)
    for edge, is_selected in enumerate(selected):
        if is_selected:
            for vertex in problem.edge_to_vertices[edge]:
                vertex_degree[vertex] += 1

    return {
        "selected_edges": selected,
        "upper_support": support.copy(),
        "lower_support": support.copy(),
        "vertex_degree": vertex_degree,
        "initial_selected": bytes(selected),
        "initial_support": tuple(support),
        "exact_loss": [0] * edge_count,
        "removal_order": [-1] * edge_count,
        "next_removal_order": 0,
        "pending": [bytearray() for _ in range(edge_count)],
        "dirty_positions": [None] * edge_count,
    }


def selected_vertices(problem: Problem, selected_edges: bytearray | bytes) -> bytearray:
    vertices = bytearray(len(problem.vertex_to_edges))
    for edge, is_selected in enumerate(selected_edges):
        if is_selected:
            for vertex in problem.edge_to_vertices[edge]:
                vertices[vertex] = 1
    return vertices


def community_distance(
    problem: Problem, query_vertex: int, vertices: bytearray
) -> float | None:
    total = 0.0
    count = 0
    for vertex, is_selected in enumerate(vertices):
        if is_selected and vertex != query_vertex:
            total += problem.distances[vertex]
            count += 1
    return total / count if count else None


def minimum_non_query_vertices(k_value: int) -> int:
    """Return the paper's l_k lower bound on non-query vertices."""
    if k_value < 2:
        raise ValueError("k must be at least 2")
    if k_value == 2:
        return 1
    minimum_edges = math.ceil((3 + math.sqrt(8 * k_value - 15)) / 2)
    return max(1, math.ceil(math.log2(minimum_edges + 1)) - 1)


def attribute_distance_lower_bound(
    problem: Problem,
    query_vertex: int,
    vertices: bytearray,
    minimum_count: int,
) -> float:
    """Average the l_k smallest query distances in the current community."""
    smallest: list[float] = []
    for vertex in reversed(problem.vertices_by_priority):
        if vertex != query_vertex and vertices[vertex]:
            smallest.append(problem.distances[vertex])
            if len(smallest) == minimum_count:
                return sum(smallest) / minimum_count
    return math.inf


def _set_item(undo: UndoLog | None, container: Any, index: Any, value: Any) -> None:
    if undo is None:
        container[index] = value
    else:
        undo.set_item(container, index, value)


def _append(undo: UndoLog | None, values: list[int], value: int) -> None:
    if undo is None:
        values.append(value)
    else:
        undo.append(values, value)


def _clear(undo: UndoLog | None, values: list[int]) -> None:
    if undo is None:
        values.clear()
    else:
        undo.clear(values)


def _count_newly_lost_triangles(
    problem: Problem,
    target_edge: int,
    state: dict[str, Any],
    runtime: SearchRuntime,
    undo: UndoLog | None,
) -> int:
    selected = state["selected_edges"]
    removal_order = state["removal_order"]
    initially_selected = state["initial_selected"]
    pending = state["pending"]
    dirty_rows = state["dirty_positions"]
    bitmap = pending[target_edge]

    if not bitmap:
        bitmap = bytearray(len(problem.adjacency[target_edge]))
        _set_item(undo, pending, target_edge, bitmap)
        dirty_positions: list[int] = []
        _set_item(undo, dirty_rows, target_edge, dirty_positions)
        positions = range(len(problem.adjacency[target_edge]))
    else:
        dirty_positions = dirty_rows[target_edge]
        if dirty_positions is None:
            dirty_positions = []
            _set_item(undo, dirty_rows, target_edge, dirty_positions)
        positions = tuple(dirty_positions)

    loss = 0
    target_vertices = problem.edge_to_vertices[target_edge]
    for pending_index in positions:
        removed_edge = problem.adjacency[target_edge][pending_index]
        if (
            not initially_selected[removed_edge]
            or selected[removed_edge]
            or bitmap[pending_index]
        ):
            continue

        removed_vertices = problem.edge_to_vertices[removed_edge]
        stamp = runtime.next_stamp()
        i = j = 0
        while i < len(target_vertices) and j < len(removed_vertices):
            if target_vertices[i] < removed_vertices[j]:
                i += 1
            elif target_vertices[i] > removed_vertices[j]:
                j += 1
            else:
                common_vertex = target_vertices[i]
                for third_edge in problem.vertex_to_edges[common_vertex]:
                    if (
                        third_edge == target_edge
                        or third_edge == removed_edge
                        or not initially_selected[third_edge]
                        or runtime.seen_stamp[third_edge] == stamp
                    ):
                        continue
                    runtime.seen_stamp[third_edge] = stamp
                    third_order = removal_order[third_edge]
                    if third_order == -1 or third_order > removal_order[removed_edge]:
                        loss += 1
                i += 1
                j += 1
        _set_item(undo, bitmap, pending_index, 1)

    _clear(undo, dirty_positions)
    return loss


def maintain_truss(
    problem: Problem,
    k_value: int,
    removed_vertex: int,
    removed_edges: list[int],
    state: dict[str, Any],
    runtime: SearchRuntime,
    undo: UndoLog | None,
    stats: dict[str, int],
) -> bool:
    """Apply cascading hyperedge deletion using AES support bounds."""
    stats["maintenance_calls"] += 1
    selected = state["selected_edges"]
    upper = state["upper_support"]
    lower = state["lower_support"]
    vertex_degree = state["vertex_degree"]
    removal_order = state["removal_order"]
    exact_loss = state["exact_loss"]
    initial_support = state["initial_support"]
    pending = state["pending"]
    dirty_rows = state["dirty_positions"]
    invalid_threshold = k_value - 3

    if any(not selected[edge] for edge in removed_edges):
        raise ValueError("A requested removed hyperedge is not selected")

    queue: deque[int] = deque(removed_edges)
    queued = set(removed_edges)
    while queue:
        removed_edge = queue.popleft()
        _set_item(undo, selected, removed_edge, 0)
        _set_item(undo, upper, removed_edge, -1)
        _set_item(undo, lower, removed_edge, -1)
        _set_item(
            undo,
            removal_order,
            removed_edge,
            state["next_removal_order"],
        )
        _set_item(
            undo,
            state,
            "next_removal_order",
            state["next_removal_order"] + 1,
        )
        for vertex in problem.edge_to_vertices[removed_edge]:
            _set_item(undo, vertex_degree, vertex, vertex_degree[vertex] - 1)

        for position, neighbor in enumerate(problem.adjacency[removed_edge]):
            if not selected[neighbor] or neighbor in queued:
                continue
            stats["support_maintenance_events"] += 1

            bitmap = pending[neighbor]
            if bitmap:
                neighbor_adjacency = problem.adjacency[neighbor]
                reverse_index = bisect_left(neighbor_adjacency, removed_edge)
                if (
                    reverse_index >= len(neighbor_adjacency)
                    or neighbor_adjacency[reverse_index] != removed_edge
                ):
                    try:
                        reverse_index = neighbor_adjacency.index(removed_edge)
                    except ValueError as error:
                        raise ValueError(
                            f"Asymmetric adjacency: {removed_edge}, {neighbor}"
                        ) from error
                if not bitmap[reverse_index]:
                    dirty_positions = dirty_rows[neighbor]
                    if dirty_positions is None:
                        dirty_positions = []
                        _set_item(undo, dirty_rows, neighbor, dirty_positions)
                    _append(undo, dirty_positions, reverse_index)

            vertices_a = problem.edge_to_vertices[removed_edge]
            vertices_b = problem.edge_to_vertices[neighbor]
            i = j = 0
            possible_loss = 0
            while i < len(vertices_a) and j < len(vertices_b):
                if vertices_a[i] < vertices_b[j]:
                    i += 1
                elif vertices_a[i] > vertices_b[j]:
                    j += 1
                else:
                    possible_loss += vertex_degree[vertices_a[i]] - 1
                    i += 1
                    j += 1

            _set_item(
                undo,
                upper,
                neighbor,
                upper[neighbor] - possible_loss + problem.overcount[removed_edge][position],
            )
            _set_item(undo, lower, neighbor, lower[neighbor] - possible_loss)

            if upper[neighbor] <= invalid_threshold:
                stats["exact_support_avoided"] += 1
                stats["avoided_by_upper_bound"] += 1
                queue.append(neighbor)
                queued.add(neighbor)
                if problem.min_rank_vertex_per_edge[neighbor] != removed_vertex:
                    return False
            elif lower[neighbor] > invalid_threshold:
                stats["exact_support_avoided"] += 1
                stats["avoided_by_lower_bound"] += 1
            else:
                stats["exact_support_calculations"] += 1
                new_loss = _count_newly_lost_triangles(
                    problem, neighbor, state, runtime, undo
                )
                _set_item(
                    undo,
                    exact_loss,
                    neighbor,
                    exact_loss[neighbor] + new_loss,
                )
                exact_support = initial_support[neighbor] - exact_loss[neighbor]
                if not lower[neighbor] <= exact_support <= upper[neighbor]:
                    raise ValueError(
                        f"Exact support {exact_support} for hyperedge {neighbor} "
                        f"is outside [{lower[neighbor]}, {upper[neighbor]}]"
                    )
                _set_item(undo, upper, neighbor, exact_support)
                _set_item(undo, lower, neighbor, exact_support)
                if exact_support <= invalid_threshold:
                    queue.append(neighbor)
                    queued.add(neighbor)
                    if problem.min_rank_vertex_per_edge[neighbor] != removed_vertex:
                        return False
    return True


def _restrict_to_query_component(
    problem: Problem,
    query_vertex: int,
    state: dict[str, Any],
    undo: UndoLog,
) -> bytearray:
    selected = state["selected_edges"]
    connected_edges = bytearray(len(selected))
    connected_vertices = bytearray(len(problem.vertex_to_edges))
    queue: deque[int] = deque()
    for edge in problem.vertex_to_edges[query_vertex]:
        if selected[edge] and not connected_edges[edge]:
            connected_edges[edge] = 1
            queue.append(edge)
    while queue:
        edge = queue.popleft()
        for vertex in problem.edge_to_vertices[edge]:
            connected_vertices[vertex] = 1
        for neighbor in problem.adjacency[edge]:
            if selected[neighbor] and not connected_edges[neighbor]:
                connected_edges[neighbor] = 1
                queue.append(neighbor)
    for edge, is_selected in enumerate(selected):
        if is_selected and not connected_edges[edge]:
            undo.set_item(selected, edge, 0)
    return connected_vertices


def _search_branch(
    problem: Problem,
    k_value: int,
    query_vertex: int,
    removed_vertex: int,
    state: dict[str, Any],
    undo: UndoLog,
    runtime: SearchRuntime,
    best: dict[str, Any],
    stats: dict[str, int],
    minimum_count: int,
    use_bound_pruning: bool,
) -> None:
    checkpoint = undo.checkpoint()
    try:
        removed_edges = [
            edge
            for edge in problem.vertex_to_edges[removed_vertex]
            if state["selected_edges"][edge]
        ]
        if not removed_edges:
            return
        if not maintain_truss(
            problem,
            k_value,
            removed_vertex,
            removed_edges,
            state,
            runtime,
            undo,
            stats,
        ):
            return

        vertices = _restrict_to_query_component(problem, query_vertex, state, undo)
        if not vertices[query_vertex]:
            return
        current_distance = community_distance(problem, query_vertex, vertices)
        if current_distance is None:
            return
        stats["candidate_communities"] += 1

        if current_distance < best["distance"]:
            best["distance"] = current_distance
            best["selected_edges"] = bytes(state["selected_edges"])

        if use_bound_pruning and attribute_distance_lower_bound(
            problem, query_vertex, vertices, minimum_count
        ) >= best["distance"]:
            stats["bound_pruned_branches"] += 1
            return

        removed_rank = problem.vertex_rank[removed_vertex]
        for vertex in problem.vertices_by_priority[removed_rank + 1 :]:
            if (
                vertices[vertex]
                and vertex != query_vertex
                and problem.distances[vertex] > current_distance
            ):
                _search_branch(
                    problem,
                    k_value,
                    query_vertex,
                    vertex,
                    state,
                    undo,
                    runtime,
                    best,
                    stats,
                    minimum_count,
                    use_bound_pruning,
                )
    finally:
        undo.rollback(checkpoint)


def _search_one_root_branch(
    problem: Problem,
    state: dict[str, Any],
    k_value: int,
    query_vertex: int,
    first_vertex: int,
    incumbent_distance: float,
    incumbent_edges: bytes,
    use_bound_pruning: bool,
) -> SearchResult:
    stats = new_stats()
    best: dict[str, Any] = {
        "distance": incumbent_distance,
        "selected_edges": incumbent_edges,
    }
    _search_branch(
        problem,
        k_value,
        query_vertex,
        first_vertex,
        state,
        UndoLog(),
        SearchRuntime(len(problem.edge_to_vertices)),
        best,
        stats,
        minimum_non_query_vertices(k_value),
        use_bound_pruning,
    )
    return SearchResult(best["distance"], best["selected_edges"], stats)


_WORKER_PROBLEM: Problem | None = None
_WORKER_STATE: dict[str, Any] | None = None
_WORKER_K: int | None = None
_WORKER_QUERY: int | None = None
_WORKER_DISTANCE: float | None = None
_WORKER_EDGES: bytes | None = None
_WORKER_USE_BOUND = True


def _initialize_worker(
    problem: Problem,
    state: dict[str, Any],
    k_value: int,
    query_vertex: int,
    incumbent_distance: float,
    incumbent_edges: bytes,
    use_bound_pruning: bool,
) -> None:
    global _WORKER_PROBLEM, _WORKER_STATE, _WORKER_K, _WORKER_QUERY
    global _WORKER_DISTANCE, _WORKER_EDGES, _WORKER_USE_BOUND
    _WORKER_PROBLEM = problem
    _WORKER_STATE = state
    _WORKER_K = k_value
    _WORKER_QUERY = query_vertex
    _WORKER_DISTANCE = incumbent_distance
    _WORKER_EDGES = incumbent_edges
    _WORKER_USE_BOUND = use_bound_pruning


def _worker_search(first_vertex: int) -> SearchResult:
    if (
        _WORKER_PROBLEM is None
        or _WORKER_STATE is None
        or _WORKER_K is None
        or _WORKER_QUERY is None
        or _WORKER_DISTANCE is None
        or _WORKER_EDGES is None
    ):
        raise RuntimeError("Worker was not initialized")
    return _search_one_root_branch(
        _WORKER_PROBLEM,
        _WORKER_STATE,
        _WORKER_K,
        _WORKER_QUERY,
        first_vertex,
        _WORKER_DISTANCE,
        _WORKER_EDGES,
        _WORKER_USE_BOUND,
    )


def search_aes(
    problem: Problem,
    state: dict[str, Any],
    k_value: int,
    query_vertex: int,
    workers: int = 1,
    use_bound_pruning: bool = True,
) -> SearchResult:
    """Run exact AES with ordered deletion, mean filtering, and bound pruning."""
    if workers < 1:
        raise ValueError("workers must be at least 1")
    root_vertices = selected_vertices(problem, state["selected_edges"])
    root_distance = community_distance(problem, query_vertex, root_vertices)
    if root_distance is None or not root_vertices[query_vertex]:
        raise ValueError("The initial query community is invalid")

    root_edges = bytes(state["selected_edges"])
    stats = new_stats()
    minimum_count = minimum_non_query_vertices(k_value)
    if use_bound_pruning and attribute_distance_lower_bound(
        problem, query_vertex, root_vertices, minimum_count
    ) >= root_distance:
        stats["bound_pruned_branches"] += 1
        return SearchResult(root_distance, root_edges, stats)

    candidates = [
        vertex
        for vertex in problem.vertices_by_priority
        if root_vertices[vertex] and vertex != query_vertex
    ]
    best = SearchResult(root_distance, root_edges, stats)

    if workers == 1 or len(candidates) <= 1:
        mutable_best: dict[str, Any] = {
            "distance": root_distance,
            "selected_edges": root_edges,
        }
        undo = UndoLog()
        runtime = SearchRuntime(len(problem.edge_to_vertices))
        for vertex in candidates:
            _search_branch(
                problem,
                k_value,
                query_vertex,
                vertex,
                state,
                undo,
                runtime,
                mutable_best,
                stats,
                minimum_count,
                use_bound_pruning,
            )
        return SearchResult(
            mutable_best["distance"], mutable_best["selected_edges"], stats
        )

    process_count = min(workers, len(candidates))
    with ProcessPoolExecutor(
        max_workers=process_count,
        initializer=_initialize_worker,
        initargs=(
            problem,
            state,
            k_value,
            query_vertex,
            root_distance,
            root_edges,
            use_bound_pruning,
        ),
    ) as executor:
        for branch_result in executor.map(_worker_search, candidates):
            merge_stats(stats, branch_result.stats)
            if branch_result.distance < best.distance:
                best = SearchResult(
                    branch_result.distance,
                    branch_result.selected_edges,
                    stats,
                )
    best.stats = stats
    return best
