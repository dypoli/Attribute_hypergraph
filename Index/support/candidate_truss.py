from __future__ import annotations

from bisect import bisect_left
from collections import deque
from typing import Any

if __package__:
    from . import aes_helpers as advanced_hf
else:
    import aes_helpers as advanced_hf


def _validate_parallel_rows(
    name: str,
    rows: list[list[int]],
    adjacency: list[list[int]],
) -> None:
    if len(rows) != len(adjacency):
        raise ValueError(
            f"{name} row count {len(rows)} does not match adjacency row count "
            f"{len(adjacency)}"
        )
    for edge, (row, neighbors) in enumerate(zip(rows, adjacency)):
        if len(row) != len(neighbors):
            raise ValueError(
                f"{name}[{edge}] length {len(row)} does not match adjacency "
                f"length {len(neighbors)}"
            )


def _query_component_mask(
    query_vertex: int,
    selected: list[int],
    data: dict[str, Any],
    adjacency: list[list[int]],
) -> list[int] | None:
    """Return the selected hyperedges in the query-connected component."""

    edge_count = len(selected)
    component = [0] * edge_count
    queue: deque[int] = deque()
    for edge in data["vertex_to_hyperedges"][query_vertex]:
        if selected[edge] == 1 and component[edge] == 0:
            component[edge] = 1
            queue.append(edge)
    if not queue:
        return None

    while queue:
        edge = queue.popleft()
        for neighbor in adjacency[edge]:
            if selected[neighbor] == 1 and component[neighbor] == 0:
                component[neighbor] = 1
                queue.append(neighbor)
    return component


def _maximal_k_truss_support(
    k_value: int,
    origin_support: list[int],
    trussness: list[int],
    support_delete_num: list[list[int]],
    adjacency: list[list[int]],
) -> tuple[list[int], list[int]]:
    """Recover exact support inside the precomputed maximal k-truss."""

    edge_count = len(adjacency)
    if len(origin_support) != edge_count or len(trussness) != edge_count:
        raise ValueError(
            "Support, trussness, and adjacency must contain the same number "
            "of hyperedges"
        )
    _validate_parallel_rows(
        "Dense_SupportInfo", support_delete_num, adjacency
    )

    selected = [int(value >= k_value) for value in trussness]
    support = origin_support.copy()
    for edge, is_selected in enumerate(selected):
        if is_selected == 0:
            support[edge] = -1
            continue
        for position, neighbor in enumerate(adjacency[edge]):
            if selected[neighbor] == 0:
                support[edge] -= support_delete_num[edge][position]
        if support[edge] < 0:
            raise ValueError(
                f"Recovered maximal-k-truss support is negative for edge "
                f"{edge}: {support[edge]}"
            )
    return selected, support


def _add_dirty_position(
    edge: int,
    removed_edge: int,
    adjacency: list[list[int]],
    pending: list[bytearray],
    dirty_rows: list[list[int] | None],
) -> None:
    """Record one newly removed neighbor for an allocated Adv-3 bitmap."""

    bitmap = pending[edge]
    if len(bitmap) == 0:
        return
    neighbors = adjacency[edge]
    position = bisect_left(neighbors, removed_edge)
    if position >= len(neighbors) or neighbors[position] != removed_edge:
        try:
            position = neighbors.index(removed_edge)
        except ValueError as error:
            raise ValueError(
                f"Adjacency is not symmetric for hyperedges "
                f"{removed_edge} and {edge}"
            ) from error
    if bitmap[position] == 0:
        if dirty_rows[edge] is None:
            dirty_rows[edge] = []
        dirty_rows[edge].append(position)


def _remove_initial_edges_with_bounds(
    k_value: int,
    initial_removed_edges: list[int],
    data: dict[str, Any],
    community_info: dict[str, Any],
) -> dict[str, int]:
    """Remove index-excluded edges and cascade using Adv-3 support bounds."""

    selected = community_info["selected_hyperedge"]
    upper = community_info["hyperedge_sup"]
    lower = community_info["hyperedge_sup_lower_bound"]
    adjacency = community_info["hyperedge_adj"]
    vertex_degree = community_info["vertex_removal"]
    removal_order = community_info["adv2_removed_order"]
    exact_loss = community_info["adv2_exact_loss"]
    initial_support = community_info["adv2_initial_support"]
    pending = community_info["hyperedge_pending"]
    dirty_rows = community_info["adv3_dirty_positions"]
    overcount = data["complex_triangle_num"]
    hyperedge_to_vertices = data["hyperedge_to_vertices"]
    threshold = k_value - 3

    queue = deque(initial_removed_edges)
    queued = set(initial_removed_edges)
    removed_count = 0
    exact_recompute_count = 0
    while queue:
        removed_edge = queue.popleft()
        if selected[removed_edge] == 0:
            continue
        removed_count += 1
        selected[removed_edge] = 0
        upper[removed_edge] = -1
        lower[removed_edge] = -1
        removal_order[removed_edge] = community_info[
            "adv2_next_removal_order"
        ]
        community_info["adv2_next_removal_order"] += 1

        for vertex in hyperedge_to_vertices[removed_edge]:
            vertex_degree[vertex] -= 1

        removed_vertices = hyperedge_to_vertices[removed_edge]
        for position, neighbor in enumerate(adjacency[removed_edge]):
            if selected[neighbor] == 0 or neighbor in queued:
                continue

            _add_dirty_position(
                neighbor,
                removed_edge,
                adjacency,
                pending,
                dirty_rows,
            )

            neighbor_vertices = hyperedge_to_vertices[neighbor]
            i = j = 0
            possible_loss = 0
            while i < len(removed_vertices) and j < len(neighbor_vertices):
                if removed_vertices[i] < neighbor_vertices[j]:
                    i += 1
                elif removed_vertices[i] > neighbor_vertices[j]:
                    j += 1
                else:
                    possible_loss += vertex_degree[removed_vertices[i]] - 1
                    i += 1
                    j += 1

            upper[neighbor] -= possible_loss - overcount[removed_edge][position]
            lower[neighbor] -= possible_loss

            if upper[neighbor] <= threshold:
                queue.append(neighbor)
                queued.add(neighbor)
                continue
            if lower[neighbor] > threshold:
                continue

            new_loss = advanced_hf._count_newly_lost_hypertriangles_adv3(
                data,
                neighbor,
                community_info,
            )
            exact_recompute_count += 1
            exact_loss[neighbor] += new_loss
            exact_support = initial_support[neighbor] - exact_loss[neighbor]
            if not lower[neighbor] <= exact_support <= upper[neighbor]:
                raise ValueError(
                    f"Exact support {exact_support} for hyperedge {neighbor} "
                    f"is outside estimated bounds "
                    f"[{lower[neighbor]}, {upper[neighbor]}]"
                )
            upper[neighbor] = exact_support
            lower[neighbor] = exact_support
            if exact_support <= threshold:
                queue.append(neighbor)
                queued.add(neighbor)

    return {
        "removed_edges": removed_count,
        "exact_support_recomputations": exact_recompute_count,
    }


def prepare_maximal_k_truss(
    k_value: int,
    query_vertex: int,
    data: dict[str, Any],
    adjacency: list[list[int]],
    *,
    origin_support: list[int],
    trussness: list[int],
    support_delete_num: list[list[int]],
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """Recover the query component of the maximal k-truss once.

    The returned immutable masks/support values can be reused by every index
    retrieval-ratio attempt for the same query and k value.
    """

    if not 0 <= query_vertex < len(data["vertex_to_hyperedges"]):
        raise IndexError(f"Invalid query vertex {query_vertex}")

    overcount = data.get("complex_triangle_num")
    if overcount is None:
        raise ValueError("data['complex_triangle_num'] is required")
    _validate_parallel_rows("Complex", overcount, adjacency)

    maximal_selected, maximal_support = _maximal_k_truss_support(
        k_value,
        origin_support,
        trussness,
        support_delete_num,
        adjacency,
    )
    query_component = _query_component_mask(
        query_vertex,
        maximal_selected,
        data,
        adjacency,
    )
    if query_component is None:
        return None

    component_support = tuple(
        maximal_support[edge] if query_component[edge] == 1 else -1
        for edge in range(len(adjacency))
    )
    return tuple(query_component), component_support


def initialize_index_candidate_truss_adv3(
    k_value: int,
    query_vertex: int,
    data: dict[str, Any],
    community_info: dict[str, Any],
    *,
    origin_support: list[int],
    trussness: list[int],
    support_delete_num: list[list[int]],
    prepared_maximal_k_truss: tuple[
        tuple[int, ...], tuple[int, ...]
    ] | None = None,
) -> list[int] | None:
    """Build an index candidate k-truss and reusable Advanced-3 root state.

    The exact maximal-k-truss support is recovered from preprocessing. Edges
    excluded by the DEG candidate mask are then treated as an initial removal
    batch. Bounds decide definite keep/remove cases; exact loss is settled only
    for ambiguous edges. On success, ``community_info`` is ready to be passed
    directly to ``Tree_Building_Dense_Model_Adv_3``.
    """

    adjacency = community_info["hyperedge_adj"]
    edge_count = len(adjacency)
    candidate_selected = tuple(community_info["selected_hyperedge"])
    if len(candidate_selected) != edge_count:
        raise ValueError("Candidate mask and adjacency size do not match")
    if not 0 <= query_vertex < len(data["vertex_to_hyperedges"]):
        raise IndexError(f"Invalid query vertex {query_vertex}")

    if prepared_maximal_k_truss is None:
        prepared_maximal_k_truss = prepare_maximal_k_truss(
            k_value,
            query_vertex,
            data,
            adjacency,
            origin_support=origin_support,
            trussness=trussness,
            support_delete_num=support_delete_num,
        )
        if prepared_maximal_k_truss is None:
            return None
    initial_selected_tuple, initial_support_tuple = prepared_maximal_k_truss
    if (
        len(initial_selected_tuple) != edge_count
        or len(initial_support_tuple) != edge_count
    ):
        raise ValueError(
            "Prepared maximal k-truss state and adjacency size do not match"
        )
    initial_selected = list(initial_selected_tuple)

    if not any(
        initial_selected[edge] == 1 and candidate_selected[edge] == 1
        for edge in data["vertex_to_hyperedges"][query_vertex]
    ):
        return None

    initial_support = list(initial_support_tuple)
    selected = initial_selected.copy()
    vertex_degree = [0] * len(data["vertex_to_hyperedges"])
    for edge, is_selected in enumerate(selected):
        if is_selected == 1:
            for vertex in data["hyperedge_to_vertices"][edge]:
                vertex_degree[vertex] += 1

    community_info["selected_hyperedge"] = selected
    community_info["hyperedge_sup"] = initial_support.copy()
    community_info["hyperedge_sup_lower_bound"] = initial_support.copy()
    community_info["vertex_removal"] = vertex_degree
    community_info["adv2_initial_selected"] = initial_selected_tuple
    community_info["adv2_initial_support"] = initial_support_tuple
    community_info["adv2_exact_loss"] = [0] * edge_count
    community_info["adv2_removed_order"] = [-1] * edge_count
    community_info["adv2_next_removal_order"] = 0
    community_info["hyperedge_pending"] = (
        advanced_hf.Initialize_Hyperedge_Pending(adjacency)
    )
    community_info["adv3_dirty_positions"] = (
        advanced_hf.Initialize_Adv3_Dirty_Positions(adjacency)
    )

    initial_removed_edges = [
        edge
        for edge in range(edge_count)
        if initial_selected[edge] == 1 and candidate_selected[edge] == 0
    ]
    candidate_stats = _remove_initial_edges_with_bounds(
        k_value,
        initial_removed_edges,
        data,
        community_info,
    )

    query_component = _query_component_mask(
        query_vertex,
        community_info["selected_hyperedge"],
        data,
        adjacency,
    )
    if query_component is None:
        return None

    # Other surviving components have no adjacency to the query component, so
    # discarding them cannot change support inside the returned community.
    for edge, in_query_component in enumerate(query_component):
        if (
            community_info["selected_hyperedge"][edge] == 1
            and in_query_component == 0
        ):
            community_info["selected_hyperedge"][edge] = 0
            community_info["hyperedge_sup"][edge] = -1
            community_info["hyperedge_sup_lower_bound"][edge] = -1

    selected_vertex = [0] * len(data["vertex_to_hyperedges"])
    vertex_degree = [0] * len(selected_vertex)
    for edge, is_selected in enumerate(community_info["selected_hyperedge"]):
        if is_selected == 1:
            for vertex in data["hyperedge_to_vertices"][edge]:
                selected_vertex[vertex] = 1
                vertex_degree[vertex] += 1
    if selected_vertex[query_vertex] != 1:
        return None
    community_info["selected_vertex"] = selected_vertex
    community_info["vertex_removal"] = vertex_degree
    community_info["index_candidate_stats"] = {
        "maximal_component_edges": sum(initial_selected),
        "index_candidate_edges": sum(
            initial_selected[edge] == 1 and candidate_selected[edge] == 1
            for edge in range(edge_count)
        ),
        "initially_excluded_edges": len(initial_removed_edges),
        "result_edges": sum(community_info["selected_hyperedge"]),
        **candidate_stats,
    }
    return community_info["hyperedge_sup"]
