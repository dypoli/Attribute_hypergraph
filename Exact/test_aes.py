from __future__ import annotations

import copy
import itertools
import random
import unittest

import numpy as np

from aes import (
    build_vertex_hyperedge_features,
    compute_normalized_query_distances,
    create_problem,
    initialize_state,
    minimum_non_query_vertices,
    search_aes,
)
from preprocessing import decompose_dense_truss


def make_complete_shared_vertex_problem(
    edge_count: int, distances: list[float]
):
    edge_to_vertices = [[0, edge + 1] for edge in range(edge_count)]
    vertex_to_edges = [list(range(edge_count))] + [
        [edge] for edge in range(edge_count)
    ]
    adjacency = [
        [other for other in range(edge_count) if other != edge]
        for edge in range(edge_count)
    ]
    support_value = (edge_count - 1) * (edge_count - 2) // 2
    support = [support_value] * edge_count
    overcount = [[0] * len(row) for row in adjacency]
    support_delete = [[0] * len(row) for row in adjacency]
    trussness = [edge_count] * edge_count
    problem = create_problem(
        edge_to_vertices,
        vertex_to_edges,
        adjacency,
        overcount,
        distances,
    )
    state = initialize_state(
        problem,
        trussness,
        support,
        support_delete,
        3,
        0,
    )
    return problem, state


class AESTests(unittest.TestCase):
    def test_preprocessing_support_info_reconstructs_every_truss_layer(self):
        rng = random.Random(19)
        for edge_count in range(4, 9):
            for _ in range(12):
                edge_to_vertices = [
                    sorted(
                        {0, edge + 4}
                        | {vertex for vertex in (1, 2, 3) if rng.getrandbits(1)}
                    )
                    for edge in range(edge_count)
                ]
                vertex_count = max(max(edge) for edge in edge_to_vertices) + 1
                vertex_to_edges = [[] for _ in range(vertex_count)]
                for edge, vertices in enumerate(edge_to_vertices):
                    for vertex in vertices:
                        vertex_to_edges[vertex].append(edge)
                adjacency = [
                    [
                        other
                        for other in range(edge_count)
                        if other != edge
                        and set(edge_to_vertices[edge]) & set(edge_to_vertices[other])
                    ]
                    for edge in range(edge_count)
                ]
                triangles = [
                    triple
                    for triple in itertools.combinations(range(edge_count), 3)
                    if set(edge_to_vertices[triple[0]])
                    & set(edge_to_vertices[triple[1]])
                    & set(edge_to_vertices[triple[2]])
                ]
                support = [
                    sum(edge in triangle for triangle in triangles)
                    for edge in range(edge_count)
                ]
                trussness, support_delete = decompose_dense_truss(
                    edge_to_vertices,
                    vertex_to_edges,
                    adjacency,
                    support,
                )

                for k_value in range(2, max(trussness) + 1):
                    active = {
                        edge
                        for edge, value in enumerate(trussness)
                        if value >= k_value
                    }
                    for edge in active:
                        direct = sum(
                            edge in triangle and set(triangle) <= active
                            for triangle in triangles
                        )
                        reconstructed = support[edge] - sum(
                            support_delete[edge][position]
                            for position, neighbor in enumerate(adjacency[edge])
                            if neighbor not in active
                        )
                        self.assertEqual(reconstructed, direct)

    def test_bound_pruning_preserves_the_optimum(self):
        rng = random.Random(37)
        for edge_count in (5, 6, 7):
            for _ in range(10):
                distances = [0.0] + [
                    rng.uniform(0.05, 1.0) for _ in range(edge_count)
                ]
                problem, state = make_complete_shared_vertex_problem(
                    edge_count, distances
                )
                without_bound = search_aes(
                    problem,
                    copy.deepcopy(state),
                    3,
                    0,
                    use_bound_pruning=False,
                )
                with_bound = search_aes(
                    problem,
                    copy.deepcopy(state),
                    3,
                    0,
                    use_bound_pruning=True,
                )
                self.assertAlmostEqual(with_bound.distance, without_bound.distance)
                self.assertEqual(with_bound.selected_edges, without_bound.selected_edges)

    def test_bound_prunes_equal_distance_root(self):
        problem, state = make_complete_shared_vertex_problem(
            6, [0.0] + [1.0] * 6
        )
        result = search_aes(problem, state, 3, 0, use_bound_pruning=True)
        self.assertEqual(result.stats["bound_pruned_branches"], 1)
        self.assertEqual(result.stats["candidate_communities"], 0)

    def test_search_restores_the_input_state(self):
        problem, state = make_complete_shared_vertex_problem(
            6, [0.0, 0.9, 0.7, 0.5, 0.4, 0.3, 0.2]
        )
        original = copy.deepcopy(state)
        search_aes(problem, state, 3, 0)
        self.assertEqual(state, original)

    def test_supports_match_direct_triangle_counts(self):
        problem, state = make_complete_shared_vertex_problem(
            6, [0.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
        )
        result = search_aes(problem, state, 3, 0)
        selected = result.selected_edges
        for target, active in enumerate(selected):
            if not active:
                continue
            others = [
                edge
                for edge, other_active in enumerate(selected)
                if other_active and edge != target
            ]
            direct_support = sum(
                bool(
                    set(problem.edge_to_vertices[target])
                    & set(problem.edge_to_vertices[first])
                    & set(problem.edge_to_vertices[second])
                )
                for first, second in itertools.combinations(others, 2)
            )
            self.assertGreaterEqual(direct_support, 1)

    def test_constant_attribute_space_has_zero_normalized_component(self):
        vertex_features = np.array([[0.0], [1.0], [2.0]])
        edge_features = np.zeros((2, 1))
        vertex_to_edges = [[0], [0, 1], [1]]
        vertex_space, averaged_edge_space = build_vertex_hyperedge_features(
            vertex_features, edge_features, vertex_to_edges
        )
        distances = compute_normalized_query_distances(
            vertex_space, averaged_edge_space, 0, 0.5, block_size=2
        )
        self.assertTrue(all(np.isfinite(distances)))
        self.assertEqual(distances, [0.0, 0.25, 0.5])

    def test_minimum_community_size_bound(self):
        self.assertEqual(minimum_non_query_vertices(2), 1)
        self.assertEqual(minimum_non_query_vertices(3), 1)
        self.assertGreaterEqual(minimum_non_query_vertices(100), 2)


if __name__ == "__main__":
    unittest.main()
