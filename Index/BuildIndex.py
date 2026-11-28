from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import sys
import time
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from typing import Any, Callable, Iterable
import subprocess

if __package__:
    from .support import data_io as rd
    from .support import index_helpers as hf
else:
    from support import data_io as rd
    from support import index_helpers as hf



# DEG Algorithm 3: index construction for two feature vectors per vertex.
# Both feature spaces are used; no single-feature selection is needed.
# Query alpha in [0, 1] mixes the two normalized distances (Equation 1).
# It is supplied at query time and is not a construction parameter.

# Construction defaults from Section 5.1 of the DEG paper.
ef_construction = 200  # Maximum total candidate count across Pareto frontiers.
M = 40  # Maximum number of outgoing dynamic edges per vertex.
selection_range = 0.1  # Minimum surviving alpha-range length per neighbor.

# Distance normalization factors e_max and s_max are computed from the data.
# Each is the maximum pairwise Euclidean distance in its feature space.

# Local execution settings; not DEG algorithm hyperparameters.
DEG_PROGRESS_INTERVAL = 100  # Report progress after this many inserted nodes.
PARALLE_OR_NOT = True  # True parallelizes exact distance normalization only.
THREAD_NUM = 8  # Number of worker processes used when parallel mode is enabled.
AUTO_TUNE_PARAMETERS = True  # Choose rough construction settings from dataset size.


# Dataset names and paths are resolved against FinalVersion/Data.
DATASET = (
    sys.argv[1]
    if __name__ == "__main__" and len(sys.argv) > 1
    else rd.DEFAULT_DATASET
)
DATA_DIR = rd.resolve_dataset_dir(DATASET)
DEFAULT_HYPERGRAPH_NPZ = DATA_DIR / "Hypergraph.npz"
DEFAULT_VERTEX_ATTRIBUTES_NPZ = DATA_DIR / "VertexAttribute.npz"
DEFAULT_HYPEREDGE_ATTRIBUTES_NPZ = DATA_DIR / "HyperedgeAttribute.npz"
DEFAULT_ADJACENT_TXT = DATA_DIR / "DenseTruss/Adjacent.txt"
DEFAULT_TRUSSNESS_TXT = DATA_DIR / "DenseTruss/Dense_Trussness.txt"


# DEG construction uses features and does not require DenseTruss preprocessing.


# Output paths for the original single-layer files and this without-range variant.
index_dir = DATA_DIR / "Index"
DEFAULT_DEG_INDEX_TXT = index_dir / "DEG_without_range_Index.txt"
DEFAULT_DEG_SEEDS_TXT = index_dir / "DEG_without_range_Seeds.txt"
DEFAULT_MULTILAYER_DEG_INDEX_TXT = index_dir / "MultiLayer_DEG_without_range_Index.txt"
DEFAULT_MULTILAYER_DEG_SEEDS_TXT = index_dir / "MultiLayer_DEG_without_range_Seeds.txt"
INDEX_CONSTRUCTION_TIME_TXT = Path(__file__).resolve().parent / "IndexConstructionTime.txt"


def WriteIndexConstructionTime(elapsed_seconds: float) -> Path:
    """Append one successful multilayer-index construction time record."""

    output_path = INDEX_CONSTRUCTION_TIME_TXT
    needs_header = not output_path.exists() or output_path.stat().st_size == 0
    with output_path.open("a", encoding="utf-8") as output:
        if needs_header:
            output.write("dataset\tconstruction_time_seconds\n")
        output.write(f"{DATASET}\t{elapsed_seconds:.6f}\n")
    return output_path


@dataclass(frozen=True)
class DEGConfig:
    """Algorithm 3 settings for building a DEG index over both feature spaces."""

    ef_construction: int = ef_construction
    max_edges: int = M
    selection_range: float = selection_range
    progress_interval: int = DEG_PROGRESS_INTERVAL
    parallel_or_not: bool = PARALLE_OR_NOT
    thread_num: int = THREAD_NUM
    auto_tune_parameters: bool = AUTO_TUNE_PARAMETERS
    hypergraph_path: str | Path = DEFAULT_HYPERGRAPH_NPZ
    vertex_attributes_path: str | Path = DEFAULT_VERTEX_ATTRIBUTES_NPZ
    hyperedge_attributes_path: str | Path = DEFAULT_HYPEREDGE_ATTRIBUTES_NPZ
    index_path: str | Path = DEFAULT_DEG_INDEX_TXT
    seeds_path: str | Path = DEFAULT_DEG_SEEDS_TXT
    multilayer_index_path: str | Path = DEFAULT_MULTILAYER_DEG_INDEX_TXT
    multilayer_seeds_path: str | Path = DEFAULT_MULTILAYER_DEG_SEEDS_TXT


def _evenly_spaced_vertex_ids(vertex_count: int, limit: int) -> list[int]:
    sample_size = min(vertex_count, limit)
    if sample_size == vertex_count:
        return list(range(vertex_count))
    if sample_size == 1:
        return [0]
    return sorted({
        round(index * (vertex_count - 1) / (sample_size - 1))
        for index in range(sample_size)
    })


def _pearson_correlation(first: list[float], second: list[float]) -> float | None:
    if len(first) != len(second) or len(first) < 2:
        return None
    first_mean = math.fsum(first) / len(first)
    second_mean = math.fsum(second) / len(second)
    first_centered = [value - first_mean for value in first]
    second_centered = [value - second_mean for value in second]
    denominator = math.sqrt(
        math.fsum(value * value for value in first_centered)
        * math.fsum(value * value for value in second_centered)
    )
    if denominator == 0.0:
        return None
    return math.fsum(
        left * right for left, right in zip(first_centered, second_centered)
    ) / denominator


def RecommendDEGParameters(
    hyperedge_to_vertices: list[list[int]],
    vertex_to_hyperedges: list[list[int]],
    vertex_combined_features: list[list[list[float]]],
) -> tuple[dict[str, int | float], dict[str, int | float | None]]:
    """Estimate explainable DEG starting parameters from the loaded data.

    ``M`` is the median structural neighbor count, ``ef_construction`` is two
    times ``M``, and the selection threshold follows agreement between
    the two distance spaces.
    """

    vertex_count = len(vertex_to_hyperedges)
    if vertex_count <= 0:
        raise ValueError("Cannot recommend DEG parameters for an empty dataset")
    if len(vertex_combined_features) != vertex_count:
        raise ValueError("Feature count does not match the vertex count")

    # A structural neighbor shares at least one input hyperedge with the vertex.
    structural_neighbor_counts: list[int] = []
    for vertex in range(vertex_count):
        structural_neighbors = {
            neighbor
            for hyperedge in vertex_to_hyperedges[vertex]
            for neighbor in hyperedge_to_vertices[hyperedge]
            if neighbor != vertex
        }
        structural_neighbor_counts.append(len(structural_neighbors))
    structural_neighbor_counts.sort()
    middle = vertex_count // 2
    if vertex_count % 2:
        neighbor_median = float(structural_neighbor_counts[middle])
    else:
        neighbor_median = (
            structural_neighbor_counts[middle - 1]
            + structural_neighbor_counts[middle]
        ) / 2.0

    available_neighbors = max(1, vertex_count - 1)
    max_edges = min(max(5, math.ceil(neighbor_median)), available_neighbors)

    feature_dimension = sum(
        len(vertex_combined_features[0][modality]) for modality in (0, 1)
    )
    ef_construction = min(2 * max_edges, available_neighbors)

    # Estimate whether the two modalities rank pairs similarly.  Low distance
    # correlation means useful neighbors may survive only over a narrow alpha
    # range, so use a less aggressive selection threshold.
    correlation_vertices = _evenly_spaced_vertex_ids(vertex_count, 128)
    first_distances: list[float] = []
    second_distances: list[float] = []
    for position, first_vertex in enumerate(correlation_vertices):
        for second_vertex in correlation_vertices[position + 1:]:
            first_distances.append(math.dist(
                vertex_combined_features[first_vertex][0],
                vertex_combined_features[second_vertex][0],
            ))
            second_distances.append(math.dist(
                vertex_combined_features[first_vertex][1],
                vertex_combined_features[second_vertex][1],
            ))
    distance_correlation = _pearson_correlation(
        first_distances, second_distances,
    )
    if distance_correlation is None or distance_correlation >= 0.75:
        selection_range = 0.10
    elif distance_correlation >= 0.40:
        selection_range = 0.08
    else:
        selection_range = 0.05

    parameters: dict[str, int | float] = {
        "ef_construction": ef_construction,
        "max_edges": max_edges,
        "selection_range": selection_range,
    }
    diagnostics: dict[str, int | float | None] = {
        "vertices_used_for_neighbor_median": vertex_count,
        "structural_neighbor_median": neighbor_median,
        "combined_feature_dimension": feature_dimension,
        "distance_correlation": distance_correlation,
    }
    return parameters, diagnostics



def DataRead(
    hypergraph_path: str | Path = DEFAULT_HYPERGRAPH_NPZ,
    vertex_attributes_path: str | Path = DEFAULT_VERTEX_ATTRIBUTES_NPZ,
    hyperedge_attributes_path: str | Path = DEFAULT_HYPEREDGE_ATTRIBUTES_NPZ,
) -> dict:
    hypergraph_path = rd.resolve_hypergraph_path(Path(hypergraph_path))
    vertex_attributes_path = rd.resolve_vertex_attributes_path(Path(vertex_attributes_path))
    hyperedge_attributes_path = rd.resolve_hyperedge_attributes_path(Path(hyperedge_attributes_path))

    (
        hyperedge_to_vertices,
        vertex_to_hyperedges,
        vertex_features,
        hyperedge_features,
    ) = rd.load_hypergraph_with_features(
        hypergraph_path,
        vertex_attributes_path,
        hyperedge_attributes_path,
    )

    rd.write_hyperedge_to_vertices_txt(
        hyperedge_to_vertices,
        hypergraph_path,
    )

    return {
        "hyperedge_to_vertices": hyperedge_to_vertices,
        "vertex_to_hyperedges": vertex_to_hyperedges,
        "vertex_features": vertex_features,
        "hyperedge_features": hyperedge_features,
    }


def CheckFeaturesUniformity(features: list[list[float]]) -> int:
    feature_lengths = [len(feature) for feature in features]
    if len(set(feature_lengths)) != 1:
        raise ValueError("Features lengths are not uniform")
    return feature_lengths[0]


DistancePair = tuple[float, float]
PairDistance = Callable[[int, int], DistancePair]


@dataclass(frozen=True)
class AlphaInterval:
    """An alpha interval; endpoint flags preserve the strict RNG inequalities."""

    lower: float
    upper: float
    lower_closed: bool = True
    upper_closed: bool = True

    def contains(self, alpha: float) -> bool:
        return (
            (alpha > self.lower or (alpha == self.lower and self.lower_closed))
            and (alpha < self.upper or (alpha == self.upper and self.upper_closed))
        )


DEGGraph = list[dict[int, None]]


@dataclass(frozen=True)
class LayeredDEGEdge:
    """A locked directed DEG edge and the inclusive layers where it exists."""

    k_min: int
    k_max: int


LayeredDEGGraph = list[dict[int, LayeredDEGEdge]]


def _nonempty_interval(
    lower: float, upper: float, lower_closed: bool, upper_closed: bool,
) -> AlphaInterval | None:
    if lower < upper or (lower == upper and lower_closed and upper_closed):
        return AlphaInterval(lower, upper, lower_closed, upper_closed)
    return None


def _intersect_intervals(
    first: AlphaInterval | None, second: AlphaInterval | None,
) -> AlphaInterval | None:
    if first is None or second is None:
        return None
    lower = max(first.lower, second.lower)
    upper = min(first.upper, second.upper)
    return _nonempty_interval(
        lower, upper,
        first.contains(lower) and second.contains(lower),
        first.contains(upper) and second.contains(upper),
    )


def _strictly_closer_range(
    first: DistancePair, second: DistancePair,
) -> AlphaInterval | None:
    """Solve alpha*first.e+(1-alpha)*first.s < the corresponding second distance.

    Solve Equations 2/3 directly, including zero slopes and equal distances.
    The paper's four sign cases omit equality cases; strict boundaries stay open.
    """
    intercept = first[1] - second[1]
    slope = (first[0] - second[0]) - intercept
    if slope == 0.0:
        return AlphaInterval(0.0, 1.0) if intercept < 0.0 else None
    boundary = -intercept / slope
    if slope > 0.0:
        if boundary <= 0.0:
            return None
        if boundary > 1.0:
            return AlphaInterval(0.0, 1.0)
        return AlphaInterval(0.0, boundary, True, False)
    if boundary >= 1.0:
        return None
    if boundary < 0.0:
        return AlphaInterval(0.0, 1.0)
    return AlphaInterval(boundary, 1.0, False, True)


def _pairwise_selection_range_length(
    source_vertex: int,
    candidate: int,
    selected: int,
    distance: PairDistance,
) -> float:
    """Return the candidate's surviving alpha length against one neighbor.

    Every selected neighbor is judged independently from a fresh [0, 1].  The
    result is used only as a construction-time admission test and is never
    attached to an edge.
    """

    source_to_candidate = distance(source_vertex, candidate)
    pruned = _intersect_intervals(
        _strictly_closer_range(
            distance(source_vertex, selected), source_to_candidate,
        ),
        _strictly_closer_range(
            distance(candidate, selected), source_to_candidate,
        ),
    )
    if pruned is None:
        return 1.0
    return 1.0 - (pruned.upper - pruned.lower)


_NORMALIZER_WORKER_FEATURES: list[list[list[float]]] | None = None


def _InitializeNormalizerWorker(features: list[list[list[float]]]) -> None:
    """Install read-only feature data once in each normalization worker."""

    global _NORMALIZER_WORKER_FEATURES
    _NORMALIZER_WORKER_FEATURES = features


def _ComputeNormalizerChunk(bounds: tuple[int, int]) -> tuple[float, float, int]:
    """Return both local distance maxima for a range of first-vertex IDs."""

    if _NORMALIZER_WORKER_FEATURES is None:
        raise RuntimeError("Normalizer worker was not initialized")
    start, stop = bounds
    vertex_count = len(_NORMALIZER_WORKER_FEATURES[0])
    maxima = [0.0, 0.0]
    for first in range(start, stop):
        for second in range(first + 1, vertex_count):
            for modality in (0, 1):
                distance = math.dist(
                    _NORMALIZER_WORKER_FEATURES[modality][first],
                    _NORMALIZER_WORKER_FEATURES[modality][second],
                )
                if not math.isfinite(distance):
                    raise ValueError("Feature distances overflow floating-point range")
                maxima[modality] = max(maxima[modality], distance)
    return maxima[0], maxima[1], stop - start


def _ComputeNormalizersParallel(
    features: list[list[list[float]]],
    progress_interval: int,
    process_count: int,
) -> list[float]:
    """Compute exact distance normalizers in processes without changing results."""

    if process_count <= 0:
        raise ValueError("thread_num must be a positive integer in parallel mode")
    vertex_count = len(features[0])
    pair_rows = max(0, vertex_count - 1)
    if pair_rows == 0:
        print(f"[DEG][Normalization] {vertex_count}/{vertex_count}")
        return [0.0, 0.0]

    worker_count = min(process_count, pair_rows)
    chunk_size = max(1, math.ceil(pair_rows / (worker_count * 8)))
    chunks = [
        (start, min(start + chunk_size, pair_rows))
        for start in range(0, pair_rows, chunk_size)
    ]
    print(
        f"[DEG][Normalization] Parallel mode: "
        f"processes={worker_count}, chunks={len(chunks)}"
    )

    maxima = [0.0, 0.0]
    completed_rows = 0
    next_progress = progress_interval
    with ProcessPoolExecutor(
        max_workers=worker_count,
        initializer=_InitializeNormalizerWorker,
        initargs=(features,),
    ) as executor:
        futures = [executor.submit(_ComputeNormalizerChunk, chunk) for chunk in chunks]
        for future in as_completed(futures):
            first_maximum, second_maximum, finished_rows = future.result()
            maxima[0] = max(maxima[0], first_maximum)
            maxima[1] = max(maxima[1], second_maximum)
            completed_rows += finished_rows
            if completed_rows >= next_progress:
                print(f"[DEG][Normalization] {completed_rows}/{vertex_count}")
                next_progress = (
                    completed_rows // progress_interval + 1
                ) * progress_interval

    print(f"[DEG][Normalization] {vertex_count}/{vertex_count}")
    return maxima


class DEGFeatureSpace:
    """Two Euclidean feature spaces normalized as in Equation 1 of the paper."""

    def __init__(
        self,
        combined_features: list[list[list[float]]],
        progress_interval: int,
        parallel_or_not: bool = False,
        thread_num: int = 1,
    ) -> None:
        if not combined_features:
            raise ValueError("Cannot build a DEG index for an empty dataset")
        if any(len(pair) != 2 for pair in combined_features):
            raise ValueError("Every vertex must have exactly two feature vectors")
        self.features = [
            [[float(value) for value in pair[modality]] for pair in combined_features]
            for modality in (0, 1)
        ]
        for rows in self.features:
            if CheckFeaturesUniformity(rows) == 0:
                raise ValueError("Both feature spaces must have a positive dimension")
            if any(not math.isfinite(value) for row in rows for value in row):
                raise ValueError("Features must contain only finite numbers")
        self.vertex_count = len(combined_features)
        self.centroid = [
            [math.fsum(column) / self.vertex_count for column in zip(*rows)]
            for rows in self.features
        ]

        # Exact dataset diameters, as defined in Equation 1. This is quadratic
        # in vertex count, but does not allocate a quadratic distance matrix.
        print(f"[DEG] Computing exact distance normalizers for {self.vertex_count} vertices")
        if parallel_or_not:
            maxima = _ComputeNormalizersParallel(
                self.features, progress_interval, thread_num,
            )
        else:
            maxima = [0.0, 0.0]
            for first in range(self.vertex_count):
                for second in range(first + 1, self.vertex_count):
                    for modality in (0, 1):
                        distance = math.dist(
                            self.features[modality][first], self.features[modality][second],
                        )
                        if not math.isfinite(distance):
                            raise ValueError("Feature distances overflow floating-point range")
                        maxima[modality] = max(maxima[modality], distance)
                if (first + 1) % progress_interval == 0 or first + 1 == self.vertex_count:
                    print(f"[DEG][Normalization] {first + 1}/{self.vertex_count}")
        self.normalizers = (maxima[0], maxima[1])
        self.centroid_distances = [
            tuple(
                math.dist(self.features[modality][vertex], self.centroid[modality])
                / maxima[modality] if maxima[modality] > 0.0 else 0.0
                for modality in (0, 1)
            )
            for vertex in range(self.vertex_count)
        ]
        # A bounded per-build cache avoids retaining all N*(N-1)/2 pairs.
        self._cached_pair = lru_cache(maxsize=65536)(self._uncached_pair)

    def _uncached_pair(self, first: int, second: int) -> DistancePair:
        return tuple(
            math.dist(self.features[modality][first], self.features[modality][second])
            / self.normalizers[modality] if self.normalizers[modality] > 0.0 else 0.0
            for modality in (0, 1)
        )

    def pair(self, first: int, second: int) -> DistancePair:
        if not (0 <= first < self.vertex_count and 0 <= second < self.vertex_count):
            raise IndexError("DEG vertex ID is out of range")
        return self._cached_pair(min(first, second), max(first, second))


def _pareto_frontier(
    ordered_vertices: list[int], scores: dict[int, DistancePair],
) -> list[int]:
    """A 2D skyline scan over IDs sorted by (first distance, second distance, ID)."""
    frontier: list[int] = []
    best_second = math.inf
    for _, group in groupby(ordered_vertices, key=lambda vertex: scores[vertex][0]):
        same_first = list(group)
        minimum_second = scores[same_first[0]][1]
        if minimum_second < best_second:
            # Identical distance pairs do not strictly dominate one another.
            frontier.extend(
                vertex for vertex in same_first
                if scores[vertex][1] == minimum_second
            )
            best_second = minimum_second
    return frontier


def FindPF(
    candidate_vertices: Iterable[int],
    distance_pairs: dict[int, DistancePair],
    capacity: int,
) -> list[list[int]]:
    """Peel nearest-first Pareto frontiers, with a bound on total vertex count.

    Within a frontier, (first distance, second distance, ID) is a deterministic
    traversal order. If the last frontier overflows the pool, retain its prefix.
    """
    if capacity <= 0:
        raise ValueError("Pareto candidate capacity must be positive")
    remaining = sorted(set(candidate_vertices), key=lambda v: (*distance_pairs[v], v))
    frontiers: list[list[int]] = []
    retained = 0
    while remaining and retained < capacity:
        frontier = _pareto_frontier(remaining, distance_pairs)
        selected = frontier[:capacity - retained]
        frontiers.append(selected)
        retained += len(selected)
        removed = set(frontier)
        remaining = [vertex for vertex in remaining if vertex not in removed]
    return frontiers


def GPS(
    graph: DEGGraph,
    query_vertex: int,
    entry_points: Iterable[int],
    ef_construction: int,
    distance: PairDistance,
) -> list[list[int]]:
    """Algorithm 1: Greedy Pareto Frontier Search on the partially built graph.
    """
    if ef_construction <= 0:
        raise ValueError("ef_construction must be positive")
    visited = set(entry_points) - {query_vertex}
    explored: set[int] = set()
    scores = {vertex: distance(query_vertex, vertex) for vertex in visited}
    frontiers = FindPF(visited, scores, ef_construction)

    # Keep the pool bounded, but finish exploring retained candidates even when
    # it is full. The paper's line 9 stops earlier than its convergence prose;
    # this follows ComponentInitDEG::SearchAtLayer in the authors' reference:
    # https://github.com/Heisenberg-Yin/DEG/blob/main/src/component_init.cpp
    while frontiers:
        new_nodes: list[int] = []
        for frontier in frontiers:
            new_nodes = [vertex for vertex in frontier if vertex not in explored]
            if new_nodes:
                break
        if not new_nodes:
            break
        candidates = {vertex for frontier in frontiers for vertex in frontier}
        for vertex in new_nodes:
            explored.add(vertex)
            for neighbor in graph[vertex]:
                if neighbor == query_vertex or neighbor in visited:
                    continue
                visited.add(neighbor)
                candidates.add(neighbor)
                scores[neighbor] = distance(query_vertex, neighbor)
        frontiers = FindPF(candidates, scores, ef_construction)
    return frontiers


def DRNGPrune(
    source_vertex: int,
    candidate_frontiers: list[list[int]],
    max_edges: int,
    selection_range: float,
    distance: PairDistance,
) -> dict[int, None]:
    """Select neighbors using independent pairwise alpha-range judgments.

    A candidate must retain at least ``selection_range`` of [0, 1]
    against every already selected neighbor.  Each comparison starts again
    from [0, 1]; ranges are neither accumulated nor stored on accepted edges.
    """
    if max_edges <= 0:
        raise ValueError("max_edges must be positive")
    if not 0.0 <= selection_range <= 1.0:
        raise ValueError("selection_range must be in [0, 1]")
    neighbors: dict[int, None] = {}
    seen = {source_vertex}
    for frontier in candidate_frontiers:
        for candidate in frontier:
            if candidate in seen:
                continue
            seen.add(candidate)
            if any(
                _pairwise_selection_range_length(
                    source_vertex, candidate, selected, distance,
                ) < selection_range
                for selected in neighbors
            ):
                continue
            neighbors[candidate] = None
            if len(neighbors) == max_edges:
                return neighbors
    return neighbors


def UpdateEntryPoints(
    entry_points: set[int], vertex: int, centroid_distances: list[DistancePair],
) -> set[int]:
    """Maintain the inverse Pareto frontier relative to the fixed dataset centroid."""
    candidates = entry_points | {vertex}
    scores = {v: (-centroid_distances[v][0], -centroid_distances[v][1]) for v in candidates}
    ordered = sorted(candidates, key=lambda v: (*scores[v], v))
    return set(_pareto_frontier(ordered, scores))


def FindUnreachableVertices(graph: DEGGraph, entry_points: Iterable[int]) -> list[int]:
    """Check directed reachability without alpha filtering; do not add repair edges."""
    reached = set(entry_points)
    pending = list(reached)
    while pending:
        for neighbor in graph[pending.pop()]:
            if neighbor not in reached:
                reached.add(neighbor)
                pending.append(neighbor)
    return sorted(set(range(len(graph))) - reached)


def WriteDEGIndex(
    graph: DEGGraph, entry_points: set[int],
    space: DEGFeatureSpace, config: DEGConfig,
) -> tuple[Path, Path]:
    """Save a range-free JSON-lines index and one seed vertex per line."""
    output_path = Path(config.index_path)
    seeds_path = Path(config.seeds_path)
    if not output_path.is_absolute():
        output_path = base_dir / output_path
    if not seeds_path.is_absolute():
        seeds_path = base_dir / seeds_path
    output_path, seeds_path = output_path.resolve(), seeds_path.resolve()
    if output_path == seeds_path:
        raise ValueError("The index and seed output paths must be different")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    seeds_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format": "DEG-without-range-1", "vertex_count": len(graph),
        "distance": "normalized_euclidean",
        "feature_order": ["vertex", "average_incident_hyperedge"],
        "feature_dimensions": [len(rows[0]) for rows in space.features],
        "e_max": space.normalizers[0], "s_max": space.normalizers[1],
        "ef_construction": config.ef_construction, "max_edges": config.max_edges,
        "selection_range": config.selection_range,
    }
    with output_path.open("w", encoding="utf-8") as output:
        output.write(json.dumps(metadata, allow_nan=False) + "\n")
        for vertex, neighbors in enumerate(graph):
            row = {
                "vertex_id": vertex,
                "neighbors": [
                    {"vertex_id": neighbor}
                    for neighbor in neighbors
                ],
            }
            output.write(json.dumps(row, allow_nan=False) + "\n")
    with seeds_path.open("w", encoding="utf-8") as output:
        for vertex in sorted(entry_points):
            output.write(f"{vertex}\n")
    return output_path, seeds_path


def DEGBuild(
    config: DEGConfig | None = None,
    data: dict[str, Any] | None = None,
    save_output: bool = True,
) -> dict[str, Any]:
    
    """Algorithm 3: DEGBuild, using both attributes already attached to each vertex."""
    
    runtime_config = config or DEGConfig()
    for name in ("ef_construction", "max_edges", "progress_interval"):
        value = getattr(runtime_config, name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if not 0.0 <= runtime_config.selection_range <= 1.0:
        raise ValueError("selection_range must be in [0, 1]")
    if runtime_config.parallel_or_not:
        if (
            isinstance(runtime_config.thread_num, bool)
            or not isinstance(runtime_config.thread_num, int)
            or runtime_config.thread_num <= 0
        ):
            raise ValueError("thread_num must be a positive integer in parallel mode")
    if data is None:
        data = DataRead(
            runtime_config.hypergraph_path,
            runtime_config.vertex_attributes_path,
            runtime_config.hyperedge_attributes_path,
        )
    hyperedge_to_vertices = data["hyperedge_to_vertices"]
    vertex_to_hyperedges = data["vertex_to_hyperedges"]
    vertex_features = data["vertex_features"]
    hyperedge_features = data["hyperedge_features"]
    
    
    E = len(hyperedge_to_vertices)
    V = len(vertex_to_hyperedges)


    vertex_combined_features = data.get("vertex_combined_features")
    if vertex_combined_features is None:
        vertex_combined_features = hf.build_vertex_features_with_incident_hyperedge_average(
            vertex_features, hyperedge_features, vertex_to_hyperedges,
        )
    space = DEGFeatureSpace(
        vertex_combined_features,
        runtime_config.progress_interval,
        runtime_config.parallel_or_not,
        runtime_config.thread_num,
    )

    # Algorithm 3, lines 2-3: fixed centroid c and the first vertex x0.
    # Future vertices have empty slots but cannot be visited before insertion.
    graph: DEGGraph = [{} for _ in range(V)]
    entry_points = {0}
    print(f"[DEG] Building index: vertices={V}, M={runtime_config.max_edges}, "
          f"ef_construction={runtime_config.ef_construction}, "
          f"selection_range={runtime_config.selection_range}")

    # Algorithm 3, lines 4-8: insert one node, find candidates, then select edges.
    for vertex in range(1, V):
        candidate_frontiers = GPS(
            graph, vertex, entry_points, runtime_config.ef_construction, space.pair,
        )
        graph[vertex] = DRNGPrune(
            vertex, candidate_frontiers, runtime_config.max_edges,
            runtime_config.selection_range, space.pair,
        )

        # Lines 9-10: offer a reverse edge and re-prune even below the degree
        # bound. Re-run the pairwise judgment for the target neighbor.
        for neighbor in tuple(graph[vertex]):
            reverse_candidates = set(graph[neighbor]) | {vertex}
            reverse_scores = {candidate: space.pair(neighbor, candidate)
                              for candidate in reverse_candidates}
            reverse_frontiers = FindPF(
                reverse_candidates, reverse_scores, len(reverse_candidates),
            )
            graph[neighbor] = DRNGPrune(
                neighbor, reverse_frontiers, runtime_config.max_edges,
                runtime_config.selection_range, space.pair,
            )

        # Line 11: update the inverse Pareto frontier of the fixed centroid.
        entry_points = UpdateEntryPoints(entry_points, vertex, space.centroid_distances)
        if (vertex + 1) % runtime_config.progress_interval == 0 or vertex + 1 == V:
            print(f"[DEG][Build] {vertex + 1}/{V}, entry_points={len(entry_points)}")

    # Bounded approximate candidate search and threshold pruning do not impose
    # a connectivity invariant. Report disconnected vertices instead of silently
    # changing Algorithm 3 with a separate connectivity-repair pass.
    unreachable = FindUnreachableVertices(graph, entry_points)
    if unreachable:
        print(f"[DEG][Warning] {len(unreachable)}/{V} vertices are unreachable "
              "from the entry points even without alpha filtering; no repair edges were added.")
    data["vertex_combined_features"] = vertex_combined_features
    data["deg_graph"] = graph
    data["deg_entry_points"] = sorted(entry_points)
    data["deg_unreachable_vertices"] = unreachable
    data["deg_centroid"] = space.centroid
    data["deg_normalizers"] = {"e_max": space.normalizers[0], "s_max": space.normalizers[1]}
    if save_output:
        index_path, seeds_path = WriteDEGIndex(
            graph, entry_points, space, runtime_config,
        )
        data["deg_index_path"] = str(index_path)
        data["deg_seeds_path"] = str(seeds_path)
        print(f"[DEG] Index saved to: {index_path}")
        print(f"[DEG] Entry points saved to: {seeds_path}")
    else:
        data["deg_index_path"] = None
        data["deg_seeds_path"] = None
    return data


def _fixed_pair_distance(
    vertex_combined_features: list[list[list[float]]],
    normalizers: tuple[float, float],
) -> PairDistance:
    """Reuse the base DEG normalizers for every higher layer."""

    @lru_cache(maxsize=65536)
    def distance(first: int, second: int) -> DistancePair:
        if first == second:
            return (0.0, 0.0)
        first, second = min(first, second), max(first, second)
        return tuple(
            math.dist(
                vertex_combined_features[first][modality],
                vertex_combined_features[second][modality],
            ) / normalizers[modality] if normalizers[modality] > 0.0 else 0.0
            for modality in (0, 1)
        )

    return distance


def FindLayerEntryPoints(
    vertex_combined_features: list[list[list[float]]],
    active_vertices: Iterable[int],
    normalizers: tuple[float, float],
) -> set[int]:
    """Compute the inverse Pareto frontier of the current layer centroid."""

    active = sorted(set(active_vertices))
    if not active:
        return set()
    centroids = [
        [
            math.fsum(vertex_combined_features[v][modality][dimension] for v in active)
            / len(active)
            for dimension in range(len(vertex_combined_features[active[0]][modality]))
        ]
        for modality in (0, 1)
    ]
    centroid_distances = {
        vertex: tuple(
            math.dist(vertex_combined_features[vertex][modality], centroids[modality])
            / normalizers[modality] if normalizers[modality] > 0.0 else 0.0
            for modality in (0, 1)
        )
        for vertex in active
    }
    inverse_scores = {
        vertex: (-distances[0], -distances[1])
        for vertex, distances in centroid_distances.items()
    }
    ordered = sorted(active, key=lambda vertex: (*inverse_scores[vertex], vertex))
    return set(_pareto_frontier(ordered, inverse_scores))


def ActiveDEGGraphAtLayer(
    graph: LayeredDEGGraph,
    vertex_trussness: list[int],
    layer: int,
) -> DEGGraph:
    """Materialize one logical layer without modifying historical edge records."""

    active_graph: DEGGraph = [{} for _ in graph]
    for source, neighbors in enumerate(graph):
        if vertex_trussness[source] < layer:
            continue
        active_graph[source] = {
            neighbor: None
            for neighbor, edge in neighbors.items()
            if edge.k_min <= layer <= edge.k_max
        }
    return active_graph


def DRNGCompleteLocked(
    source_vertex: int,
    candidate_frontiers: list[list[int]],
    locked_neighbors: dict[int, None],
    max_edges: int,
    selection_range: float,
    distance: PairDistance,
) -> dict[int, None]:
    """Fill free slots while preserving every existing edge unchanged."""

    if max_edges <= 0:
        raise ValueError("max_edges must be positive")
    if not 0.0 <= selection_range <= 1.0:
        raise ValueError("selection_range must be in [0, 1]")
    if len(locked_neighbors) > max_edges:
        raise ValueError("Locked neighbor count exceeds max_edges")

    neighbors = dict(locked_neighbors)
    if len(neighbors) == max_edges:
        return neighbors
    seen = {source_vertex, *neighbors}
    for frontier in candidate_frontiers:
        for candidate in frontier:
            if candidate in seen:
                continue
            seen.add(candidate)
            if any(
                _pairwise_selection_range_length(
                    source_vertex, candidate, selected, distance,
                ) < selection_range
                for selected in neighbors
            ):
                continue
            neighbors[candidate] = None
            if len(neighbors) == max_edges:
                return neighbors
    return neighbors


def BuildMultiLayerDEGIndex(
    base_graph: DEGGraph,
    base_entry_points: Iterable[int],
    vertex_combined_features: list[list[list[float]]],
    normalizers: tuple[float, float],
    vertex_trussness: list[int],
    config: DEGConfig,
) -> tuple[LayeredDEGGraph, dict[int, list[int]], dict[int, dict[str, int]]]:
    """Build locked higher layers incrementally from one complete base DEG."""

    vertex_count = len(base_graph)
    if len(vertex_combined_features) != vertex_count:
        raise ValueError("Feature count does not match the base DEG vertex count")
    if len(vertex_trussness) != vertex_count:
        raise ValueError("Trussness count does not match the base DEG vertex count")
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in vertex_trussness
    ):
        raise ValueError("Every vertex trussness value must be a non-negative integer")

    layered_graph: LayeredDEGGraph = [{} for _ in range(vertex_count)]
    for source, neighbors in enumerate(base_graph):
        for neighbor in neighbors:
            layered_graph[source][neighbor] = LayeredDEGEdge(
                k_min=0,
                k_max=min(vertex_trussness[source], vertex_trussness[neighbor]),
            )

    base_entries = sorted(set(base_entry_points))
    if any(not 0 <= vertex < vertex_count for vertex in base_entries):
        raise ValueError("A base DEG entry point is out of range")
    layer_entry_points = {0: base_entries}
    base_edge_count = sum(len(neighbors) for neighbors in base_graph)
    layer_statistics: dict[int, dict[str, int]] = {
        0: {
            "active_vertices": vertex_count,
            "edges_before_repair": base_edge_count,
            "edges_after_repair": base_edge_count,
            "deficient_before_repair": sum(
                len(neighbors) < config.max_edges for neighbors in base_graph
            ),
            "deficient_after_repair": sum(
                len(neighbors) < config.max_edges for neighbors in base_graph
            ),
            "new_forward_edges": 0,
            "new_reverse_edges": 0,
        }
    }
    distance = _fixed_pair_distance(vertex_combined_features, normalizers)
    maximum_layer = max(vertex_trussness, default=0)
    populated_truss_levels = set(vertex_trussness)
    reused_layer_report_interval = max(1, math.ceil(maximum_layer / 100))

    for layer in range(1, maximum_layer + 1):
        layer_progress = 100.0 * layer / maximum_layer
        # Moving from layer k to k + 1 only changes the logical graph when
        # vertices with trussness k are removed. Otherwise the active vertices,
        # locked edges, entry points, and deficient set are identical.
        if layer - 1 not in populated_truss_levels:
            previous_statistics = layer_statistics[layer - 1]
            previous_edges = previous_statistics["edges_after_repair"]
            previous_deficient = previous_statistics["deficient_after_repair"]
            layer_entry_points[layer] = list(layer_entry_points[layer - 1])
            layer_statistics[layer] = {
                "active_vertices": previous_statistics["active_vertices"],
                "edges_before_repair": previous_edges,
                "edges_after_repair": previous_edges,
                "deficient_before_repair": previous_deficient,
                "deficient_after_repair": previous_deficient,
                "new_forward_edges": 0,
                "new_reverse_edges": 0,
            }
            if (
                layer % reused_layer_report_interval == 0
                or layer == maximum_layer
            ):
                print(
                    f"[Multilayer_DEG][Layer {layer}/{maximum_layer} | "
                    f"{layer_progress:.2f}%] reused layer {layer - 1}; "
                    "no vertices were removed"
                )
            continue

        active_vertices = [
            vertex for vertex, trussness in enumerate(vertex_trussness)
            if trussness >= layer
        ]
        if not active_vertices:
            break
        active_graph = ActiveDEGGraphAtLayer(
            layered_graph, vertex_trussness, layer,
        )
        entry_points = FindLayerEntryPoints(
            vertex_combined_features, active_vertices, normalizers,
        )
        layer_entry_points[layer] = sorted(entry_points)
        edges_before = sum(len(active_graph[v]) for v in active_vertices)
        deficient_vertices = [
            vertex for vertex in active_vertices
            if len(active_graph[vertex]) < config.max_edges
        ]
        new_forward_edges = 0
        new_reverse_edges = 0

        # Process each vertex that was deficient after filtering at most once.
        # Reverse insertions may fill a later vertex before its own turn.
        for source in deficient_vertices:
            if len(active_graph[source]) >= config.max_edges:
                continue
            candidate_frontiers = GPS(
                active_graph, source, entry_points,
                config.ef_construction, distance,
            )
            locked_neighbors = dict(active_graph[source])
            completed_neighbors = DRNGCompleteLocked(
                source, candidate_frontiers, locked_neighbors,
                config.max_edges, config.selection_range, distance,
            )
            if any(neighbor not in completed_neighbors for neighbor in locked_neighbors):
                raise RuntimeError("Locked neighbors changed during forward repair")
            added_neighbors = [
                neighbor for neighbor in completed_neighbors
                if neighbor not in locked_neighbors
            ]
            active_graph[source] = completed_neighbors

            for neighbor in added_neighbors:
                edge = LayeredDEGEdge(
                    k_min=layer,
                    k_max=min(
                        vertex_trussness[source], vertex_trussness[neighbor],
                    ),
                )
                if neighbor in layered_graph[source]:
                    raise RuntimeError("An active locked edge was selected as a new edge")
                layered_graph[source][neighbor] = edge
                new_forward_edges += 1

                # Reverse insertion is independent: it cannot re-prune the
                # forward edge or any already locked neighbor of the target.
                if (
                    source not in active_graph[neighbor]
                    and len(active_graph[neighbor]) < config.max_edges
                ):
                    reverse_locked_neighbors = dict(active_graph[neighbor])
                    reverse_neighbors = DRNGCompleteLocked(
                        neighbor, [[source]], reverse_locked_neighbors,
                        config.max_edges, config.selection_range, distance,
                    )
                    if any(
                        locked not in reverse_neighbors
                        for locked in reverse_locked_neighbors
                    ):
                        raise RuntimeError("Locked neighbors changed during reverse repair")
                    if source in reverse_neighbors:
                        active_graph[neighbor] = reverse_neighbors
                        if source in layered_graph[neighbor]:
                            raise RuntimeError(
                                "An active reverse edge was selected as a new edge"
                            )
                        layered_graph[neighbor][source] = LayeredDEGEdge(
                            k_min=layer,
                            k_max=min(
                                vertex_trussness[neighbor], vertex_trussness[source],
                            ),
                        )
                        new_reverse_edges += 1

        deficient_after = sum(
            len(active_graph[vertex]) < config.max_edges
            for vertex in active_vertices
        )
        edges_after = sum(len(active_graph[v]) for v in active_vertices)
        layer_statistics[layer] = {
            "active_vertices": len(active_vertices),
            "edges_before_repair": edges_before,
            "edges_after_repair": edges_after,
            "deficient_before_repair": len(deficient_vertices),
            "deficient_after_repair": deficient_after,
            "new_forward_edges": new_forward_edges,
            "new_reverse_edges": new_reverse_edges,
        }
        print(
            f"[Multilayer_DEG][Layer {layer}/{maximum_layer} | "
            f"{layer_progress:.2f}%] vertices={len(active_vertices)}, "
            f"edges={edges_before}->{edges_after}, "
            f"deficient={len(deficient_vertices)}->{deficient_after}, "
            f"new={new_forward_edges}+{new_reverse_edges} reverse"
        )

    return layered_graph, layer_entry_points, layer_statistics


def WriteMultiLayerDEGIndex(
    graph: LayeredDEGGraph,
    layer_entry_points: dict[int, list[int]],
    layer_statistics: dict[int, dict[str, int]],
    vertex_trussness: list[int],
    vertex_combined_features: list[list[list[float]]],
    normalizers: tuple[float, float],
    config: DEGConfig,
) -> tuple[Path, Path]:
    """Write range-free multilayer edge records and per-layer entries."""

    output_path = Path(config.multilayer_index_path)
    seeds_path = Path(config.multilayer_seeds_path)
    if not output_path.is_absolute():
        output_path = base_dir / output_path
    if not seeds_path.is_absolute():
        seeds_path = base_dir / seeds_path
    output_path, seeds_path = output_path.resolve(), seeds_path.resolve()
    if output_path == seeds_path:
        raise ValueError("The multilayer index and seed output paths must be different")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    seeds_path.parent.mkdir(parents=True, exist_ok=True)

    metadata = {
        "format": "Multilayer-DEG-without-range-1",
        "vertex_count": len(graph),
        "maximum_layer": max(vertex_trussness, default=0),
        "distance": "normalized_euclidean",
        "feature_order": ["vertex", "average_incident_hyperedge"],
        "feature_dimensions": [
            len(vertex_combined_features[0][modality]) for modality in (0, 1)
        ],
        "e_max": normalizers[0],
        "s_max": normalizers[1],
        "ef_construction": config.ef_construction,
        "max_edges": config.max_edges,
        "selection_range": config.selection_range,
        "layer_statistics": layer_statistics,
    }
    vertex_total = len(graph)
    vertex_write_interval = max(1, config.progress_interval)
    print(
        f"[Multilayer_DEG][Write Index] 0/{vertex_total} | 0.00% -> "
        f"{output_path}",
        end="\r" if vertex_total else "\n",
        flush=True,
    )
    with output_path.open("w", encoding="utf-8") as output:
        output.write(json.dumps(metadata, allow_nan=False) + "\n")
        for vertex, neighbors in enumerate(graph):
            row = {
                "vertex_id": vertex,
                "max_trussness": vertex_trussness[vertex],
                "neighbors": [
                    {
                        "vertex_id": neighbor,
                        "k_min": edge.k_min,
                        "k_max": edge.k_max,
                    }
                    for neighbor, edge in sorted(neighbors.items())
                ],
            }
            output.write(json.dumps(row, allow_nan=False) + "\n")
            written_vertices = vertex + 1
            if (
                written_vertices % vertex_write_interval == 0
                or written_vertices == vertex_total
            ):
                print(
                    f"[Multilayer_DEG][Write Index] "
                    f"{written_vertices}/{vertex_total} | "
                    f"{100.0 * written_vertices / vertex_total:.2f}% -> "
                    f"{output_path}",
                    end="\n" if written_vertices == vertex_total else "\r",
                    flush=True,
                )

    sorted_layer_entries = sorted(layer_entry_points.items())
    layer_total = len(sorted_layer_entries)
    layer_write_interval = max(1, math.ceil(layer_total / 100))
    print(
        f"[Multilayer_DEG][Write Seeds] 0/{layer_total} | 0.00% -> "
        f"{seeds_path}",
        end="\r" if layer_total else "\n",
        flush=True,
    )
    with seeds_path.open("w", encoding="utf-8") as output:
        for written_layers, (layer, entry_points) in enumerate(
            sorted_layer_entries, start=1,
        ):
            output.write(json.dumps({
                "k": layer,
                "entry_points": entry_points,
            }) + "\n")
            if (
                written_layers % layer_write_interval == 0
                or written_layers == layer_total
            ):
                print(
                    f"[Multilayer_DEG][Write Seeds] "
                    f"{written_layers}/{layer_total} | "
                    f"{100.0 * written_layers / layer_total:.2f}% -> "
                    f"{seeds_path}",
                    end="\n" if written_layers == layer_total else "\r",
                    flush=True,
                )
    return output_path, seeds_path





def Multi_Layer(
    config: DEGConfig | None = None,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the base DEG and all locked incremental trussness layers."""

    runtime_config = config or DEGConfig()
    if data is None:
        data = DataRead(
            runtime_config.hypergraph_path,
            runtime_config.vertex_attributes_path,
            runtime_config.hyperedge_attributes_path,
        )
    hyperedge_to_vertices = data["hyperedge_to_vertices"]
    vertex_to_hyperedges = data["vertex_to_hyperedges"]
    V = len(vertex_to_hyperedges)

    if "vertex_max_trussness" not in data:
        required_files = [DEFAULT_ADJACENT_TXT, DEFAULT_TRUSSNESS_TXT]
        files_missing_or_empty = any(
            not Path(file).exists() or Path(file).stat().st_size == 0
            for file in required_files
        )

        if files_missing_or_empty:
            print("Required preprocessing files are missing or empty. Running preprocessing...")
            pre_truss_script = (
                Path(__file__).parent / "support" / "preprocessing.py"
            )
            subprocess.run(
                [sys.executable, str(pre_truss_script), str(DATA_DIR)], check=True,
            )
        else:
            print("Required preprocessing files are present. Skipping preprocessing.")

        # Read the adjacency as part of preprocessing validation. Vertex
        # trussness itself is derived from incident hyperedge trussness values.
        hf.ReadAdjacentList_without_delete(DEFAULT_ADJACENT_TXT)
        origin_trussness = hf.ReadSupport_without_delete(DEFAULT_TRUSSNESS_TXT)
        if len(origin_trussness) < len(hyperedge_to_vertices):
            raise ValueError("Dense trussness file has fewer entries than hyperedges")
        vertex_max_trussness = [
            max(
                (origin_trussness[hyperedge_id] for hyperedge_id in incident_hyperedges),
                default=0,
            )
            for incident_hyperedges in vertex_to_hyperedges
        ]
        data["vertex_max_trussness"] = vertex_max_trussness
    else:
        vertex_max_trussness = list(data["vertex_max_trussness"])

    if len(vertex_max_trussness) != V:
        raise ValueError("vertex_max_trussness length does not match the vertex count")
    data["vertex_max_trussness"] = vertex_max_trussness

    # The base DEG is an in-memory construction input for the multilayer index.
    # Do not emit the two standalone DEG files from Multi_Layer().
    construction_start = time.perf_counter()
    if runtime_config.auto_tune_parameters:
        vertex_combined_features = hf.build_vertex_features_with_incident_hyperedge_average(
            data["vertex_features"], data["hyperedge_features"], vertex_to_hyperedges,
        )
        data["vertex_combined_features"] = vertex_combined_features
        recommended, diagnostics = RecommendDEGParameters(
            hyperedge_to_vertices,
            vertex_to_hyperedges,
            vertex_combined_features,
        )
        runtime_config = replace(runtime_config, **recommended)
        data["deg_auto_tuned_parameters"] = dict(recommended)
        data["deg_auto_tune_diagnostics"] = dict(diagnostics)
        correlation = diagnostics["distance_correlation"]
        correlation_text = "undefined" if correlation is None else f"{correlation:.4f}"
        print(
            f"[DEG] Auto-tuned from data: "
            f"neighbor_median={diagnostics['structural_neighbor_median']}, "
            f"feature_dimension={diagnostics['combined_feature_dimension']}, "
            f"distance_correlation={correlation_text}; "
            f"ef_construction={runtime_config.ef_construction}, "
            f"M={runtime_config.max_edges}, "
            f"selection_range={runtime_config.selection_range}"
        )
    data = DEGBuild(runtime_config, data, save_output=False)
    normalizers = (
        float(data["deg_normalizers"]["e_max"]),
        float(data["deg_normalizers"]["s_max"]),
    )
    (
        multilayer_graph,
        layer_entry_points,
        layer_statistics,
    ) = BuildMultiLayerDEGIndex(
        base_graph=data["deg_graph"],
        base_entry_points=data["deg_entry_points"],
        vertex_combined_features=data["vertex_combined_features"],
        normalizers=normalizers,
        vertex_trussness=vertex_max_trussness,
        config=runtime_config,
    )
    multilayer_index_path, multilayer_seeds_path = WriteMultiLayerDEGIndex(
        graph=multilayer_graph,
        layer_entry_points=layer_entry_points,
        layer_statistics=layer_statistics,
        vertex_trussness=vertex_max_trussness,
        vertex_combined_features=data["vertex_combined_features"],
        normalizers=normalizers,
        config=runtime_config,
    )
    data["multilayer_deg_graph"] = multilayer_graph
    data["multilayer_deg_entry_points"] = layer_entry_points
    data["multilayer_deg_layer_statistics"] = layer_statistics
    data["multilayer_deg_index_path"] = str(multilayer_index_path)
    data["multilayer_deg_seeds_path"] = str(multilayer_seeds_path)
    construction_time = time.perf_counter() - construction_start
    construction_time_path = WriteIndexConstructionTime(construction_time)
    data["index_construction_time_seconds"] = construction_time
    data["index_construction_time_path"] = str(construction_time_path)
    print(f"[Multilayer_DEG] Index saved to: {multilayer_index_path}")
    print(f"[Multilayer_DEG] Entry points saved to: {multilayer_seeds_path}")
    print(
        f"[Multilayer_DEG] Construction time: {construction_time:.6f} s; "
        f"saved to: {construction_time_path}"
    )
    print(f"[Multilayer_DEG] Completed dataset: {DATASET} ({DATA_DIR})")
    return data

    
    
    
    
    
if __name__ == "__main__":
    Multi_Layer()
