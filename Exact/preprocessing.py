from __future__ import annotations

from collections import deque
import os
from pathlib import Path
import platform
import shutil
import subprocess

from data_io import (
    PREPROCESSED_FILES,
    read_indexed_values,
    read_int_rows,
    write_hypergraph_text,
)


def _native_support_counter() -> Path | None:
    native_dir = Path(__file__).resolve().parent / "native"
    source = native_dir / "Dense_Support_count.cpp"
    if not source.is_file():
        return None
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        return None
    executable = native_dir / (
        "Dense_Support_count.exe"
        if platform.system() == "Windows"
        else "Dense_Support_count"
    )
    dependencies = [
        source,
        native_dir / "HelperFunc.h",
        native_dir / "read_data.cpp",
    ]
    if not executable.is_file() or any(
        dependency.stat().st_mtime > executable.stat().st_mtime
        for dependency in dependencies
    ):
        try:
            completed = subprocess.run(
                [compiler, "-O3", "-std=c++17", str(source), "-o", str(executable)],
                text=True,
                capture_output=True,
            )
        except OSError:
            return None
        if completed.returncode != 0:
            return None
    return executable


def _python_support_counter(
    dataset_dir: Path,
    edge_to_vertices: list[list[int]],
    vertex_to_edges: list[list[int]],
) -> None:
    """Portable fallback for adjacency, support, and overcount generation."""
    edge_count = len(edge_to_vertices)
    adjacency: list[list[int]] = []
    for edge, vertices in enumerate(edge_to_vertices):
        neighbors: set[int] = set()
        for vertex in vertices:
            neighbors.update(vertex_to_edges[vertex])
        neighbors.discard(edge)
        adjacency.append(sorted(neighbors))

    positions = [
        {neighbor: index for index, neighbor in enumerate(row)}
        for row in adjacency
    ]
    support = [0] * edge_count
    overcount = [[0] * len(row) for row in adjacency]
    for first in range(edge_count):
        for second in adjacency[first]:
            if second <= first:
                continue
            common_counts: dict[int, int] = {}
            for vertex in _common_vertices(
                edge_to_vertices[first], edge_to_vertices[second]
            ):
                for third in vertex_to_edges[vertex]:
                    if third > second:
                        common_counts[third] = common_counts.get(third, 0) + 1
            for third, common_vertex_count in common_counts.items():
                support[first] += 1
                support[second] += 1
                support[third] += 1
                duplicate_count = common_vertex_count - 1
                if duplicate_count:
                    for left, right in (
                        (first, second),
                        (first, third),
                        (second, third),
                    ):
                        overcount[left][positions[left][right]] += duplicate_count
                        overcount[right][positions[right][left]] += duplicate_count

    dense_dir = dataset_dir / "DenseTruss"
    _write_rows(dense_dir / PREPROCESSED_FILES["adjacency"], adjacency)
    _write_rows(dense_dir / PREPROCESSED_FILES["overcount"], overcount)
    _write_indexed_values(dense_dir / PREPROCESSED_FILES["support"], support)


def _run_support_counter(
    dataset_dir: Path,
    edge_to_vertices: list[list[int]],
    vertex_to_edges: list[list[int]],
) -> None:
    dense_dir = dataset_dir / "DenseTruss"
    dense_dir.mkdir(exist_ok=True)
    write_hypergraph_text(dataset_dir, edge_to_vertices)
    executable = _native_support_counter()
    if executable is not None:
        try:
            completed = subprocess.run(
                [executable, str(dataset_dir) + os.sep],
                text=True,
                capture_output=True,
            )
            if completed.returncode == 0:
                return
        except OSError:
            pass
    _python_support_counter(dataset_dir, edge_to_vertices, vertex_to_edges)


def _common_vertices(first: list[int], second: list[int]):
    i = j = 0
    while i < len(first) and j < len(second):
        if first[i] < second[j]:
            i += 1
        elif first[i] > second[j]:
            j += 1
        else:
            yield first[i]
            i += 1
            j += 1


def decompose_dense_truss(
    edge_to_vertices: list[list[int]],
    vertex_to_edges: list[list[int]],
    adjacency: list[list[int]],
    initial_support: list[int],
) -> tuple[list[int], list[list[int]]]:
    """Compute hyper-truss numbers and directed support-removal counts."""
    edge_count = len(edge_to_vertices)
    if len(adjacency) != edge_count or len(initial_support) != edge_count:
        raise ValueError("Preprocessing arrays do not match the hyperedge count")

    positions = [
        {neighbor: index for index, neighbor in enumerate(row)}
        for row in adjacency
    ]
    for edge, row in enumerate(adjacency):
        for neighbor in row:
            if edge not in positions[neighbor]:
                raise ValueError(f"Asymmetric adjacency: {edge}, {neighbor}")

    support = list(initial_support)
    if any(value < 0 for value in support):
        raise ValueError("Hyperedge support must be non-negative")
    maximum_support = max(support, default=0)
    buckets = [set() for _ in range(maximum_support + 1)]
    for edge, value in enumerate(support):
        buckets[value].add(edge)

    active = bytearray([1]) * edge_count
    trussness = [-1] * edge_count
    deletion_counts = [[0] * len(row) for row in adjacency]
    removed_count = 0

    for edge, value in enumerate(support):
        if value == 0:
            active[edge] = 0
            trussness[edge] = 2
            buckets[0].discard(edge)
            removed_count += 1

    k_value = 3
    while removed_count < edge_count:
        target_support = k_value - 2
        if target_support >= len(buckets):
            raise RuntimeError("Dense-truss peeling reached an invalid support level")
        queue: deque[int] = deque(buckets[target_support])
        while queue:
            removed_edge = queue.popleft()
            if not active[removed_edge] or support[removed_edge] > target_support:
                continue
            active[removed_edge] = 0
            trussness[removed_edge] = k_value
            buckets[support[removed_edge]].discard(removed_edge)
            removed_count += 1

            removed_vertices = edge_to_vertices[removed_edge]
            for neighbor in adjacency[removed_edge]:
                if not active[neighbor]:
                    continue
                seen_third_edges: set[int] = set()
                for vertex in _common_vertices(
                    removed_vertices, edge_to_vertices[neighbor]
                ):
                    for third_edge in vertex_to_edges[vertex]:
                        if (
                            third_edge <= neighbor
                            or not active[third_edge]
                            or third_edge in seen_third_edges
                        ):
                            continue
                        seen_third_edges.add(third_edge)
                        deletion_counts[removed_edge][
                            positions[removed_edge][neighbor]
                        ] += 1
                        deletion_counts[removed_edge][
                            positions[removed_edge][third_edge]
                        ] += 1

                        for affected_edge in (neighbor, third_edge):
                            old_support = support[affected_edge]
                            buckets[old_support].discard(affected_edge)
                            support[affected_edge] = old_support - 1
                            buckets[support[affected_edge]].add(affected_edge)
                            if support[affected_edge] <= target_support:
                                queue.append(affected_edge)
        k_value += 1

    support_delete = [[0] * len(row) for row in adjacency]
    for removed_edge, row in enumerate(adjacency):
        for position, neighbor in enumerate(row):
            support_delete[neighbor][positions[neighbor][removed_edge]] = (
                deletion_counts[removed_edge][position]
            )
    return trussness, support_delete


def _write_indexed_values(path: Path, values: list[int]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for item_id, value in enumerate(values):
            output.write(f"{item_id} {value}\n")


def _write_rows(path: Path, rows: list[list[int]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(" ".join(map(str, row)) + "\n")


def preprocessing_is_complete(dataset_dir: Path) -> bool:
    dense_dir = dataset_dir / "DenseTruss"
    return all(
        (dense_dir / filename).is_file()
        and (dense_dir / filename).stat().st_size > 0
        for filename in PREPROCESSED_FILES.values()
    )


def ensure_preprocessed(
    dataset_dir: Path,
    edge_to_vertices: list[list[int]],
    vertex_to_edges: list[list[int]],
    force: bool = False,
) -> bool:
    """Generate all DenseTruss inputs when missing; return whether work ran."""
    if not force and preprocessing_is_complete(dataset_dir):
        return False

    dense_dir = dataset_dir / "DenseTruss"
    dense_dir.mkdir(exist_ok=True)
    for filename in (*PREPROCESSED_FILES.values(), "H2V2H.txt"):
        path = dense_dir / filename
        if path.exists():
            path.unlink()

    _run_support_counter(dataset_dir, edge_to_vertices, vertex_to_edges)
    edge_count = len(edge_to_vertices)
    adjacency = read_int_rows(
        dense_dir / PREPROCESSED_FILES["adjacency"], edge_count
    )
    support = read_indexed_values(
        dense_dir / PREPROCESSED_FILES["support"], edge_count
    )
    trussness, support_delete = decompose_dense_truss(
        edge_to_vertices,
        vertex_to_edges,
        adjacency,
        support,
    )
    _write_indexed_values(
        dense_dir / PREPROCESSED_FILES["trussness"], trussness
    )
    _write_rows(
        dense_dir / PREPROCESSED_FILES["support_delete"], support_delete
    )
    return True
