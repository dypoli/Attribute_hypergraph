from __future__ import annotations

from collections import deque
from pathlib import Path
import subprocess



def Hyper_truss_decomp(DATA_DIR, k_value) -> None:
    base_dir = Path(__file__).resolve().parent
    exe_path = base_dir / "Decomposition" / "HTD-ADV.exe"
    input_path = str(base_dir / DATA_DIR) + "/"

    subprocess.run(
        [str(exe_path), input_path, str(k_value)],
        check=True,
        cwd=base_dir,
    )


def Hyper_truss_decomp_basic(DATA_DIR, k_value) -> None:
    base_dir = Path(__file__).resolve().parent
    exe_path = base_dir / "Decomposition" / "HTD-BS.exe"
    input_path = str(base_dir / DATA_DIR) + "/"

    subprocess.run(
        [str(exe_path), input_path, str(k_value)],
        check=True,
        cwd=base_dir,
    )
    
    

def ReadAdjacentList(adjacent_path: str | Path | None = None) -> list[list[int]]:
    """
    Read the hyperedge adjacency list from Adjacent.txt.

    The file is deleted after it has been read successfully.
    """
    base_dir = Path(__file__).resolve().parent
    path = Path(adjacent_path) if adjacent_path is not None else Path("data/dblp-ca/Adjacent.txt")
    if not path.is_absolute():
        path = (base_dir / path).resolve()

    adjacent_list: list[list[int]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                adjacent_list.append([])
                continue

            try:
                adjacent_list.append([int(value) for value in stripped.split()])
            except ValueError as exc:
                raise ValueError(f"Malformed Adjacent line {line_no}: {line!r}") from exc

    path.unlink()
    return adjacent_list


def FindConnectedVertexAndHyperedgeMasks(
    query_vertex: int,
    hyperedge_to_vertices: list[list[int]],
    vertex_to_hyperedges: list[list[int]],
    hyperedge_to_hyperedges: list[list[int]] | None = None,
) -> tuple[list[int], list[int]]:
    """
    Return two 0/1 masks:
    - connected_vertices[v] == 1 if vertex v is connected to query_vertex
    - connected_hyperedges[e] == 1 if hyperedge e is connected to query_vertex

    Connectivity follows the alternating path:
    vertex -> hyperedge -> vertex -> hyperedge -> ...
    """
    num_vertices = len(vertex_to_hyperedges)
    num_hyperedges = len(hyperedge_to_vertices)

    if query_vertex < 0 or query_vertex >= num_vertices:
        raise IndexError(f"query_vertex {query_vertex} is out of range [0, {num_vertices})")

    connected_vertices = [0] * num_vertices
    connected_hyperedges = [0] * num_hyperedges
    queue: deque[int] = deque()

    connected_vertices[query_vertex] = 1

    for hyperedge_id in vertex_to_hyperedges[query_vertex]:
        if hyperedge_id < 0 or hyperedge_id >= num_hyperedges:
            raise IndexError(
                f"Hyperedge id {hyperedge_id} from vertex {query_vertex} is out of range [0, {num_hyperedges})"
            )
        if not connected_hyperedges[hyperedge_id]:
            connected_hyperedges[hyperedge_id] = 1
            queue.append(hyperedge_id)

    while queue:
        hyperedge_id = queue.popleft()

        for vertex_id in hyperedge_to_vertices[hyperedge_id]:
            if vertex_id < 0 or vertex_id >= num_vertices:
                raise IndexError(
                    f"Vertex id {vertex_id} from hyperedge {hyperedge_id} is out of range [0, {num_vertices})"
                )

            if not connected_vertices[vertex_id]:
                connected_vertices[vertex_id] = 1
                for next_hyperedge_id in vertex_to_hyperedges[vertex_id]:
                    if next_hyperedge_id < 0 or next_hyperedge_id >= num_hyperedges:
                        raise IndexError(
                            f"Hyperedge id {next_hyperedge_id} from vertex {vertex_id} is out of range [0, {num_hyperedges})"
                        )
                    if not connected_hyperedges[next_hyperedge_id]:
                        connected_hyperedges[next_hyperedge_id] = 1
                        queue.append(next_hyperedge_id)

        if hyperedge_to_hyperedges is not None:
            for next_hyperedge_id in hyperedge_to_hyperedges[hyperedge_id]:
                if next_hyperedge_id < 0 or next_hyperedge_id >= num_hyperedges:
                    raise IndexError(
                        f"Adjacent hyperedge id {next_hyperedge_id} from hyperedge {hyperedge_id} is out of range [0, {num_hyperedges})"
                    )
                if not connected_hyperedges[next_hyperedge_id]:
                    connected_hyperedges[next_hyperedge_id] = 1
                    queue.append(next_hyperedge_id)

    return connected_vertices, connected_hyperedges


def ReadTrussness(trussness_path: str | Path | None = None) -> dict[int, int]:
    """
    Read data/dblp-ca/Trussness.txt and return a dict:
    {item_id: trussness_value}
    """
    base_dir = Path(__file__).resolve().parent
    path = Path(trussness_path) if trussness_path is not None else Path("data/dblp-ca/Trussness.txt")
    if not path.is_absolute():
        path = (base_dir / path).resolve()

    trussness: dict[int, int] = {}
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            parts = stripped.split()
            if len(parts) < 2:
                raise ValueError(f"Malformed Trussness line {line_no}: {line!r}")

            item_id = int(parts[0])
            trussness_value = int(parts[1])
            trussness[item_id] = trussness_value

    return trussness


def ReadSupport(trussness_path: str | Path | None = None) -> dict[int, int]:
    """
    Read data/dblp-ca/Support.txt and return a dict:
    {item_id: support_value}
    """
    base_dir = Path(__file__).resolve().parent
    path = Path(trussness_path) if trussness_path is not None else Path("data/dblp-ca/Support.txt")
    if not path.is_absolute():
        path = (base_dir / path).resolve()

    trussness: dict[int, int] = {}
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            parts = stripped.split()
            if len(parts) < 2:
                raise ValueError(f"Malformed Trussness line {line_no}: {line!r}")

            item_id = int(parts[0])
            trussness_value = int(parts[1])
            trussness[item_id] = trussness_value

    return trussness


