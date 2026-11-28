from __future__ import annotations

# Local Advanced-3 search helper copied from ExactAlgorithm/Function_Basic.py.

from calendar import c
from array import array
from collections import deque
import math
from pathlib import Path
import subprocess
from bisect import bisect_left
from typing import Any
import numpy as np
if __package__:
    from . import data_io as rd
else:
    import data_io as rd

MAX_INT_VALUE= float('inf')

Test_arguments = 0

def Copy_Graph_info(Graph_info):
    V=len(Graph_info["selected_vertex"])
    return {
        "selected_hyperedge": Graph_info["selected_hyperedge"].copy(),
        "selected_vertex":[],
        "hyperedge_adj": Graph_info["hyperedge_adj"],
        "hyperedge_sup": Graph_info["hyperedge_sup"].copy(),
        "origin_trussness":Graph_info["origin_trussness"],
        "Support_delete_num":Graph_info["Support_delete_num"],
    }
    

    
def Community_Info_Copy(Community_info):
    return {
        "selected_hyperedge": Community_info["selected_hyperedge"].copy(),
        "selected_vertex":[],
        "hyperedge_adj": Community_info["hyperedge_adj"],
        "hyperedge_sup": Community_info["hyperedge_sup"].copy(),
        "vertex_removal":Community_info["vertex_removal"].copy(),
    }
    

def Community_Info_Copy_Adv(Community_info):
    return {
        "selected_hyperedge": Community_info["selected_hyperedge"].copy(),
        "selected_vertex":[],
        "hyperedge_adj": Community_info["hyperedge_adj"],
        "hyperedge_sup": Community_info["hyperedge_sup"].copy(),
        "hyperedge_sup_lower_bound": Community_info["hyperedge_sup_lower_bound"].copy(),
        "vertex_removal":Community_info["vertex_removal"].copy(),
    }


def Community_Info_Copy_Adv_2(Community_info):
    """Copy all branch-local state used by the incremental-loss search."""
    result = Community_Info_Copy_Adv(Community_info)
    if "hyperedge_adj_reverse" in Community_info:
        # The adjacency and reverse-index tables are immutable and can be
        # shared by all recursive branches without copying their rows.
        result["hyperedge_adj_reverse"] = Community_info["hyperedge_adj_reverse"]
    result.update({
        "adv2_initial_selected": Community_info["adv2_initial_selected"],
        "adv2_initial_support": Community_info["adv2_initial_support"],
        "adv2_exact_loss": Community_info["adv2_exact_loss"].copy(),
        "adv2_removed_order": Community_info["adv2_removed_order"].copy(),
        "adv2_next_removal_order": Community_info["adv2_next_removal_order"],
        "adv2_pending_removed": {
            edge: pending.copy()
            for edge, pending in Community_info["adv2_pending_removed"].items()
        },
    })
    return result


def Community_Info_Copy_Adv_3(Community_info):
    """Copy branch-local Adv-3 state with copy-on-write bitmap rows."""
    result = Community_Info_Copy_Adv(Community_info)
    result.update({
        "adv2_initial_selected": Community_info["adv2_initial_selected"],
        "adv2_initial_support": Community_info["adv2_initial_support"],
        "adv2_exact_loss": Community_info["adv2_exact_loss"].copy(),
        "adv2_removed_order": Community_info["adv2_removed_order"].copy(),
        "adv2_next_removal_order": Community_info["adv2_next_removal_order"],
        # Bitmap rows are immutable until an exact calculation touches them.
        # Copy only the outer list here; the touched row is copied lazily.
        "hyperedge_pending": Community_info["hyperedge_pending"].copy(),
        "adv3_dirty_positions": [
            None if positions is None else positions.copy()
            for positions in Community_info.get(
                "adv3_dirty_positions",
                [None] * len(Community_info["selected_hyperedge"]),
            )
        ],
    })
    return result


def Initialize_Hyperedge_Pending(hyperedge_adj):
    """Create one empty, lazily allocated bitmap for every hyperedge."""
    return [bytearray() for _ in hyperedge_adj]


def Initialize_Adv3_Dirty_Positions(hyperedge_adj):
    """Create lazy per-hyperedge lists of bitmap positions awaiting settlement."""
    return [None] * len(hyperedge_adj)
    


def Copy_query_info(query_info):
    return {
        "query_vertex": query_info["query_vertex"],
        "query_hyperedges_set": query_info["query_hyperedges_set"].copy(),
    }

def Hyper_truss_decomp(DATA_DIR, k_value) -> None:
    algorithm_dir = Path(__file__).resolve().parent
    exe_path = algorithm_dir / "native" / "HTD-ADV.exe"
    input_path = str(rd.resolve_dataset_dir(DATA_DIR)) + "/"

    subprocess.run(
        [str(exe_path), input_path, str(k_value)],
        check=True,
        cwd=algorithm_dir,
    )


def Hyper_truss_decomp_basic(DATA_DIR, k_value) -> None:
    algorithm_dir = Path(__file__).resolve().parent
    exe_path = algorithm_dir / "native" / "HTD-BS.exe"
    input_path = str(rd.resolve_dataset_dir(DATA_DIR)) + "/"

    subprocess.run(
        [str(exe_path), input_path, str(k_value)],
        check=True,
        cwd=algorithm_dir,
    )
    
def Support_count(DATA_DIR) -> None:
    algorithm_dir = Path(__file__).resolve().parent
    exe_path = algorithm_dir / "native" / "Dense_Support_count.exe"
    input_path = str(rd.resolve_dataset_dir(DATA_DIR)) + "/"

    subprocess.run(
        [str(exe_path), input_path],
        check=True,
        cwd=algorithm_dir,
    )
   

def ReadAdjacentList(adjacent_path: str | Path | None = None) -> list[list[int]]:
    """
    Read the hyperedge adjacency list from Adjacent.txt.

    The file is deleted after it has been read successfully.
    """
    base_dir = Path(__file__).resolve().parent.parent
    
    path = Path(adjacent_path) if adjacent_path is not None else rd.DEFAULT_DATASET_DIR / "DenseTruss" / "Adjacent.txt"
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

def ReadAdjacentList_without_delete(adjacent_path: str | Path | None = None) -> list[list[int]]:
    """
    Read the hyperedge adjacency list from Adjacent.txt.

    The file is deleted after it has been read successfully.
    """
    base_dir = Path(__file__).resolve().parent.parent
    path = Path(adjacent_path) if adjacent_path is not None else rd.DEFAULT_DATASET_DIR / "DenseTruss" / "Adjacent.txt"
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

    #path.unlink()
    return adjacent_list

def find_connected_hyperedges(
    query_vertex: int,
    data: dict[str, Any],
    Community_info: dict[str, Any],
) -> list[int]:
    """
    Find all valid hyperedges that belong to the connected component
    containing the hyperedges incident to the given query vertex.

    Args:
        query_vertex:
            The query vertex.

        hyperedge_to_vertices:
            hyperedge_to_vertices[e] contains the vertices in hyperedge e.

        vertex_to_hyperedges:
            vertex_to_hyperedges[v] contains the hyperedges incident to vertex v.

        hyperedge_adj:
            hyperedge_adj[e] contains the neighboring hyperedges of hyperedge e.

        selected_hyperedge:
            selected_hyperedge[e] == 1 indicates hyperedge e is valid.

    Returns:
        connected_hyperedges:
            A binary list where connected_hyperedges[e] == 1 if hyperedge e
            is valid and belongs to the connected component containing the
            query vertex; otherwise 0.
    """
    
    hyperedge_to_vertices=data["hyperedge_to_vertices"]
    vertex_to_hyperedges=data["vertex_to_hyperedges"]
    hyperedge_adj=Community_info["hyperedge_adj"]
    selected_hyperedge=Community_info["selected_hyperedge"]
    
    num_hyperedges = len(hyperedge_to_vertices)
    connected_hyperedges = [0] * num_hyperedges

    if query_vertex < 0 or query_vertex >= len(vertex_to_hyperedges):
        return connected_hyperedges

    queue = deque()

    # Initialize the BFS with all valid hyperedges containing the query vertex.
    for hyperedge_id in vertex_to_hyperedges[query_vertex]:
        if (
            0 <= hyperedge_id < num_hyperedges
            and selected_hyperedge[hyperedge_id] == 1
            and connected_hyperedges[hyperedge_id] == 0
        ):
            connected_hyperedges[hyperedge_id] = 1
            queue.append(hyperedge_id)

    # Traverse the connected component using BFS.
    while queue:
        current_hyperedge = queue.popleft()

        for neighbor_hyperedge in hyperedge_adj[current_hyperedge]:
            if not (0 <= neighbor_hyperedge < num_hyperedges):
                continue

            # Skip invalid hyperedges.
            if selected_hyperedge[neighbor_hyperedge] != 1:
                continue

            # Visit each valid hyperedge only once.
            if connected_hyperedges[neighbor_hyperedge] == 0:
                connected_hyperedges[neighbor_hyperedge] = 1
                queue.append(neighbor_hyperedge)

    for hyperedge_id, is_connected in enumerate(connected_hyperedges):
        if is_connected != 1 and selected_hyperedge[hyperedge_id] == 1:
            selected_hyperedge[hyperedge_id] = 0
            
    
    return connected_hyperedges

def Remove_hyperedge_of_removed_vertex(
    removed_vertex: int,
    data,
    Community_info,
) -> list[int]:
    """
    Find all vertices contained in at least one selected hyperedge.

    Args:
        removed_vertex: The vertex that has been removed.
        selected_hyperedge:
            selected_hyperedge[e] == 1 indicates that hyperedge e is selected.

        hyperedge_to_vertices:
            hyperedge_to_vertices[e] contains the vertices in hyperedge e.

    Returns:
        connected_vertex:
            A binary list where connected_vertex[v] == 1 if vertex v belongs
            to at least one selected hyperedge; otherwise 0.
    """


    selected_hyperedge=Community_info["selected_hyperedge"]
    
    removed_hyperedges=[]
    for hyperedge_id in data["vertex_to_hyperedges"][removed_vertex]:
        if selected_hyperedge[hyperedge_id] == 1:
            removed_hyperedges.append(hyperedge_id)

    return removed_hyperedges


def Remove_hyperedge_of_removed_vertex_v2(
    removed_vertex: int,
    data,
    Graph_info,
):
    """
    Find all vertices contained in at least one selected hyperedge.

    Args:
        removed_vertex: The vertex that has been removed.
        selected_hyperedge:
            selected_hyperedge[e] == 1 indicates that hyperedge e is selected.

        hyperedge_to_vertices:
            hyperedge_to_vertices[e] contains the vertices in hyperedge e.

    Returns:
        connected_vertex:
            A binary list where connected_vertex[v] == 1 if vertex v belongs
            to at least one selected hyperedge; otherwise 0.
    """


    selected_hyperedge=Graph_info["selected_hyperedge"]
    origin_trussness=Graph_info["origin_trussness"]
    
    min_k=0
    removed_hyperedges=[]
    for hyperedge_id in data["vertex_to_hyperedges"][removed_vertex]:
        if selected_hyperedge[hyperedge_id] == 1:
            removed_hyperedges.append(hyperedge_id)
            if origin_trussness[hyperedge_id]>min_k:
                min_k=origin_trussness[hyperedge_id]

    return [min_k,removed_hyperedges]


def find_connected_vertex(
    V,
    data,
    Community_info,
) -> list[int]:
    """
    Find all vertices contained in at least one selected hyperedge.

    Args:
        selected_hyperedge:
            selected_hyperedge[e] == 1 indicates that hyperedge e is selected.

        hyperedge_to_vertices:
            hyperedge_to_vertices[e] contains the vertices in hyperedge e.

    Returns:
        connected_vertex:
            A binary list where connected_vertex[v] == 1 if vertex v belongs
            to at least one selected hyperedge; otherwise 0.
    """

    hyperedge_to_vertices=data["hyperedge_to_vertices"]
    selected_hyperedge=Community_info["selected_hyperedge"]
    selected_vertex=Community_info["selected_vertex"]
    
    connected_vertex = [0] * (V)

    # Mark every vertex contained in a selected hyperedge.
    for hyperedge_id, vertices in enumerate(hyperedge_to_vertices):
        if (
            hyperedge_id < len(selected_hyperedge)
            and selected_hyperedge[hyperedge_id] == 1
        ):
            for vertex_id in vertices:
                connected_vertex[vertex_id] = 1

    selected_vertex[:] = connected_vertex  # Update the selected_vertex in Community_info
            
    return connected_vertex



def _as_feature_row(row: Any) -> list[float]:
    if isinstance(row, (str, bytes)):
        raise TypeError("Feature rows must not be strings or bytes")

    try:
        iterator = iter(row)
    except TypeError:
        return [float(row)]

    return [float(value) for value in iterator]


def write_vertex_trussness(
    vertex_to_hyperedges,
    hyperedge_trussness,
    output_path: str | Path,
) -> Path:
    """Write each vertex's maximum incident-hyperedge trussness."""
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as output:
        for vertex_id, incident_hyperedges in enumerate(vertex_to_hyperedges):
            for hyperedge_id in incident_hyperedges:
                if not 0 <= hyperedge_id < len(hyperedge_trussness):
                    raise IndexError(
                        f"Hyperedge id {hyperedge_id} from vertex {vertex_id} "
                        f"is out of range [0, {len(hyperedge_trussness)})"
                    )
            value = max(
                (hyperedge_trussness[hyperedge_id] for hyperedge_id in incident_hyperedges),
                default=0,
            )
            output.write(f"{vertex_id} {value}\n")

    return output_path


def build_vertex_features_from_loaded_attributes(
    vertex_features,
    hyperedge_features,
    vertex_to_hyperedges,
) -> list[list[list[float]]]:
    """
    Combine attributes already loaded from VertexAttribute.npz and
    HyperedgeAttribute.npz into two feature vectors for each vertex:

    [
        vertex_feature,
        average_incident_hyperedge_feature,
    ]

    Hyperedge attributes are never derived from vertex attributes here. Because
    a vertex can belong to several hyperedges, its second vector is the average
    of the loaded attributes of its incident hyperedges. If it has no incident
    hyperedges, that vector is filled with zeros.
    """
    vertex_rows = [_as_feature_row(row) for row in vertex_features]
    hyperedge_rows = [_as_feature_row(row) for row in hyperedge_features]

    if len(vertex_rows) != len(vertex_to_hyperedges):
        raise ValueError(
            f"Vertex feature count mismatch: "
            f"{len(vertex_rows)} vs {len(vertex_to_hyperedges)}"
        )

    if hyperedge_rows:
        hyperedge_dim = len(hyperedge_rows[0])
    else:
        hyperedge_dim = 0

    separated_features: list[list[list[float]]] = []

    for vertex_id, incident_hyperedges in enumerate(vertex_to_hyperedges):
        if hyperedge_dim == 0:
            avg_hyperedge_feature: list[float] = []
        else:
            sums = [0.0] * hyperedge_dim
            count = 0

            for hyperedge_id in incident_hyperedges:
                if hyperedge_id < 0 or hyperedge_id >= len(hyperedge_rows):
                    raise IndexError(
                        f"Hyperedge id {hyperedge_id} from vertex {vertex_id} "
                        f"is out of range [0, {len(hyperedge_rows)})"
                    )

                row = hyperedge_rows[hyperedge_id]

                for index, value in enumerate(row):
                    sums[index] += value

                count += 1

            if count == 0:
                avg_hyperedge_feature = [0.0] * hyperedge_dim
            else:
                avg_hyperedge_feature = [
                    value / count for value in sums
                ]

        separated_features.append(
            [
                vertex_rows[vertex_id],
                avg_hyperedge_feature,
            ]
        )

    return separated_features


# Compatibility for code that still uses the earlier function name.
build_vertex_features_with_incident_hyperedge_average = (
    build_vertex_features_from_loaded_attributes
)

def _cosine_similarity(vector_a, vector_b) -> float:
    """Compute cosine similarity for two numeric vectors."""
    row_a = _as_feature_row(vector_a)
    row_b = _as_feature_row(vector_b)

    if len(row_a) != len(row_b):
        raise ValueError(f"Vector length mismatch: {len(row_a)} vs {len(row_b)}")

    dot_product = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for value_a, value_b in zip(row_a, row_b):
        dot_product += value_a * value_b
        norm_a += value_a * value_a
        norm_b += value_b * value_b

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot_product / (math.sqrt(norm_a) * math.sqrt(norm_b))


def compute_vertex_similarity_list(
    vertex_combined_features,
    alpha: float,
    query_vertex: int,
) -> list[float]:
    """
    Return the similarity between every vertex x and query_vertex.

    Expected structure:
    vertex_combined_features[x] = [vertex_feature_vector, hyperedge_feature_vector]
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    if query_vertex < 0 or query_vertex >= len(vertex_combined_features):
        raise IndexError(
            f"query_vertex {query_vertex} is out of range [0, {len(vertex_combined_features)})"
        )

    query_item = vertex_combined_features[query_vertex]
    if len(query_item) < 2:
        raise ValueError("vertex_combined_features[query_vertex] must contain two feature vectors")

    query_vertex_feature = query_item[0]
    query_hyperedge_feature = query_item[1]

    similarity_list: list[float] = []
    for vertex_id, item in enumerate(vertex_combined_features):
        if len(item) < 2:
            raise ValueError(f"vertex_combined_features[{vertex_id}] must contain two feature vectors")

        vertex_feature = item[0]
        hyperedge_feature = item[1]

        similarity = (
            alpha * _cosine_similarity(vertex_feature, query_vertex_feature)
            + (1.0 - alpha) * _cosine_similarity(hyperedge_feature, query_hyperedge_feature)
        )
    
        
        similarity_list.append(similarity)

    return similarity_list


def compute_vertex_distance_list(
    vertex_combined_features,
    alpha: float,
    query_vertex: int,
) -> list[float]:
    """
    Return the weighted Euclidean distance from every vertex to query_vertex.

    Expected structure:
    vertex_combined_features[x] = [vertex_feature_vector, hyperedge_feature_vector]

    distance[x] =
        alpha * dist(vertex_feature[x], vertex_feature[query_vertex])
        + (1 - alpha)
        * dist(hyperedge_feature[x], hyperedge_feature[query_vertex])
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    if query_vertex < 0 or query_vertex >= len(vertex_combined_features):
        raise IndexError(
            f"query_vertex {query_vertex} is out of range "
            f"[0, {len(vertex_combined_features)})"
        )

    query_item = vertex_combined_features[query_vertex]
    if len(query_item) < 2:
        raise ValueError(
            "vertex_combined_features[query_vertex] must contain two feature vectors"
        )

    query_vertex_feature = _as_feature_row(query_item[0])
    query_hyperedge_feature = _as_feature_row(query_item[1])

    distance_list: list[float] = []
    for vertex_id, item in enumerate(vertex_combined_features):
        if len(item) < 2:
            raise ValueError(
                f"vertex_combined_features[{vertex_id}] must contain two feature vectors"
            )

        vertex_feature = _as_feature_row(item[0])
        hyperedge_feature = _as_feature_row(item[1])

        if len(vertex_feature) != len(query_vertex_feature):
            raise ValueError(
                "Vertex feature length mismatch: "
                f"{len(vertex_feature)} vs {len(query_vertex_feature)}"
            )
        if len(hyperedge_feature) != len(query_hyperedge_feature):
            raise ValueError(
                "Hyperedge feature length mismatch: "
                f"{len(hyperedge_feature)} vs {len(query_hyperedge_feature)}"
            )

        distance = (
            alpha * math.dist(vertex_feature, query_vertex_feature)
            + (1.0 - alpha)
            * math.dist(hyperedge_feature, query_hyperedge_feature)
        )
        distance_list.append(distance)

    return distance_list



def compute_deg_normalized_vertex_distance_list(
    vertex_combined_features,
    alpha: float,
    query_vertex: int,
    block_size: int = 1024,
) -> list[float]:
    """Compute DEG-style weighted distances normalized by dataset diameters."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if query_vertex < 0 or query_vertex >= len(vertex_combined_features):
        raise IndexError(
            f"query_vertex {query_vertex} is out of range "
            f"[0, {len(vertex_combined_features)})"
        )

    vertex_rows = []
    hyperedge_rows = []
    for vertex_id, item in enumerate(vertex_combined_features):
        if len(item) < 2:
            raise ValueError(
                f"vertex_combined_features[{vertex_id}] must contain two feature vectors"
            )
        vertex_rows.append(np.atleast_1d(np.asarray(item[0], dtype=np.float64)))
        hyperedge_rows.append(np.atleast_1d(np.asarray(item[1], dtype=np.float64)))

    try:
        vertex_matrix = np.stack(vertex_rows)
        hyperedge_matrix = np.stack(hyperedge_rows)
    except ValueError as exc:
        raise ValueError("Feature vector lengths must be uniform") from exc

    if not np.isfinite(vertex_matrix).all() or not np.isfinite(hyperedge_matrix).all():
        raise ValueError("Feature vectors must contain only finite values")

    def maximum_pairwise_distance(feature_matrix: np.ndarray) -> float:
        """Return the exact maximum distance without materializing an N x N matrix."""
        item_count = feature_matrix.shape[0]
        if item_count < 2 or feature_matrix.shape[1] == 0:
            return 0.0

        maximum_squared_distance = 0.0
        for row_start in range(0, item_count, block_size):
            row_block = feature_matrix[row_start : row_start + block_size]
            row_squared_norms = np.einsum("ij,ij->i", row_block, row_block)

            for column_start in range(row_start, item_count, block_size):
                column_block = feature_matrix[
                    column_start : column_start + block_size
                ]
                column_squared_norms = np.einsum(
                    "ij,ij->i", column_block, column_block
                )
                squared_distances = (
                    row_squared_norms[:, None]
                    + column_squared_norms[None, :]
                    - 2.0 * row_block @ column_block.T
                )
                np.maximum(squared_distances, 0.0, out=squared_distances)
                maximum_squared_distance = max(
                    maximum_squared_distance,
                    float(np.max(squared_distances)),
                )

        return float(np.sqrt(maximum_squared_distance))

    vertex_max_distance = maximum_pairwise_distance(vertex_matrix)
    hyperedge_max_distance = maximum_pairwise_distance(hyperedge_matrix)

    vertex_distances = np.linalg.norm(
        vertex_matrix - vertex_matrix[query_vertex], axis=1
    )
    hyperedge_distances = np.linalg.norm(
        hyperedge_matrix - hyperedge_matrix[query_vertex], axis=1
    )

    if vertex_max_distance > 0.0:
        vertex_distances /= vertex_max_distance
    else:
        vertex_distances.fill(0.0)

    if hyperedge_max_distance > 0.0:
        hyperedge_distances /= hyperedge_max_distance
    else:
        hyperedge_distances.fill(0.0)

    return (
        alpha * vertex_distances + (1.0 - alpha) * hyperedge_distances
    ).tolist()





def ComputeGraphSimilarity(data, query_info, Community_info)->float:
    similarity_list=data["similarity_list"]
    V=len(data["vertex_to_hyperedges"])
    connected_vertex=find_connected_vertex(V, data, Community_info,)
    average_similarity=0.0
    num_connected_vertices=0.0
    
    for(vertex_id, is_connected) in enumerate(connected_vertex):
        if is_connected == 1 and vertex_id != query_info["query_vertex"]:
            average_similarity+=similarity_list[vertex_id]
            num_connected_vertices+=1

    if num_connected_vertices > 0:
        average_similarity /= num_connected_vertices

    return average_similarity

def ComputeGraphDistance(data, query_info, Community_info)->float:
    distance_list=data["distance_list"]
    V=len(data["vertex_to_hyperedges"])
    connected_vertex=find_connected_vertex(V, data, Community_info,)
    average_distance=0.0
    num_connected_vertices=0.0
    
    for(vertex_id, is_connected) in enumerate(connected_vertex):
        if is_connected == 1 and vertex_id != query_info["query_vertex"]:
            average_distance+=distance_list[vertex_id]
            num_connected_vertices+=1

    if num_connected_vertices > 0:
        average_distance /= num_connected_vertices

    if average_distance == 0.0 and num_connected_vertices == 0:
        return None
    return average_distance

def load_hyperedge2node2hyperedge(input_path):
    
    
    
    base_dir = Path(__file__).resolve().parent.parent
    path = Path(input_path) if input_path is not None else rd.DEFAULT_DATASET_DIR / "DenseTruss" / "H2V2H.txt"
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    filename = path
    try:
        with open(filename, "r") as fin:
            hyperedge2node2hyperedge = []

            for line in fin:
                line = line.strip()

                hyperedge = []

                for part in line.split("|"):
                    part = part.strip()

                    if part == "":
                        vertex = []
                    else:
                        vertex = list(map(int, part.split()))

                    hyperedge.append(vertex)

                hyperedge2node2hyperedge.append(hyperedge)

        return hyperedge2node2hyperedge

    except FileNotFoundError:
        return None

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


from collections import deque



def ReadTrussness(trussness_path: str | Path | None = None) -> list[int]:
    """
    Read Trussness.txt and return a list:
    trussness[item_id] = trussness_value
    """
    base_dir = Path(__file__).resolve().parent
    path = Path(trussness_path) if trussness_path is not None else rd.DEFAULT_DATASET_DIR / "DenseTruss" / "Dense_Trussness.txt"
    if not path.is_absolute():
        path = (base_dir / path).resolve()

    trussness = []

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

            if item_id != len(trussness):
                raise ValueError(
                    f"Expected item_id {len(trussness)}, got {item_id} at line {line_no}"
                )

            trussness.append(trussness_value)

    return trussness



def ReadSupport_without_delete(support_path: str | Path | None = None) -> list[int]:
    """
    Read Support.txt and return a list:
    support[item_id] = support_value
    """
    base_dir = Path(__file__).resolve().parent.parent
    path = Path(support_path) if support_path is not None else rd.DEFAULT_DATASET_DIR / "DenseTruss" / "Dense_Support.txt"
    if not path.is_absolute():
        path = (base_dir / path).resolve()

    support = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            parts = stripped.split()
            if len(parts) < 2:
                raise ValueError(f"Malformed Support line {line_no}: {line!r}")

            item_id = int(parts[0])
            support_value = int(parts[1])

            if item_id != len(support):
                raise ValueError(
                    f"Expected item_id {len(support)}, got {item_id} at line {line_no}"
                )

            support.append(support_value)

    # 删除文件
    #path.unlink()

    return support

def ReadSupport(support_path: str | Path | None = None) -> list[int]:
    """
    Read Support.txt and return a list:
    support[item_id] = support_value
    """
    base_dir = Path(__file__).resolve().parent.parent
    path = Path(support_path) if support_path is not None else rd.DEFAULT_DATASET_DIR / "DenseTruss" / "Dense_Support.txt"
    if not path.is_absolute():
        path = (base_dir / path).resolve()

    support = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            parts = stripped.split()
            if len(parts) < 2:
                raise ValueError(f"Malformed Support line {line_no}: {line!r}")

            item_id = int(parts[0])
            support_value = int(parts[1])

            if item_id != len(support):
                raise ValueError(
                    f"Expected item_id {len(support)}, got {item_id} at line {line_no}"
                )

            support.append(support_value)

    # 删除文件
    #path.unlink()

    return support


def build_support_list(hyperedge_sup):
    if not hyperedge_sup:
        return []
    # 找到最大 support
    max_support = max(hyperedge_sup)

    # 初始化，每个位置都是一个 set
    support_list = [set() for _ in range(max_support + 1)]

    # 填充
    for hyperedge, support in enumerate(hyperedge_sup):
        support_list[support].add(hyperedge)

    return support_list




def set_to_queue(s):
    return deque(s)

def convert_to_set(hyperedge_adj):
    return [set(adj) for adj in hyperedge_adj]


def binary_contains(sorted_list, x):
    pos = bisect_left(sorted_list, x)
    return pos < len(sorted_list) and sorted_list[pos] == x





def peeling_dense_truss(
    state, 
    k_value,
)-> tuple[list[int], list[int]]:
    hyperedge_sup = state["hyperedge_sup"]
    hyperedge_sup_copy = state["hyperedge_sup_copy"]
    support_list = state["support_list"]
    hyperedge_adj = state["hyperedge_adj"]
    hyperedge2node2hyperedge = state["hyperedge2node2hyperedge"]
    hyperedge_to_vertices = state["hyperedge_to_vertices"]
    vertex_to_hyperedges = state["vertex_to_hyperedges"]

    k = 3
    E = len(hyperedge_adj)

    
    hyperedge_signal_firstlevel = [-1] * E
    hyperedge_signal_secondlevel = [-1] * E
        
    trussness = [-1] * E

    for i in range(0,E):
        if hyperedge_sup[i] <= 0:
            trussness[i] = 0
            hyperedge_sup[i] = -1

    end_loop = len(support_list[0])

    while end_loop < E:
        if k >= k_value:
            break

        current_hyperedges = set_to_queue(support_list[k - 2])
        adjust_list = set()
        
        

        while len(current_hyperedges) != 0:
            hyperedge_1 = current_hyperedges.popleft()

            hyperedge_sup[hyperedge_1] = -1
            trussness[hyperedge_1] = k
            adjust_list.add(hyperedge_1)

            adj1 = hyperedge_adj[hyperedge_1]

            for index_12, hyperedge_2 in enumerate(adj1):
                if hyperedge_sup[hyperedge_2] == -1:
                    continue
                
                
                
                
                
                p = 0
                t = 0


                while (
                    p < len(hyperedge_to_vertices[hyperedge_1])
                    and t < len(hyperedge_to_vertices[hyperedge_2])
                ):
                    node_1 = hyperedge_to_vertices[hyperedge_1][p]
                    node_2 = hyperedge_to_vertices[hyperedge_2][t]

                    if node_1 == node_2:
                        for node_to_h3, hyperedge_3 in enumerate(vertex_to_hyperedges[node_1]):
                            if hyperedge_3 <= hyperedge_2:
                                continue
                            if hyperedge_sup[hyperedge_3] == -1:
                                continue
                            

                            
                            if (
                                hyperedge_signal_firstlevel[hyperedge_3] == hyperedge_1
                                and hyperedge_signal_secondlevel[hyperedge_3] == hyperedge_2
                            ):
                                continue

                            hyperedge_signal_firstlevel[hyperedge_3] = hyperedge_1
                            hyperedge_signal_secondlevel[hyperedge_3] = hyperedge_2

                            if hyperedge_sup[hyperedge_2] == k - 1:
                                current_hyperedges.append(hyperedge_2)
        
                            if hyperedge_sup[hyperedge_3] == k - 1:
                                current_hyperedges.append(hyperedge_3)
        
                            hyperedge_sup[hyperedge_2] -= 1
                            hyperedge_sup[hyperedge_3] -= 1
                            
        
                            adjust_list.add(hyperedge_2)
                            adjust_list.add(hyperedge_3)
                            


                        p += 1
                        t += 1

                    elif node_1 < node_2:
                        p += 1

                    else:
                        t += 1

        for val in adjust_list:
            if hyperedge_sup[val] <= k - 2:
                support_list[hyperedge_sup_copy[val]].discard(val)
                end_loop += 1
            else:
                support_list[hyperedge_sup_copy[val]].discard(val)
                support_list[hyperedge_sup[val]].add(val)
                hyperedge_sup_copy[val] = hyperedge_sup[val]

        k += 1

    if(k < k_value):
        print(f"Warning: The maximum trussness found is {k-1}, which is less than the specified k_value {k_value}.")
    

    
    return trussness, hyperedge_sup



def extract_selected_hyperedges(trussness,  Community_info):
    selected_hyperedge=Community_info["selected_hyperedge"]
    for idx, flag in enumerate(selected_hyperedge):
        if flag==1 and trussness[idx] == -1:
            selected_hyperedge[idx] = 1
        else:
            selected_hyperedge[idx] = 0

    return  selected_hyperedge


def extract_selected_hyperedges_withK(k_value, trussness,  Graph_info):
    selected_hyperedge=Graph_info["selected_hyperedge"]
    for idx, flag in enumerate(selected_hyperedge):
        if flag==1 and trussness[idx] >=k_value:
            selected_hyperedge[idx] = 1
        else:
            selected_hyperedge[idx] = 0

    return  selected_hyperedge


def Truss_community (origin_trussness):
    max_k=0;
    for hyperedge_id in range(0, len(origin_trussness)):
        if origin_trussness[hyperedge_id]>max_k:
            max_k=origin_trussness[hyperedge_id]
            
    lst = [0] * (max_k+1)
    
    for hyperedge_id in range(0, len(origin_trussness)):
       lst[origin_trussness[hyperedge_id]]=1
       
    return lst


def Get_trussness_value(origin_trussness, selected_hyperedge):
    min_k=-1;
    for hyperedge_id in range(0, len(origin_trussness)):
        if selected_hyperedge[hyperedge_id]==1:
            if min_k==-1:
                min_k=origin_trussness[hyperedge_id]
            elif origin_trussness[hyperedge_id]<min_k:
                min_k=origin_trussness[hyperedge_id]
       
    return min_k

def Graph_Info_recompute(k_value,trussness,Support_delete_num, Graph_info):

    Update_Graph_info = Graph_info
    
    hyperedge_sup_recompute=Update_Graph_info["hyperedge_sup"]
    hyperedge_adj=Update_Graph_info["hyperedge_adj"]
    

    
    for hyperedge_id in range(0, len(hyperedge_sup_recompute)):
        if trussness[hyperedge_id]>=k_value:
            for index, hyperedge_neighbor in enumerate(hyperedge_adj[hyperedge_id]):
                if trussness[hyperedge_neighbor]<k_value:
                    hyperedge_sup_recompute[hyperedge_id]-=Support_delete_num[hyperedge_id][index]
                    
    for hyperedge_id in range(0, len(hyperedge_sup_recompute)):
        if trussness[hyperedge_id]<k_value:
            hyperedge_sup_recompute[hyperedge_id]=-1;
            
    return Update_Graph_info







def maintain_Dense_Trussness_Basic(
    data, 
    k_value,
    query_vertex,
    removed_vertex,
    removed_hyperedge_list,
    Community_info,
)-> list[int]:
    
    selected_hyperedge = Community_info["selected_hyperedge"]
    hyperedge_adj = Community_info["hyperedge_adj"]
    hyperedge_sup = Community_info["hyperedge_sup"]
    hyperedge_to_vertices = data["hyperedge_to_vertices"]
    vertex_to_hyperedges = data["vertex_to_hyperedges"]

        
    for removed_hyperedge in removed_hyperedge_list:
        if removed_hyperedge < 0 or removed_hyperedge >= len(selected_hyperedge):
            raise IndexError(f"removed_hyperedge {removed_hyperedge} is out of range [0, {len(selected_hyperedge)})")
        if selected_hyperedge[removed_hyperedge]!=1:
            raise ValueError(f"removed_hyperedge {removed_hyperedge} is not in the selected hyperedge mask")

    
    k = k_value-1
    
    E = len(hyperedge_adj)
    #removed_hyperedges = [hyperedge_id for hyperedge_id in vertex_to_hyperedges[removed_vertex] if selected_hyperedge_mask[hyperedge_id]==1]

    hyperedge_signal_firstlevel = [-1] * E
    hyperedge_signal_secondlevel = [-1] * E
    current_hyperedges = deque()

    adjust_list = set()
    
    for removed_hyperedge in removed_hyperedge_list:
        current_hyperedges.append(removed_hyperedge)
        adjust_list.add(removed_hyperedge)

    while len(current_hyperedges) != 0:
        hyperedge_1 = current_hyperedges.popleft()
        selected_hyperedge[hyperedge_1] = 0
        hyperedge_sup[hyperedge_1] = -1


        adj1 = hyperedge_adj[hyperedge_1]
        
        for index_12, hyperedge_2 in enumerate(adj1):
            if hyperedge_sup[hyperedge_2] == -1 or selected_hyperedge[hyperedge_2] != 1:
                continue

            p = 0
            t = 0


            while (
                p < len(hyperedge_to_vertices[hyperedge_1])
                and t < len(hyperedge_to_vertices[hyperedge_2])
            ):
                node_1 = hyperedge_to_vertices[hyperedge_1][p]
                node_2 = hyperedge_to_vertices[hyperedge_2][t]

                if node_1 == node_2:
                    for node_to_h3, hyperedge_3 in enumerate(vertex_to_hyperedges[node_1]):
                        if hyperedge_3 <= hyperedge_2 or hyperedge_sup[hyperedge_3] == -1 or selected_hyperedge[hyperedge_3] != 1:
                            continue
                        

                        
                        if (
                            hyperedge_signal_firstlevel[hyperedge_3] == hyperedge_1
                            and hyperedge_signal_secondlevel[hyperedge_3] == hyperedge_2
                        ):
                            continue

                        hyperedge_signal_firstlevel[hyperedge_3] = hyperedge_1
                        hyperedge_signal_secondlevel[hyperedge_3] = hyperedge_2


                            
                        if hyperedge_sup[hyperedge_2] == k - 1  and hyperedge_2 not in adjust_list:
                            current_hyperedges.append(hyperedge_2)
                            if(hyperedge_2==query_vertex ):
                                return None
    
                        if hyperedge_sup[hyperedge_3] == k - 1  and hyperedge_3 not in adjust_list:
                            current_hyperedges.append(hyperedge_3)
                            if(hyperedge_3==query_vertex ):
                                return None
    
                        hyperedge_sup[hyperedge_2] -= 1
                        hyperedge_sup[hyperedge_3] -= 1
                        
    
                    
                    p += 1
                    t += 1

                elif node_1 < node_2:
                    p += 1

                else:
                    t += 1


    
    return hyperedge_sup


def maintain_Dense_Trussness_With_Filter(
    data, 
    k_value,
    query_vertex,
    removed_vertex,
    removed_hyperedge_list,
    Community_info,
)-> list[int]:
    
    selected_hyperedge = Community_info["selected_hyperedge"]
    hyperedge_adj = Community_info["hyperedge_adj"]
    hyperedge_sup = Community_info["hyperedge_sup"]
    hyperedge_to_vertices = data["hyperedge_to_vertices"]
    vertex_to_hyperedges = data["vertex_to_hyperedges"]


    min_rank_vertex_per_hyperedge=data["min_rank_vertex_per_hyperedge"]
        
    for removed_hyperedge in removed_hyperedge_list:
        if removed_hyperedge < 0 or removed_hyperedge >= len(selected_hyperedge):
            raise IndexError(f"removed_hyperedge {removed_hyperedge} is out of range [0, {len(selected_hyperedge)})")
        if selected_hyperedge[removed_hyperedge]!=1:
            raise ValueError(f"removed_hyperedge {removed_hyperedge} is not in the selected hyperedge mask")

    
    k = k_value-1
    
    E = len(hyperedge_adj)
    #removed_hyperedges = [hyperedge_id for hyperedge_id in vertex_to_hyperedges[removed_vertex] if selected_hyperedge_mask[hyperedge_id]==1]

    hyperedge_signal_firstlevel = [-1] * E
    hyperedge_signal_secondlevel = [-1] * E
    current_hyperedges = deque()

    adjust_list = set()
    
    for removed_hyperedge in removed_hyperedge_list:
        current_hyperedges.append(removed_hyperedge)
        adjust_list.add(removed_hyperedge)

    while len(current_hyperedges) != 0:
        hyperedge_1 = current_hyperedges.popleft()
        selected_hyperedge[hyperedge_1] = 0
        hyperedge_sup[hyperedge_1] = -1


        adj1 = hyperedge_adj[hyperedge_1]
        
        for index_12, hyperedge_2 in enumerate(adj1):
            if hyperedge_sup[hyperedge_2] == -1 or selected_hyperedge[hyperedge_2] != 1:
                continue

            p = 0
            t = 0


            while (
                p < len(hyperedge_to_vertices[hyperedge_1])
                and t < len(hyperedge_to_vertices[hyperedge_2])
            ):
                node_1 = hyperedge_to_vertices[hyperedge_1][p]
                node_2 = hyperedge_to_vertices[hyperedge_2][t]

                if node_1 == node_2:
                    for node_to_h3, hyperedge_3 in enumerate(vertex_to_hyperedges[node_1]):
                        if hyperedge_3 <= hyperedge_2 or hyperedge_sup[hyperedge_3] == -1 or selected_hyperedge[hyperedge_3] != 1:
                            continue
                        

                        
                        if (
                            hyperedge_signal_firstlevel[hyperedge_3] == hyperedge_1
                            and hyperedge_signal_secondlevel[hyperedge_3] == hyperedge_2
                        ):
                            continue

                        hyperedge_signal_firstlevel[hyperedge_3] = hyperedge_1
                        hyperedge_signal_secondlevel[hyperedge_3] = hyperedge_2


                            
                        if hyperedge_sup[hyperedge_2] == k - 1  and hyperedge_2 not in adjust_list:
                                current_hyperedges.append(hyperedge_2)
                                if(min_rank_vertex_per_hyperedge[hyperedge_2]!=removed_vertex):
                                    return None

                        if hyperedge_sup[hyperedge_3] == k - 1  and hyperedge_3 not in adjust_list:
                            current_hyperedges.append(hyperedge_3)
                            if(min_rank_vertex_per_hyperedge[hyperedge_3]!=removed_vertex):
                                return None
    
                        hyperedge_sup[hyperedge_2] -= 1
                        hyperedge_sup[hyperedge_3] -= 1
                        
    
                    
                    p += 1
                    t += 1

                elif node_1 < node_2:
                    p += 1

                else:
                    t += 1


    
    return hyperedge_sup



def maintain_Dense_Trussness_Adv(
    data, 
    k_value,
    query_vertex,
    removed_vertex,
    removed_hyperedge_list,
    Community_info,
)-> list[int]:
    
    selected_hyperedge = Community_info["selected_hyperedge"]
    hyperedge_adj = Community_info["hyperedge_adj"]
    hyperedge_sup = Community_info["hyperedge_sup"]
    hyperedge_sup_lower_bound=Community_info["hyperedge_sup_lower_bound"]
    hyperedge_to_vertices = data["hyperedge_to_vertices"]
    vertex_to_hyperedges = data["vertex_to_hyperedges"]
    hyperedge2node2hyperedge = data["hyperedge2node2hyperedge"]
    complex_triangle_num = data["complex_triangle_num"]
    vertex_removal=Community_info["vertex_removal"]

    min_rank_vertex_per_hyperedge=data["min_rank_vertex_per_hyperedge"]
        
    for removed_hyperedge in removed_hyperedge_list:
        if removed_hyperedge < 0 or removed_hyperedge >= len(selected_hyperedge):
            raise IndexError(f"removed_hyperedge {removed_hyperedge} is out of range [0, {len(selected_hyperedge)})")
        if selected_hyperedge[removed_hyperedge]!=1:
            raise ValueError(f"removed_hyperedge {removed_hyperedge} is not in the selected hyperedge mask")

    
    k = k_value-1
    
    E = len(hyperedge_adj)
    #removed_hyperedges = [hyperedge_id for hyperedge_id in vertex_to_hyperedges[removed_vertex] if selected_hyperedge_mask[hyperedge_id]==1]

    hyperedge_signal_firstlevel = [-1] * E
    hyperedge_signal_secondlevel = [-1] * E
    current_hyperedges = deque()

    adjust_list = set()
    
    global Test_arguments
    
    for removed_hyperedge in removed_hyperedge_list:
        current_hyperedges.append(removed_hyperedge)
        adjust_list.add(removed_hyperedge)

    while len(current_hyperedges) != 0:
        hyperedge_1 = current_hyperedges.popleft()
        selected_hyperedge[hyperedge_1] = 0
        hyperedge_sup[hyperedge_1] = -1


        adj1 = hyperedge_adj[hyperedge_1]
        
        
        for vertex in hyperedge_to_vertices[hyperedge_1]:
            vertex_removal[vertex]-=1
        
        for index_12, hyperedge_2 in enumerate(adj1):
            if hyperedge_sup[hyperedge_2] == -1 or selected_hyperedge[hyperedge_2] != 1 or hyperedge_2 in adjust_list:
                continue
            
            remove_num=0
            
            common_vertex=[]

            p = 0
            t = 0


            while (
                p < len(hyperedge_to_vertices[hyperedge_1])
                and t < len(hyperedge_to_vertices[hyperedge_2])
            ):
                node_1 = hyperedge_to_vertices[hyperedge_1][p]
                node_2 = hyperedge_to_vertices[hyperedge_2][t]

                if node_1 == node_2:
                    common_vertex.append(node_1)
                    remove_num+=(vertex_removal[node_1]-1)
                    #remove_num+=complex_triangle_num[hyperedge_1][index_12]
                    
                    p += 1
                    t += 1

                elif node_1 < node_2:
                    p += 1

                else:
                    t += 1


            hyperedge_sup[hyperedge_2]-=(remove_num-complex_triangle_num[hyperedge_1][index_12])
            hyperedge_sup_lower_bound[hyperedge_2]-=remove_num
            
            
            
            '''
            test_support=recompute_support_value(data, hyperedge_2,Community_info,)
            if test_support>hyperedge_sup[hyperedge_2] or test_support<hyperedge_sup_lower_bound[hyperedge_2]:
                
                hyperedge_sup[hyperedge_2]+=(remove_num-complex_triangle_num[hyperedge_1][index_12])
                hyperedge_sup_lower_bound[hyperedge_2]+=remove_num
                
                hyperedge_signal_firstlevel2 = [-1] * E
                hyperedge_signal_secondlevel2 = [-1] * E
                
                triangle_num=0
                for same_vertex in common_vertex:
                    valid_num=0
                    for hyperedge_3 in vertex_to_hyperedges[same_vertex]:
                        if hyperedge_3 == hyperedge_2 or hyperedge_sup[hyperedge_3] == -1 or selected_hyperedge[hyperedge_3] != 1:
                            continue 
                        if (
                            hyperedge_signal_firstlevel2[hyperedge_3] == hyperedge_1
                            and hyperedge_signal_secondlevel2[hyperedge_3] == hyperedge_2
                        ):
                            continue
    
                        hyperedge_signal_firstlevel2[hyperedge_3] = hyperedge_1
                        hyperedge_signal_secondlevel2[hyperedge_3] = hyperedge_2
                        valid_num+=1
                        triangle_num+=1
                        
                    if valid_num!=vertex_removal[same_vertex]-1:   
                        for hyperedge_3 in vertex_to_hyperedges[same_vertex]:
                            if hyperedge_3 == hyperedge_2 or hyperedge_sup[hyperedge_3] == -1 or selected_hyperedge[hyperedge_3] != 1:
                                print(f"Skipping hyperedge_3 {hyperedge_3} the support is {hyperedge_sup[hyperedge_3]} and selected_hyperedge is {selected_hyperedge[hyperedge_3]}.")
                                
                        print(vertex_to_hyperedges[same_vertex])
                        raise ValueError(f"Valid triangle count {valid_num} for vertex {same_vertex} is inconsistent with expected count {vertex_removal[same_vertex]-1}. The hyperedge_1 is {hyperedge_1}, hyperedge_2 is {hyperedge_2}, and the current triangle_num is {triangle_num}.")
                
                raise ValueError(f"Recomputed support {test_support} is inconsistent with current support range [{hyperedge_sup_lower_bound[hyperedge_2]}, {hyperedge_sup[hyperedge_2]}] for hyperedge {hyperedge_2} and hyeredge_1 {hyperedge_1}. The triangle_num is {triangle_num}, remove_num is {remove_num}, and complex_triangle_num is {complex_triangle_num[hyperedge_1][index_12]}.")
                '''
            if hyperedge_sup[hyperedge_2] <= k - 2:
                
                
                #Test_arguments += 1
                
                current_hyperedges.append(hyperedge_2)
                if(min_rank_vertex_per_hyperedge[hyperedge_2]!=removed_vertex):
                    return None
            elif hyperedge_sup_lower_bound[hyperedge_2] > k - 2:
                
                
                #Test_arguments += 1
                
                continue
            else:
                triangle_num=0
                for same_vertex in common_vertex:
                    for node_to_h3, hyperedge_3 in enumerate(vertex_to_hyperedges[same_vertex]):
                        if hyperedge_3 == hyperedge_2 or hyperedge_sup[hyperedge_3] == -1 or selected_hyperedge[hyperedge_3] != 1:
                            continue 
                        if (
                            hyperedge_signal_firstlevel[hyperedge_3] == hyperedge_1
                            and hyperedge_signal_secondlevel[hyperedge_3] == hyperedge_2
                        ):
                            continue

                        hyperedge_signal_firstlevel[hyperedge_3] = hyperedge_1
                        hyperedge_signal_secondlevel[hyperedge_3] = hyperedge_2
                        triangle_num+=1
                            
                        
                hyperedge_sup[hyperedge_2]=hyperedge_sup[hyperedge_2]+(remove_num-complex_triangle_num[hyperedge_1][index_12])-triangle_num
                hyperedge_sup_lower_bound[hyperedge_2]=hyperedge_sup_lower_bound[hyperedge_2]+remove_num-triangle_num
                
                if hyperedge_sup[hyperedge_2] <= k - 2 and hyperedge_sup_lower_bound[hyperedge_2] <= k - 2:
                    current_hyperedges.append(hyperedge_2)
                    if(min_rank_vertex_per_hyperedge[hyperedge_2]!=removed_vertex):
                        return None
                elif hyperedge_sup[hyperedge_2] > k - 2 and hyperedge_sup_lower_bound[hyperedge_2] > k - 2:
                    continue
                else:
                    
                    Test_arguments += 1

                                            
                    hyperedge_sup[hyperedge_2]=recompute_support_value(data, hyperedge_2,Community_info,)
                    hyperedge_sup_lower_bound[hyperedge_2]=hyperedge_sup[hyperedge_2]
                    
                    if hyperedge_sup[hyperedge_2] <= k - 2:
                        current_hyperedges.append(hyperedge_2)
                        if(min_rank_vertex_per_hyperedge[hyperedge_2]!=removed_vertex):
                            return None
                        
            
        
           
        

    return hyperedge_sup


def _count_newly_lost_hypertriangles_adv2(data, hyperedge, Community_info):
    """Count each newly destroyed dense hyper-triangle of hyperedge once.

    A triangle is charged to the first of its other two hyperedges to be
    removed. The original selected mask is essential: removed hyperedges no
    longer appear in the current community, but must still be enumerated.
    """
    pending = Community_info["adv2_pending_removed"].get(hyperedge, ())
    removal_order = Community_info["adv2_removed_order"]
    initially_selected = Community_info["adv2_initial_selected"]
    hyperedge_to_vertices = data["hyperedge_to_vertices"]
    vertex_to_hyperedges = data["vertex_to_hyperedges"]
    target_vertices = hyperedge_to_vertices[hyperedge]
    loss = 0

    for removed_edge in pending:
        removed_vertices = hyperedge_to_vertices[removed_edge]
        seen_third_edges = set()
        i = j = 0
        while i < len(target_vertices) and j < len(removed_vertices):
            if target_vertices[i] < removed_vertices[j]:
                i += 1
            elif target_vertices[i] > removed_vertices[j]:
                j += 1
            else:
                for third_edge in vertex_to_hyperedges[target_vertices[i]]:
                    if (
                        third_edge == hyperedge
                        or third_edge == removed_edge
                        or not initially_selected[third_edge]
                        or third_edge in seen_third_edges
                    ):
                        continue
                    seen_third_edges.add(third_edge)
                    # A triangle destroyed by an earlier removal was already
                    # charged then, even if that removal was settled before
                    # this call. This also deduplicates two pending removals.
                    third_order = removal_order[third_edge]
                    if third_order == -1 or third_order > removal_order[removed_edge]:
                        loss += 1
                i += 1
                j += 1

    return loss


def maintain_Dense_Trussness_Adv_2(
    data,
    k_value,
    query_vertex,
    removed_vertex,
    removed_hyperedge_list,
    Community_info,
):
    """Maintain support bounds, resolving ambiguity from incremental losses."""
    selected = Community_info["selected_hyperedge"]
    upper = Community_info["hyperedge_sup"]
    lower = Community_info["hyperedge_sup_lower_bound"]
    adjacent = Community_info["hyperedge_adj"]
    hyperedge_to_vertices = data["hyperedge_to_vertices"]
    overcount = data["complex_triangle_num"]
    vertex_degree = Community_info["vertex_removal"]
    removal_order = Community_info["adv2_removed_order"]
    pending_removed = Community_info["adv2_pending_removed"]
    exact_loss = Community_info["adv2_exact_loss"]
    initial_support = Community_info["adv2_initial_support"]
    min_rank_vertex = data["min_rank_vertex_per_hyperedge"]
    threshold = k_value - 3  # Same threshold as maintain_Dense_Trussness_Adv.

    for edge in removed_hyperedge_list:
        if edge < 0 or edge >= len(selected):
            raise IndexError(f"removed_hyperedge {edge} is out of range")
        if selected[edge] != 1:
            raise ValueError(f"removed_hyperedge {edge} is not selected")

    queue = deque(removed_hyperedge_list)
    queued = set(removed_hyperedge_list)
    while queue:
        removed_edge = queue.popleft()
        selected[removed_edge] = 0
        upper[removed_edge] = -1
        lower[removed_edge] = -1
        removal_order[removed_edge] = Community_info["adv2_next_removal_order"]
        Community_info["adv2_next_removal_order"] += 1

        for vertex in hyperedge_to_vertices[removed_edge]:
            vertex_degree[vertex] -= 1

        for index, neighbor in enumerate(adjacent[removed_edge]):
            if selected[neighbor] != 1 or neighbor in queued:
                continue

            pending_removed.setdefault(neighbor, []).append(removed_edge)

            vertices_a = hyperedge_to_vertices[removed_edge]
            vertices_b = hyperedge_to_vertices[neighbor]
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

            upper[neighbor] -= possible_loss - overcount[removed_edge][index]
            lower[neighbor] -= possible_loss

            if upper[neighbor] <= threshold:
                queue.append(neighbor)
                queued.add(neighbor)
                if min_rank_vertex[neighbor] != removed_vertex:
                    return None
            elif lower[neighbor] > threshold:
                continue
            else:
                # Include the current removal and every prior removal since
                # the last exact settlement. No current-support rescan occurs.
                new_loss = _count_newly_lost_hypertriangles_adv2(
                    data, neighbor, Community_info
                )
                exact_loss[neighbor] += new_loss
                del pending_removed[neighbor]
                exact_support = initial_support[neighbor] - exact_loss[neighbor]
                if not lower[neighbor] <= exact_support <= upper[neighbor]:
                    raise ValueError(
                        f"Support {exact_support} for hyperedge {neighbor} "
                        f"is outside bounds [{lower[neighbor]}, {upper[neighbor]}]"
                    )
                upper[neighbor] = lower[neighbor] = exact_support
                if exact_support <= threshold:
                    queue.append(neighbor)
                    queued.add(neighbor)
                    if min_rank_vertex[neighbor] != removed_vertex:
                        return None

    return upper


class _Adv3UndoLog:
    """Record Adv-3 mutations so a depth-first branch can be rolled back."""

    def __init__(self):
        self._changes = []

    def checkpoint(self):
        return len(self._changes)

    def set_item(self, container, index, value):
        old_value = container[index]
        if old_value != value:
            self._changes.append((0, container, index, old_value))
            container[index] = value

    def append(self, values, value):
        self._changes.append((1, values, None, None))
        values.append(value)

    def clear(self, values):
        if values:
            self._changes.append((2, values, None, values.copy()))
            values.clear()

    def rollback(self, checkpoint):
        while len(self._changes) > checkpoint:
            operation, container, index, old_value = self._changes.pop()
            if operation == 0:
                container[index] = old_value
            elif operation == 1:
                container.pop()
            else:
                container.extend(old_value)


def _adv3_set_item(undo_log, container, index, value):
    if undo_log is None:
        container[index] = value
    else:
        undo_log.set_item(container, index, value)


def _adv3_append(undo_log, values, value):
    if undo_log is None:
        values.append(value)
    else:
        undo_log.append(values, value)


def _adv3_clear(undo_log, values):
    if undo_log is None:
        values.clear()
    else:
        undo_log.clear(values)


def _adv3_next_seen_stamp(data):
    """Return a reusable O(1)-lookup visitation array and a fresh stamp."""
    edge_count = len(data["hyperedge_to_vertices"])
    seen_stamp = data.get("_adv3_seen_stamp")
    if seen_stamp is None or len(seen_stamp) != edge_count:
        seen_stamp = array("I", [0]) * edge_count
        data["_adv3_seen_stamp"] = seen_stamp
        stamp = 1
    else:
        stamp = data.get("_adv3_seen_stamp_value", 0) + 1
        if stamp >= 4_000_000_000:
            seen_stamp = array("I", [0]) * edge_count
            data["_adv3_seen_stamp"] = seen_stamp
            stamp = 1
    data["_adv3_seen_stamp_value"] = stamp
    return seen_stamp, stamp


def _count_newly_lost_hypertriangles_adv3(
    data,
    hyperedge,
    Community_info,
    undo_log=None,
):
    """Settle only removed neighbors not already represented by bitmap bits."""
    adjacent = Community_info["hyperedge_adj"]
    selected = Community_info["selected_hyperedge"]
    removal_order = Community_info["adv2_removed_order"]
    initially_selected = Community_info["adv2_initial_selected"]
    hyperedge_to_vertices = data["hyperedge_to_vertices"]
    vertex_to_hyperedges = data["vertex_to_hyperedges"]
    target_vertices = hyperedge_to_vertices[hyperedge]
    pending = Community_info["hyperedge_pending"]
    dirty_rows = Community_info.setdefault(
        "adv3_dirty_positions", [None] * len(adjacent)
    )
    bitmap = pending[hyperedge]

    if len(bitmap) == 0:
        # First exact calculation: discover all earlier removals once.
        bitmap = bytearray(len(adjacent[hyperedge]))
        _adv3_set_item(undo_log, pending, hyperedge, bitmap)
        dirty_positions = []
        _adv3_set_item(undo_log, dirty_rows, hyperedge, dirty_positions)
        positions_to_check = range(len(adjacent[hyperedge]))
    else:
        if len(bitmap) != len(adjacent[hyperedge]):
            raise ValueError(
                f"Bitmap length {len(bitmap)} for hyperedge {hyperedge} "
                f"does not match adjacency length {len(adjacent[hyperedge])}"
            )
        if undo_log is None:
            # Preserve copy-on-write behavior for callers that still pass a
            # copied Community_info instead of the rollback search engine.
            bitmap = bitmap.copy()
            pending[hyperedge] = bitmap
        dirty_positions = dirty_rows[hyperedge]
        if dirty_positions is None:
            dirty_positions = []
            _adv3_set_item(undo_log, dirty_rows, hyperedge, dirty_positions)
        positions_to_check = tuple(dirty_positions)

    loss = 0
    for pending_index in positions_to_check:
        removed_edge = adjacent[hyperedge][pending_index]
        if (
            not initially_selected[removed_edge]
            or selected[removed_edge] == 1
            or bitmap[pending_index] == 1
        ):
            continue

        removed_vertices = hyperedge_to_vertices[removed_edge]
        seen_stamp, current_stamp = _adv3_next_seen_stamp(data)
        i = j = 0
        while i < len(target_vertices) and j < len(removed_vertices):
            if target_vertices[i] < removed_vertices[j]:
                i += 1
            elif target_vertices[i] > removed_vertices[j]:
                j += 1
            else:
                for third_edge in vertex_to_hyperedges[target_vertices[i]]:
                    if (
                        third_edge == hyperedge
                        or third_edge == removed_edge
                        or not initially_selected[third_edge]
                        or seen_stamp[third_edge] == current_stamp
                    ):
                        continue
                    seen_stamp[third_edge] = current_stamp
                    third_order = removal_order[third_edge]
                    if (
                        third_order == -1
                        or third_order > removal_order[removed_edge]
                    ):
                        loss += 1
                i += 1
                j += 1
        _adv3_set_item(undo_log, bitmap, pending_index, 1)

    _adv3_clear(undo_log, dirty_positions)
    return loss


def maintain_Dense_Trussness_Adv_3(
    data,
    k_value,
    query_vertex,
    removed_vertex,
    removed_hyperedge_list,
    Community_info,
    undo_log=None,
):
    """Maintain Adv-3 bounds with lazy bitmaps and rollback-aware writes."""
    selected = Community_info["selected_hyperedge"]
    upper = Community_info["hyperedge_sup"]
    lower = Community_info["hyperedge_sup_lower_bound"]
    adjacent = Community_info["hyperedge_adj"]
    hyperedge_to_vertices = data["hyperedge_to_vertices"]
    overcount = data["complex_triangle_num"]
    vertex_degree = Community_info["vertex_removal"]
    removal_order = Community_info["adv2_removed_order"]
    exact_loss = Community_info["adv2_exact_loss"]
    initial_support = Community_info["adv2_initial_support"]
    min_rank_vertex = data["min_rank_vertex_per_hyperedge"]
    threshold = k_value - 3
    pending = Community_info["hyperedge_pending"]
    dirty_rows = Community_info.setdefault(
        "adv3_dirty_positions", [None] * len(adjacent)
    )

    for edge in removed_hyperedge_list:
        if edge < 0 or edge >= len(selected):
            raise IndexError(f"removed_hyperedge {edge} is out of range")
        if selected[edge] != 1:
            raise ValueError(f"removed_hyperedge {edge} is not selected")

    queue = deque(removed_hyperedge_list)
    queued = set(removed_hyperedge_list)
    while queue:
        removed_edge = queue.popleft()
        _adv3_set_item(undo_log, selected, removed_edge, 0)
        _adv3_set_item(undo_log, upper, removed_edge, -1)
        _adv3_set_item(undo_log, lower, removed_edge, -1)
        _adv3_set_item(
            undo_log,
            removal_order,
            removed_edge,
            Community_info["adv2_next_removal_order"],
        )
        _adv3_set_item(
            undo_log,
            Community_info,
            "adv2_next_removal_order",
            Community_info["adv2_next_removal_order"] + 1,
        )

        for vertex in hyperedge_to_vertices[removed_edge]:
            _adv3_set_item(
                undo_log, vertex_degree, vertex, vertex_degree[vertex] - 1
            )

        for index, neighbor in enumerate(adjacent[removed_edge]):
            if selected[neighbor] != 1 or neighbor in queued:
                continue

            # Once a neighbor has completed its first exact calculation, add
            # only this newly removed adjacency position to its dirty list.
            bitmap = pending[neighbor]
            if len(bitmap) != 0:
                neighbor_adjacent = adjacent[neighbor]
                reverse_index = bisect_left(neighbor_adjacent, removed_edge)
                if (
                    reverse_index >= len(neighbor_adjacent)
                    or neighbor_adjacent[reverse_index] != removed_edge
                ):
                    try:
                        reverse_index = neighbor_adjacent.index(removed_edge)
                    except ValueError as error:
                        raise ValueError(
                            f"Adjacency is not symmetric for hyperedges "
                            f"{removed_edge} and {neighbor}"
                        ) from error
                if bitmap[reverse_index] == 0:
                    dirty_positions = dirty_rows[neighbor]
                    if dirty_positions is None:
                        dirty_positions = []
                        _adv3_set_item(
                            undo_log, dirty_rows, neighbor, dirty_positions
                        )
                    _adv3_append(undo_log, dirty_positions, reverse_index)

            vertices_a = hyperedge_to_vertices[removed_edge]
            vertices_b = hyperedge_to_vertices[neighbor]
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

            _adv3_set_item(
                undo_log,
                upper,
                neighbor,
                upper[neighbor] - possible_loss + overcount[removed_edge][index],
            )
            _adv3_set_item(
                undo_log, lower, neighbor, lower[neighbor] - possible_loss
            )

            if upper[neighbor] <= threshold:
                queue.append(neighbor)
                queued.add(neighbor)
                if min_rank_vertex[neighbor] != removed_vertex:
                    return None
            elif lower[neighbor] > threshold:
                continue
            else:
                new_loss = _count_newly_lost_hypertriangles_adv3(
                    data, neighbor, Community_info, undo_log
                )
                _adv3_set_item(
                    undo_log,
                    exact_loss,
                    neighbor,
                    exact_loss[neighbor] + new_loss,
                )
                exact_support = initial_support[neighbor] - exact_loss[neighbor]
                if not lower[neighbor] <= exact_support <= upper[neighbor]:
                    raise ValueError(
                        f"Support {exact_support} for hyperedge {neighbor} "
                        f"is outside bounds [{lower[neighbor]}, {upper[neighbor]}]"
                    )
                _adv3_set_item(undo_log, upper, neighbor, exact_support)
                _adv3_set_item(undo_log, lower, neighbor, exact_support)
                if exact_support <= threshold:
                    queue.append(neighbor)
                    queued.add(neighbor)
                    if min_rank_vertex[neighbor] != removed_vertex:
                        return None

    return upper


def recompute_support_value(
    data, 
    target_vertex,
    Community_info,
)-> list[int]:
    
    selected_hyperedge = Community_info["selected_hyperedge"]
    hyperedge_adj = Community_info["hyperedge_adj"]
    hyperedge_sup = Community_info["hyperedge_sup"]
    hyperedge_sup_lower_bound=Community_info["hyperedge_sup_lower_bound"]
    hyperedge_to_vertices = data["hyperedge_to_vertices"]
    vertex_to_hyperedges = data["vertex_to_hyperedges"]

    
    hyperedge_signal_firstlevel = [-1] * len(hyperedge_adj)
    hyperedge_signal_secondlevel = [-1] * len(hyperedge_adj)
    
    
    recompute_support=0
    
    for hyperedge_2 in hyperedge_adj[target_vertex]:
        if hyperedge_sup[hyperedge_2] == -1 or selected_hyperedge[hyperedge_2] != 1:
            continue
        


        p = 0
        t = 0


        while (
            p < len(hyperedge_to_vertices[target_vertex])
            and t < len(hyperedge_to_vertices[hyperedge_2])
        ):
            node_1 = hyperedge_to_vertices[target_vertex][p]
            node_2 = hyperedge_to_vertices[hyperedge_2][t]

            if node_1 == node_2:
                for node_to_h3, hyperedge_3 in enumerate(vertex_to_hyperedges[node_1]):
                    if hyperedge_3==target_vertex:
                        continue
                    if hyperedge_3 <= hyperedge_2 or hyperedge_sup[hyperedge_3] == -1 or selected_hyperedge[hyperedge_3] != 1:
                        continue 
                    if (
                        hyperedge_signal_firstlevel[hyperedge_3] == target_vertex
                        and hyperedge_signal_secondlevel[hyperedge_3] == hyperedge_2
                    ):
                        continue

                    hyperedge_signal_firstlevel[hyperedge_3] = target_vertex
                    hyperedge_signal_secondlevel[hyperedge_3] = hyperedge_2
                    recompute_support+=1
                
                p += 1
                t += 1

            elif node_1 < node_2:
                p += 1

            else:
                t += 1

    #hyperedge_sup[target_vertex]=recompute_support
    #hyperedge_sup_lower_bound[target_vertex]=recompute_support
    
    return recompute_support


def pre_peeling_Densetruss(
    state, 
)-> tuple[list[int], list[list[int]]]:
    hyperedge_sup = state["hyperedge_sup"]
    hyperedge_sup_copy = state["hyperedge_sup_copy"]
    support_list = state["support_list"]
    hyperedge_adj = state["hyperedge_adj"]
    hyperedge2node2hyperedge = state["hyperedge2node2hyperedge"]
    hyperedge_to_vertices = state["hyperedge_to_vertices"]
    vertex_to_hyperedges = state["vertex_to_hyperedges"]

    Support_delete_num = [[0] * len(lst) for lst in hyperedge_adj]
    
    k = 3
    E = len(hyperedge_adj)

    trussness = [-1] * E

    for i in range(E):
        if hyperedge_sup[i] <= 0:
            trussness[i] = 0
            hyperedge_sup[i] = -1

    end_loop = len(support_list[0])
    
    
    hyperedge_signal_firstlevel = [-1] * E
    hyperedge_signal_secondlevel = [-1] * E
    
    
    while end_loop < E:


        current_hyperedges = set_to_queue(support_list[k - 2])
        adjust_list = set()

        while len(current_hyperedges) != 0:
            hyperedge_1 = current_hyperedges.popleft()

            hyperedge_sup[hyperedge_1] = -1
            trussness[hyperedge_1] = k
            adjust_list.add(hyperedge_1)

            adj1 = hyperedge_adj[hyperedge_1]

            for index_12, hyperedge_2 in enumerate(adj1):
                if hyperedge_sup[hyperedge_2] == -1:
                    continue
                
                
                
                
                
                p = 0
                t = 0


                while (
                    p < len(hyperedge_to_vertices[hyperedge_1])
                    and t < len(hyperedge_to_vertices[hyperedge_2])
                ):
                    node_1 = hyperedge_to_vertices[hyperedge_1][p]
                    node_2 = hyperedge_to_vertices[hyperedge_2][t]

                    if node_1 == node_2:
                        for node_to_h3, hyperedge_3 in enumerate(vertex_to_hyperedges[node_1]):
                            if hyperedge_3 <= hyperedge_2:
                                continue
                            if hyperedge_sup[hyperedge_3] == -1:
                                continue
                            
                            index_13 = hyperedge2node2hyperedge[hyperedge_1][p][node_to_h3]

                            index_23 = hyperedge2node2hyperedge[hyperedge_2][t][node_to_h3]
                            
                            if (
                                hyperedge_signal_firstlevel[hyperedge_3] == hyperedge_1
                                and hyperedge_signal_secondlevel[hyperedge_3] == hyperedge_2
                            ):
                                continue

                            hyperedge_signal_firstlevel[hyperedge_3] = hyperedge_1
                            hyperedge_signal_secondlevel[hyperedge_3] = hyperedge_2

                            if hyperedge_sup[hyperedge_2] == k - 1:
                                current_hyperedges.append(hyperedge_2)
        
                            if hyperedge_sup[hyperedge_3] == k - 1:
                                current_hyperedges.append(hyperedge_3)
        
                            hyperedge_sup[hyperedge_2] -= 1
                            hyperedge_sup[hyperedge_3] -= 1
                            
                            Support_delete_num[hyperedge_1][index_12]+=1;
                            Support_delete_num[hyperedge_1][index_13]+=1;
        
                            adjust_list.add(hyperedge_2)
                            adjust_list.add(hyperedge_3)
                            


                        p += 1
                        t += 1

                    elif node_1 < node_2:
                        p += 1

                    else:
                        t += 1
                

        for val in adjust_list:
            if hyperedge_sup[val] <= k - 2:
                support_list[hyperedge_sup_copy[val]].discard(val)
                end_loop += 1
            else:
                support_list[hyperedge_sup_copy[val]].discard(val)
                support_list[hyperedge_sup[val]].add(val)
                hyperedge_sup_copy[val] = hyperedge_sup[val]

        k += 1

    

    
    return trussness, Support_delete_num





def Tree_Building_Dense_Model_Without_Optimization(
    data, 
    k_value,
    removed_vertex,
    query_info,
    Community_info,
)->  dict[str, float | list[int]]:
    
    query_vertex=query_info["query_vertex"]
    
    if(removed_vertex ==None):
        current_similarity=ComputeGraphSimilarity(data, query_info, Community_info) 

        print ("initial hyper k-truss similarity is: ", current_similarity)
        
        if(current_similarity == 0.0 or Community_info["selected_vertex"][query_vertex] != 1):
            return {
                "similarity": 0.0,
                "subgraph": [],
            }
        selected_hyperedge = Community_info["selected_hyperedge"]
        selected_vertex = Community_info["selected_vertex"]
        current_community={
            "similarity": current_similarity,
            "subgraph": selected_hyperedge,
        }
        
        enumerate_vertex=[]
        for selected_vertex_id, is_selected in enumerate(selected_vertex):
            if is_selected == 1 and query_vertex!=selected_vertex_id:
                enumerate_vertex.append(selected_vertex_id)
        enumerate_vertex.sort(key=lambda vertex_id: data["vertex_rank"][vertex_id],reverse=True)
        
                
        
        for selected_vertex_id in enumerate_vertex:

            print(f"Building tree for selected vertex {selected_vertex_id}...")
            
            
            new_community=Tree_Building_Dense_Model_Without_Optimization(data, k_value, selected_vertex_id, query_info, Community_info)
            print(f"Finished building tree for selected vertex {selected_vertex_id}.")
            
            if new_community["similarity"] > current_community["similarity"]:
                current_community=new_community
                    
        return current_community

    
    if removed_vertex==query_vertex:
        return {
            "similarity": 0.0,
            "subgraph": [],
        }
    
    
    
    Update_Community_info = Community_Info_Copy(Community_info)
    removed_hyperedge_list=Remove_hyperedge_of_removed_vertex(removed_vertex, data, Update_Community_info)
    
    
    
    global Test_arguments
    

    
    if(maintain_Dense_Trussness_Basic(data, k_value, query_vertex, removed_vertex, removed_hyperedge_list, Update_Community_info)==None):
        #print(f"Removing vertex {removed_verex} ")
        return {
            "similarity": 0.0,
            "subgraph": [],
        }
        

        
        
    find_connected_hyperedges( query_vertex, data, Update_Community_info)
    current_similarity=ComputeGraphSimilarity(data, query_info, Update_Community_info) 
    
    if(current_similarity == 0.0 or Update_Community_info["selected_vertex"][query_vertex] != 1):
        #print(f"Removing vertex {removed_verex} and selected vertex info {Update_Community_info["selected_vertex"][query_vertex]}...")
        return {
            "similarity": 0.0,
            "subgraph": [],
        }
    
    #print(f"Removing vertex {removed_verex} and selected vertex info {Update_Community_info["selected_vertex"][query_vertex]}...")
    selected_hyperedge = Update_Community_info["selected_hyperedge"]
    selected_vertex = Update_Community_info["selected_vertex"]
    vertex_rank=data["vertex_rank"] 
    
    
    current_community={
        "similarity": current_similarity,
        "subgraph": selected_hyperedge,
    }
    

    
    for selected_vertex_id, is_selected in enumerate(selected_vertex):
        if is_selected == 1:
  
            new_community=Tree_Building_Dense_Model_Without_Optimization(data, k_value, selected_vertex_id, query_info, Update_Community_info)
  
            
            if new_community["similarity"] > current_community["similarity"]:
                current_community=new_community
                
    return current_community
    

def Tree_Building_Dense_Model_Basic(
    data, 
    k_value,
    removed_vertex,
    query_info,
    Community_info,
)->  dict[str, float | list[int]]:
    
    query_vertex=query_info["query_vertex"]
    
    if(removed_vertex ==None):
        current_distance=ComputeGraphDistance(data, query_info, Community_info) 

        print ("initial hyper k-truss distance is: ", current_distance)
        
        if(current_distance is None or Community_info["selected_vertex"][query_vertex] != 1):
            return {
                "distance": MAX_INT_VALUE,
                "subgraph": [],
            }
        selected_hyperedge = Community_info["selected_hyperedge"]
        selected_vertex = Community_info["selected_vertex"]
        current_community={
            "distance": current_distance,
            "subgraph": selected_hyperedge,
        }
        
        enumerate_vertex=[]
        for selected_vertex_id, is_selected in enumerate(selected_vertex):
            if is_selected == 1 and query_vertex!=selected_vertex_id:
                enumerate_vertex.append(selected_vertex_id)
        enumerate_vertex.sort(key=lambda vertex_id: data["vertex_rank"][vertex_id],reverse=True)
        
                
        
        for selected_vertex_id in enumerate_vertex:

            print(f"Building tree for selected vertex {selected_vertex_id}...")
            
            
            new_community=Tree_Building_Dense_Model_Basic(data, k_value, selected_vertex_id, query_info, Community_info)
            print(f"Finished building tree for selected vertex {selected_vertex_id}.")
            
            if new_community["distance"] < current_community["distance"]:
                current_community=new_community
        
        if current_community["distance"] == MAX_INT_VALUE:
            current_community["distance"] =None
        
        return current_community

    
    if removed_vertex==query_vertex:
        return {
            "distance": MAX_INT_VALUE,
            "subgraph": [],
        }
    
    
    
    Update_Community_info = Community_Info_Copy(Community_info)
    removed_hyperedge_list=Remove_hyperedge_of_removed_vertex(removed_vertex, data, Update_Community_info)
    
    
    
    global Test_arguments
    

    
    if(maintain_Dense_Trussness_With_Filter(data, k_value, query_vertex, removed_vertex, removed_hyperedge_list, Update_Community_info)==None):
        #print(f"Removing vertex {removed_verex} ")
        return {
            "distance": MAX_INT_VALUE,
            "subgraph": [],
        }
        

        
        
    find_connected_hyperedges( query_vertex, data, Update_Community_info)
    current_distance=ComputeGraphDistance(data, query_info, Update_Community_info)  
    if(current_distance is None or Update_Community_info["selected_vertex"][query_vertex] != 1):
        #print(f"Removing vertex {removed_verex} and selected vertex info {Update_Community_info["selected_vertex"][query_vertex]}...")
        return {
            "distance": MAX_INT_VALUE,
            "subgraph": [],
        }
    
    #print(f"Removing vertex {removed_verex} and selected vertex info {Update_Community_info["selected_vertex"][query_vertex]}...")
    selected_hyperedge = Update_Community_info["selected_hyperedge"]
    selected_vertex = Update_Community_info["selected_vertex"]
    vertex_rank=data["vertex_rank"] 
    
    
    current_community={
        "distance": current_distance,
        "subgraph": selected_hyperedge,
    }
    

    
    for selected_vertex_id, is_selected in enumerate(selected_vertex):
        if is_selected == 1 and vertex_rank[selected_vertex_id] > vertex_rank[removed_vertex] and data["distance_list"][selected_vertex_id] > current_distance:
  
            new_community=Tree_Building_Dense_Model_Basic(data, k_value, selected_vertex_id, query_info, Update_Community_info)
  
            
            if new_community["distance"] < current_community["distance"]:
                current_community=new_community
                
    return current_community



def _basic_distance_lower_bound(
    data,
    k_value,
    query_vertex,
    Community_info,
):
    """Return the BES lower bound used by optimization 3."""

    if k_value >= 3:
        minimum_hyperedge_count = math.ceil(
            (3 + math.sqrt(8 * k_value - 15)) / 2
        )
        minimum_non_query_vertices = max(
            1,
            math.ceil(math.log2(minimum_hyperedge_count + 1)) - 1,
        )
    else:
        minimum_non_query_vertices = 1

    selected_vertex = Community_info["selected_vertex"]
    smallest_distances = []
    for vertex_id in reversed(data["sorted_vertex_ids"]):
        if vertex_id == query_vertex or selected_vertex[vertex_id] != 1:
            continue
        smallest_distances.append(data["distance_list"][vertex_id])
        if len(smallest_distances) == minimum_non_query_vertices:
            break

    if len(smallest_distances) < minimum_non_query_vertices:
        return MAX_INT_VALUE
    return sum(smallest_distances) / minimum_non_query_vertices


def _Tree_Building_Dense_Model_Basic_Variant(
    data,
    k_value,
    removed_vertex,
    query_info,
    Community_info,
    use_ordered_deletion,
    use_mean_filter,
    use_bound_pruning,
    best_distance_state,
):
    """Run BES with only the explicitly selected paper optimizations."""

    query_vertex = query_info["query_vertex"]

    if removed_vertex is None:
        current_distance = ComputeGraphDistance(data, query_info, Community_info)
        print("initial hyper k-truss distance is: ", current_distance)

        if (
            current_distance is None
            or Community_info["selected_vertex"][query_vertex] != 1
        ):
            return {
                "distance": MAX_INT_VALUE,
                "subgraph": [],
            }

        current_community = {
            "distance": current_distance,
            "subgraph": Community_info["selected_hyperedge"],
        }
        if use_bound_pruning:
            best_distance_state[0] = min(
                best_distance_state[0], current_distance
            )
            if (
                _basic_distance_lower_bound(
                    data, k_value, query_vertex, Community_info
                )
                >= best_distance_state[0]
            ):
                return current_community

        enumerate_vertex = [
            selected_vertex_id
            for selected_vertex_id, is_selected in enumerate(
                Community_info["selected_vertex"]
            )
            if is_selected == 1 and query_vertex != selected_vertex_id
        ]
        enumerate_vertex.sort(
            key=lambda vertex_id: data["vertex_rank"][vertex_id],
            reverse=True,
        )

        for selected_vertex_id in enumerate_vertex:
            print(f"Building tree for selected vertex {selected_vertex_id}...")
            new_community = _Tree_Building_Dense_Model_Basic_Variant(
                data,
                k_value,
                selected_vertex_id,
                query_info,
                Community_info,
                use_ordered_deletion,
                use_mean_filter,
                use_bound_pruning,
                best_distance_state,
            )
            print(f"Finished building tree for selected vertex {selected_vertex_id}.")
            if new_community["distance"] < current_community["distance"]:
                current_community = new_community
                if use_bound_pruning:
                    best_distance_state[0] = min(
                        best_distance_state[0],
                        new_community["distance"],
                    )

        if current_community["distance"] == MAX_INT_VALUE:
            current_community["distance"] = None
        return current_community

    if removed_vertex == query_vertex:
        return {
            "distance": MAX_INT_VALUE,
            "subgraph": [],
        }

    Update_Community_info = Community_Info_Copy(Community_info)
    removed_hyperedge_list = Remove_hyperedge_of_removed_vertex(
        removed_vertex, data, Update_Community_info
    )

    if use_ordered_deletion:
        maintained_support = maintain_Dense_Trussness_With_Filter(
            data,
            k_value,
            query_vertex,
            removed_vertex,
            removed_hyperedge_list,
            Update_Community_info,
        )
    else:
        maintained_support = maintain_Dense_Trussness_Basic(
            data,
            k_value,
            query_vertex,
            removed_vertex,
            removed_hyperedge_list,
            Update_Community_info,
        )

    if maintained_support is None:
        return {
            "distance": MAX_INT_VALUE,
            "subgraph": [],
        }

    find_connected_hyperedges(query_vertex, data, Update_Community_info)
    current_distance = ComputeGraphDistance(
        data, query_info, Update_Community_info
    )
    if (
        current_distance is None
        or Update_Community_info["selected_vertex"][query_vertex] != 1
    ):
        return {
            "distance": MAX_INT_VALUE,
            "subgraph": [],
        }

    current_community = {
        "distance": current_distance,
        "subgraph": Update_Community_info["selected_hyperedge"],
    }
    if use_bound_pruning:
        best_distance_state[0] = min(
            best_distance_state[0], current_distance
        )
        if (
            _basic_distance_lower_bound(
                data, k_value, query_vertex, Update_Community_info
            )
            >= best_distance_state[0]
        ):
            return current_community

    selected_vertex = Update_Community_info["selected_vertex"]
    vertex_rank = data["vertex_rank"]
    for selected_vertex_id, is_selected in enumerate(selected_vertex):
        if is_selected != 1 or selected_vertex_id == query_vertex:
            continue
        if (
            use_ordered_deletion
            and vertex_rank[selected_vertex_id] <= vertex_rank[removed_vertex]
        ):
            continue
        if (
            use_mean_filter
            and data["distance_list"][selected_vertex_id]
            <= current_distance
        ):
            continue

        new_community = _Tree_Building_Dense_Model_Basic_Variant(
            data,
            k_value,
            selected_vertex_id,
            query_info,
            Update_Community_info,
            use_ordered_deletion,
            use_mean_filter,
            use_bound_pruning,
            best_distance_state,
        )
        if new_community["distance"] < current_community["distance"]:
            current_community = new_community
            if use_bound_pruning:
                best_distance_state[0] = min(
                    best_distance_state[0],
                    new_community["distance"],
                )

    return current_community


def _run_basic_variant(
    data,
    k_value,
    removed_vertex,
    query_info,
    Community_info,
    *,
    use_ordered_deletion,
    use_mean_filter,
    use_bound_pruning,
):
    best_distance_state = [MAX_INT_VALUE]
    if use_bound_pruning and removed_vertex is not None:
        root_distance = ComputeGraphDistance(data, query_info, Community_info)
        if root_distance is not None:
            best_distance_state[0] = root_distance
    return _Tree_Building_Dense_Model_Basic_Variant(
        data,
        k_value,
        removed_vertex,
        query_info,
        Community_info,
        use_ordered_deletion,
        use_mean_filter,
        use_bound_pruning,
        best_distance_state,
    )


def Tree_Building_Dense_Model_Basic_0(
    data, k_value, removed_vertex, query_info, Community_info
):
    """BES without any of the three search-space optimizations."""

    return _run_basic_variant(
        data,
        k_value,
        removed_vertex,
        query_info,
        Community_info,
        use_ordered_deletion=False,
        use_mean_filter=False,
        use_bound_pruning=False,
    )


def Tree_Building_Dense_Model_Basic_1(
    data, k_value, removed_vertex, query_info, Community_info
):
    """BES with optimization 1 (ordered vertex deletion) only."""

    return _run_basic_variant(
        data,
        k_value,
        removed_vertex,
        query_info,
        Community_info,
        use_ordered_deletion=True,
        use_mean_filter=False,
        use_bound_pruning=False,
    )


def Tree_Building_Dense_Model_Basic_3(
    data, k_value, removed_vertex, query_info, Community_info
):
    """BES with optimizations 1, 2, and 3 enabled."""

    return _run_basic_variant(
        data,
        k_value,
        removed_vertex,
        query_info,
        Community_info,
        use_ordered_deletion=True,
        use_mean_filter=True,
        use_bound_pruning=True,
    )





def Tree_Building_Dense_Model_Adv(
    data, 
    k_value,
    removed_vertex,
    query_info,
    Community_info,
)->  dict[str, float | list[int]]:
    
    query_vertex=query_info["query_vertex"]
    
    if(removed_vertex ==None):
        current_distance=ComputeGraphDistance(data, query_info, Community_info) 

        print ("initial hyper k-truss distance is: ", current_distance)
        
        if(current_distance is None or Community_info["selected_vertex"][query_vertex] != 1):
            return {
                "distance":  MAX_INT_VALUE,
                "subgraph": [],
            }
        selected_hyperedge = Community_info["selected_hyperedge"]
        selected_vertex = Community_info["selected_vertex"]
        current_community={
            "distance": current_distance,
            "subgraph": selected_hyperedge,
        }
        
        enumerate_vertex=[]
        for selected_vertex_id, is_selected in enumerate(selected_vertex):
            if is_selected == 1 and query_vertex!=selected_vertex_id:
                enumerate_vertex.append(selected_vertex_id)
        enumerate_vertex.sort(key=lambda vertex_id: data["vertex_rank"][vertex_id],reverse=True)
        
                
        
        for selected_vertex_id in enumerate_vertex:

            print(f"Building tree for selected vertex {selected_vertex_id}...")
            
            
            new_community=Tree_Building_Dense_Model_Adv(data, k_value, selected_vertex_id, query_info, Community_info)
            print(f"Finished building tree for selected vertex {selected_vertex_id}.")
            
            if new_community["distance"] < current_community["distance"]:
                current_community=new_community
        
        if current_community["distance"] == MAX_INT_VALUE:
            current_community["distance"] =None
                    
        return current_community

    
    if removed_vertex==query_vertex:
        return {
            "distance": MAX_INT_VALUE,
            "subgraph": [],
        }
    
    
    
    Update_Community_info = Community_Info_Copy_Adv(Community_info)
    removed_hyperedge_list=Remove_hyperedge_of_removed_vertex(removed_vertex, data, Update_Community_info)
    
    
    


    
    if(maintain_Dense_Trussness_Adv(data, k_value, query_vertex, removed_vertex, removed_hyperedge_list, Update_Community_info)==None):
        #print(f"Removing vertex {removed_verex} ")
        return {
            "distance":  MAX_INT_VALUE,
            "subgraph": [],
        }
        

        
        
    find_connected_hyperedges( query_vertex, data, Update_Community_info)
    current_distance=ComputeGraphDistance(data, query_info, Update_Community_info) 
    
    if(current_distance is None or Update_Community_info["selected_vertex"][query_vertex] != 1):
        #print(f"Removing vertex {removed_verex} and selected vertex info {Update_Community_info["selected_vertex"][query_vertex]}...")
        return {
            "distance": MAX_INT_VALUE,
            "subgraph": [],
        }
    
    #print(f"Removing vertex {removed_verex} and selected vertex info {Update_Community_info["selected_vertex"][query_vertex]}...")
    selected_hyperedge = Update_Community_info["selected_hyperedge"]
    selected_vertex = Update_Community_info["selected_vertex"]
    vertex_rank=data["vertex_rank"] 
    

    current_community={
        "distance": current_distance,
        "subgraph": selected_hyperedge,
    }
    

    
    for selected_vertex_id, is_selected in enumerate(selected_vertex):
        if is_selected == 1 and vertex_rank[selected_vertex_id] > vertex_rank[removed_vertex] and data["distance_list"][selected_vertex_id] > current_distance:
  
            new_community=Tree_Building_Dense_Model_Adv(data, k_value, selected_vertex_id, query_info, Update_Community_info)
  
            
            if new_community["distance"] < current_community["distance"]:
                current_community=new_community
                
    
    return current_community




 
def Tree_Building_Dense_Model_Adv_2(
    data,
    k_value,
    removed_vertex,
    query_info,
    Community_info,
):
    """Search with incremental exact losses in each copied community."""
    query_vertex = query_info["query_vertex"]

    if removed_vertex is None:
        current_distance = ComputeGraphDistance(data, query_info, Community_info)
        if current_distance is None or Community_info["selected_vertex"][query_vertex] != 1:
            return {"distance": MAX_INT_VALUE, "subgraph": []}
        current_community = {
            "distance": current_distance,
            "subgraph": Community_info["selected_hyperedge"],
        }
        enumerate_vertex = [
            vertex_id
            for vertex_id, is_selected in enumerate(Community_info["selected_vertex"])
            if is_selected == 1 and vertex_id != query_vertex
        ]
        enumerate_vertex.sort(
            key=lambda vertex_id: data["vertex_rank"][vertex_id], reverse=True
        )
        for vertex_id in enumerate_vertex:
            candidate = Tree_Building_Dense_Model_Adv_2(
                data, k_value, vertex_id, query_info, Community_info
            )
            if candidate["distance"] < current_community["distance"]:
                current_community = candidate
        return current_community

    if removed_vertex == query_vertex:
        return {"distance": MAX_INT_VALUE, "subgraph": []}

    updated = Community_Info_Copy_Adv_2(Community_info)
    removed_edges = Remove_hyperedge_of_removed_vertex(removed_vertex, data, updated)
    if maintain_Dense_Trussness_Adv_2(
        data, k_value, query_vertex, removed_vertex, removed_edges, updated
    ) is None:
        return {"distance": MAX_INT_VALUE, "subgraph": []}

    find_connected_hyperedges(query_vertex, data, updated)
    current_distance = ComputeGraphDistance(data, query_info, updated)
    if current_distance is None or updated["selected_vertex"][query_vertex] != 1:
        return {"distance": MAX_INT_VALUE, "subgraph": []}

    current_community = {
        "distance": current_distance,
        "subgraph": updated["selected_hyperedge"],
    }
    vertex_rank = data["vertex_rank"]
    for vertex_id, is_selected in enumerate(updated["selected_vertex"]):
        if (
            is_selected == 1
            and vertex_rank[vertex_id] > vertex_rank[removed_vertex]
            and data["distance_list"][vertex_id] > current_distance
        ):
            candidate = Tree_Building_Dense_Model_Adv_2(
                data, k_value, vertex_id, query_info, updated
            )
            if candidate["distance"] < current_community["distance"]:
                current_community = candidate
    return current_community


def _adv3_vertices_from_selected(data, selected_hyperedge):
    """Build a compact selected-vertex mask without mutating search state."""
    connected_vertices = bytearray(len(data["vertex_to_hyperedges"]))
    for hyperedge, is_selected in enumerate(selected_hyperedge):
        if is_selected == 1:
            for vertex in data["hyperedge_to_vertices"][hyperedge]:
                connected_vertices[vertex] = 1
    return connected_vertices


def _adv3_restrict_to_query_component(
    query_vertex,
    data,
    Community_info,
    undo_log,
):
    """Keep the query component and return its vertices using one BFS."""
    selected = Community_info["selected_hyperedge"]
    adjacent = Community_info["hyperedge_adj"]
    edge_count = len(selected)
    connected_edges = bytearray(edge_count)
    connected_vertices = bytearray(len(data["vertex_to_hyperedges"]))
    queue = deque()

    for hyperedge in data["vertex_to_hyperedges"][query_vertex]:
        if selected[hyperedge] == 1 and connected_edges[hyperedge] == 0:
            connected_edges[hyperedge] = 1
            queue.append(hyperedge)

    while queue:
        hyperedge = queue.popleft()
        for vertex in data["hyperedge_to_vertices"][hyperedge]:
            connected_vertices[vertex] = 1
        for neighbor in adjacent[hyperedge]:
            if selected[neighbor] == 1 and connected_edges[neighbor] == 0:
                connected_edges[neighbor] = 1
                queue.append(neighbor)

    for hyperedge, is_selected in enumerate(selected):
        if is_selected == 1 and connected_edges[hyperedge] == 0:
            undo_log.set_item(selected, hyperedge, 0)

    return connected_vertices


def _adv3_distance_from_vertices(data, query_vertex, connected_vertices):
    """Compute the same average distance as ComputeGraphDistance."""
    total_distance = 0.0
    connected_count = 0
    for vertex, is_connected in enumerate(connected_vertices):
        if is_connected == 1 and vertex != query_vertex:
            total_distance += data["distance_list"][vertex]
            connected_count += 1
    if connected_count == 0:
        return None
    return total_distance / connected_count


def _adv3_search_branch(
    data,
    k_value,
    removed_vertex,
    query_info,
    Community_info,
    undo_log,
    best_community,
):
    """Explore one DFS branch in place and restore all mutations on return."""
    query_vertex = query_info["query_vertex"]
    if removed_vertex == query_vertex:
        return

    checkpoint = undo_log.checkpoint()
    try:
        removed_edges = Remove_hyperedge_of_removed_vertex(
            removed_vertex, data, Community_info
        )
        if maintain_Dense_Trussness_Adv_3(
            data,
            k_value,
            query_vertex,
            removed_vertex,
            removed_edges,
            Community_info,
            undo_log,
        ) is None:
            return

        connected_vertices = _adv3_restrict_to_query_component(
            query_vertex, data, Community_info, undo_log
        )
        if connected_vertices[query_vertex] != 1:
            return
        current_distance = _adv3_distance_from_vertices(
            data, query_vertex, connected_vertices
        )
        if current_distance is None:
            return

        if current_distance < best_community["distance"]:
            best_community["distance"] = current_distance
            # Only an actual improvement materializes a full result mask.
            best_community["subgraph"] = Community_info[
                "selected_hyperedge"
            ].copy()

        vertex_rank = data["vertex_rank"]
        removed_rank = vertex_rank[removed_vertex]
        for vertex, is_selected in enumerate(connected_vertices):
            if (
                is_selected == 1
                and vertex_rank[vertex] > removed_rank
                and data["distance_list"][vertex] > current_distance
            ):
                _adv3_search_branch(
                    data,
                    k_value,
                    vertex,
                    query_info,
                    Community_info,
                    undo_log,
                    best_community,
                )
    finally:
        undo_log.rollback(checkpoint)


def Tree_Building_Dense_Model_Adv_3(
    data,
    k_value,
    removed_vertex,
    query_info,
    Community_info,
):
    """Adv-3 DFS using in-place state mutation and branch rollback."""
    query_vertex = query_info["query_vertex"]
    edge_count = len(Community_info["selected_hyperedge"])
    if "adv3_dirty_positions" not in Community_info:
        Community_info["adv3_dirty_positions"] = [None] * edge_count
    undo_log = _Adv3UndoLog()

    if removed_vertex is None:
        connected_vertices = _adv3_vertices_from_selected(
            data, Community_info["selected_hyperedge"]
        )
        current_distance = _adv3_distance_from_vertices(
            data, query_vertex, connected_vertices
        )
        if current_distance is None or connected_vertices[query_vertex] != 1:
            return {"distance": MAX_INT_VALUE, "subgraph": []}
        best_community = {
            "distance": current_distance,
            "subgraph": Community_info["selected_hyperedge"].copy(),
        }
        enumerate_vertex = [
            vertex
            for vertex, is_selected in enumerate(connected_vertices)
            if is_selected == 1 and vertex != query_vertex
        ]
        enumerate_vertex.sort(
            key=lambda vertex: data["vertex_rank"][vertex], reverse=True
        )
        for vertex in enumerate_vertex:
            _adv3_search_branch(
                data,
                k_value,
                vertex,
                query_info,
                Community_info,
                undo_log,
                best_community,
            )
        return best_community

    best_community = {"distance": MAX_INT_VALUE, "subgraph": []}
    _adv3_search_branch(
        data,
        k_value,
        removed_vertex,
        query_info,
        Community_info,
        undo_log,
        best_community,
    )
    return best_community


def _adv3_search_branch_without_connected(
    data,
    k_value,
    removed_vertex,
    query_info,
    Community_info,
    undo_log,
    best_community,
):
    """Explore one Adv-3 branch without restricting it to the query component."""
    query_vertex = query_info["query_vertex"]
    if removed_vertex == query_vertex:
        return

    checkpoint = undo_log.checkpoint()
    try:
        removed_edges = Remove_hyperedge_of_removed_vertex(
            removed_vertex, data, Community_info
        )
        if maintain_Dense_Trussness_Adv_3(
            data,
            k_value,
            query_vertex,
            removed_vertex,
            removed_edges,
            Community_info,
            undo_log,
        ) is None:
            return

        # Do not run a connectivity BFS or discard disconnected k-truss
        # components. vertex_removal is maintained as the number of currently
        # selected hyperedges containing each vertex.
        selected_vertices = bytearray(
            degree > 0 for degree in Community_info["vertex_removal"]
        )
        if selected_vertices[query_vertex] != 1:
            return
        current_distance = _adv3_distance_from_vertices(
            data, query_vertex, selected_vertices
        )
        if current_distance is None:
            return

        if current_distance < best_community["distance"]:
            best_community["distance"] = current_distance
            best_community["subgraph"] = Community_info[
                "selected_hyperedge"
            ].copy()

        vertex_rank = data["vertex_rank"]
        removed_rank = vertex_rank[removed_vertex]
        for vertex, is_selected in enumerate(selected_vertices):
            if (
                is_selected == 1
                and vertex_rank[vertex] > removed_rank
                and data["distance_list"][vertex] > current_distance
            ):
                _adv3_search_branch_without_connected(
                    data,
                    k_value,
                    vertex,
                    query_info,
                    Community_info,
                    undo_log,
                    best_community,
                )
    finally:
        undo_log.rollback(checkpoint)


def Tree_Building_Dense_Model_without_connected(
    data,
    k_value,
    removed_vertex,
    query_info,
    Community_info,
):
    """Adv-3 DFS that keeps every selected k-truss component."""
    query_vertex = query_info["query_vertex"]
    edge_count = len(Community_info["selected_hyperedge"])
    if "adv3_dirty_positions" not in Community_info:
        Community_info["adv3_dirty_positions"] = [None] * edge_count
    undo_log = _Adv3UndoLog()

    if removed_vertex is None:
        selected_vertices = _adv3_vertices_from_selected(
            data, Community_info["selected_hyperedge"]
        )
        current_distance = _adv3_distance_from_vertices(
            data, query_vertex, selected_vertices
        )
        if current_distance is None or selected_vertices[query_vertex] != 1:
            return {"distance": MAX_INT_VALUE, "subgraph": []}
        best_community = {
            "distance": current_distance,
            "subgraph": Community_info["selected_hyperedge"].copy(),
        }
        enumerate_vertex = [
            vertex
            for vertex, is_selected in enumerate(selected_vertices)
            if is_selected == 1 and vertex != query_vertex
        ]
        enumerate_vertex.sort(
            key=lambda vertex: data["vertex_rank"][vertex], reverse=True
        )
        for vertex in enumerate_vertex:
            _adv3_search_branch_without_connected(
                data,
                k_value,
                vertex,
                query_info,
                Community_info,
                undo_log,
                best_community,
            )
        return best_community

    best_community = {"distance": MAX_INT_VALUE, "subgraph": []}
    _adv3_search_branch_without_connected(
        data,
        k_value,
        removed_vertex,
        query_info,
        Community_info,
        undo_log,
        best_community,
    )
    return best_community


def Tree_Building_Dense_Model_Adv_Cosine(
    data, 
    k_value,
    removed_vertex,
    query_info,
    Community_info,
)->  dict[str, float | list[int]]:
    
    query_vertex=query_info["query_vertex"]
    
    if(removed_vertex ==None):
        current_similarity=ComputeGraphSimilarity(data, query_info, Community_info) 

        print ("initial hyper k-truss similarity is: ", current_similarity)
        
        if(current_similarity == 0.0 or Community_info["selected_vertex"][query_vertex] != 1):
            return {
                "similarity":  0,
                "subgraph": [],
            }
        selected_hyperedge = Community_info["selected_hyperedge"]
        selected_vertex = Community_info["selected_vertex"]
        current_community={
            "similarity": current_similarity,
            "subgraph": selected_hyperedge,
        }
        
        enumerate_vertex=[]
        for selected_vertex_id, is_selected in enumerate(selected_vertex):
            if is_selected == 1 and query_vertex!=selected_vertex_id:
                enumerate_vertex.append(selected_vertex_id)
        enumerate_vertex.sort(key=lambda vertex_id: data["vertex_rank"][vertex_id],reverse=True)
        
                
        
        for selected_vertex_id in enumerate_vertex:

            print(f"Building tree for selected vertex {selected_vertex_id}...")
            
            
            new_community=Tree_Building_Dense_Model_Adv_Cosine(data, k_value, selected_vertex_id, query_info, Community_info)
            print(f"Finished building tree for selected vertex {selected_vertex_id}.")
            
            if new_community["similarity"] > current_community["similarity"]:
                current_community=new_community
        

                    
        return current_community

    
    if removed_vertex==query_vertex:
        return {
            "similarity": 0.0,
            "subgraph": [],
        }
    
    
    
    Update_Community_info = Community_Info_Copy_Adv(Community_info)
    removed_hyperedge_list=Remove_hyperedge_of_removed_vertex(removed_vertex, data, Update_Community_info)
    
    
    


    
    if(maintain_Dense_Trussness_Adv(data, k_value, query_vertex, removed_vertex, removed_hyperedge_list, Update_Community_info)==None):
        #print(f"Removing vertex {removed_verex} ")
        return {
            "similarity": 0.0,
            "subgraph": [],
        }
        

        
        
    find_connected_hyperedges( query_vertex, data, Update_Community_info)
    current_similarity=ComputeGraphSimilarity(data, query_info, Update_Community_info) 
    
    if(current_similarity == 0.0 or Update_Community_info["selected_vertex"][query_vertex] != 1):
        #print(f"Removing vertex {removed_verex} and selected vertex info {Update_Community_info["selected_vertex"][query_vertex]}...")
        return {
            "similarity": 0.0,
            "subgraph": [],
        }
    
    #print(f"Removing vertex {removed_verex} and selected vertex info {Update_Community_info["selected_vertex"][query_vertex]}...")
    selected_hyperedge = Update_Community_info["selected_hyperedge"]
    selected_vertex = Update_Community_info["selected_vertex"]
    vertex_rank=data["vertex_rank"] 
    

    current_community={
        "similarity": current_similarity,
        "subgraph": selected_hyperedge,
    }
    

    
    for selected_vertex_id, is_selected in enumerate(selected_vertex):
        if is_selected == 1 and vertex_rank[selected_vertex_id] > vertex_rank[removed_vertex] and data["similarity_list"][selected_vertex_id] < current_similarity:
  
            new_community=Tree_Building_Dense_Model_Adv_Cosine(data, k_value, selected_vertex_id, query_info, Update_Community_info)
  
            
            if new_community["similarity"] > current_community["similarity"]:
                current_community=new_community
                
    
    return current_community

def Tree_Building_Dense_Model_Basic_Test(
    data, 
    k_value,
    removed_vertex,
    query_info,
    Community_info,
    removed_list,
)->  dict[str, float | list[int]]:
    
    query_vertex=query_info["query_vertex"]
    
    if(removed_vertex ==None):
        current_similarity=ComputeGraphSimilarity(data, query_info, Community_info) 

        print ("initial hyper k-truss similarity is: ", current_similarity)
        
        if(current_similarity == 0.0 or Community_info["selected_vertex"][query_vertex] != 1):
            return {
                "similarity": 0.0,
                "subgraph": [],
            }
        selected_hyperedge = Community_info["selected_hyperedge"]
        selected_vertex = Community_info["selected_vertex"]
        current_community={
            "similarity": current_similarity,
            "subgraph": selected_hyperedge,
        }
        
        enumerate_vertex=[]
        for selected_vertex_id, is_selected in enumerate(selected_vertex):
            if is_selected == 1 and query_vertex!=selected_vertex_id:
                enumerate_vertex.append(selected_vertex_id)
        enumerate_vertex.sort(key=lambda vertex_id: data["vertex_rank"][vertex_id],reverse=True)
        
                
        
        for selected_vertex_id in enumerate_vertex:

                print(f"Building tree for selected vertex {selected_vertex_id}...")
                
                
                new_community=Tree_Building_Dense_Model_Basic_Test(data, k_value, selected_vertex_id, query_info, Community_info, [])
                print(f"Finished building tree for selected vertex {selected_vertex_id}.")
                
                if new_community["similarity"] > current_community["similarity"]:
                    current_community=new_community
                    
        return current_community

    
    if removed_vertex==query_vertex:
        return {
            "similarity": 0.0,
            "subgraph": [],
        }
    
    global Test_arguments
    copy_removed_list = removed_list.copy()
    copy_removed_list.append(removed_vertex)
    
    Update_Community_info = Community_Info_Copy(Community_info)
    removed_hyperedge_list=Remove_hyperedge_of_removed_vertex(removed_vertex, data, Update_Community_info)
    
    


    
    if(maintain_Dense_Trussness_Basic(data, k_value, query_vertex, removed_vertex, removed_hyperedge_list, Update_Community_info)==None):
        #print(f"Removing vertex {removed_verex} ")
        return {
            "similarity": 0.0,
            "subgraph": [],
        }
        

        
    find_connected_hyperedges( query_vertex, data, Update_Community_info)
    current_similarity=ComputeGraphSimilarity(data, query_info, Update_Community_info) 
    
    if(current_similarity == 0.0 or Update_Community_info["selected_vertex"][query_vertex] != 1):
        #print(f"Removing vertex {removed_verex} and selected vertex info {Update_Community_info["selected_vertex"][query_vertex]}...")
        return {
            "similarity": 0.0,
            "subgraph": [],
        }
    
    #print(f"Removing vertex {removed_verex} and selected vertex info {Update_Community_info["selected_vertex"][query_vertex]}...")
    selected_hyperedge = Update_Community_info["selected_hyperedge"]
    selected_vertex = Update_Community_info["selected_vertex"]
    vertex_rank=data["vertex_rank"] 
    
    
    current_community={
        "similarity": current_similarity,
        "subgraph": selected_hyperedge,
    }
    

    
    for selected_vertex_id, is_selected in enumerate(selected_vertex):
        if is_selected == 1:
            
            if selected_vertex_id==51 and removed_vertex==712:
                            
                Test_arguments = 1
            
                print(f"Building tree for selected vertex {selected_vertex_id} after removing vertex {removed_vertex}...")
                
            if len(copy_removed_list) > 2 and copy_removed_list[0]==712 and copy_removed_list[1]==51 and copy_removed_list[2]==125:
                    print(copy_removed_list, f"selected vertex {selected_vertex_id} and done")
            
            new_community=Tree_Building_Dense_Model_Basic_Test(data, k_value, selected_vertex_id, query_info, Update_Community_info, copy_removed_list)
            
            
            
            if selected_vertex_id==51 and removed_vertex==712:
                        
                Test_arguments = 2
            


            
            
            if new_community["similarity"] > current_community["similarity"]:
                current_community=new_community
                
    return current_community
    







