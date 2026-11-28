from __future__ import annotations

from calendar import c
from collections import deque
import math
from pathlib import Path
import subprocess
from bisect import bisect_left
from typing import Any
if __package__:
    from . import data_io as rd
else:
    import data_io as rd


MAX_INT_VALUE= float('inf')

Test_arguments = 0


def _as_feature_row(row: Any) -> list[float]:
    if isinstance(row, (str, bytes)):
        raise TypeError("Feature rows must not be strings or bytes")

    try:
        iterator = iter(row)
    except TypeError:
        return [float(row)]

    return [float(value) for value in iterator]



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

def build_support_list(hyperedge_sup):
    if not hyperedge_sup:
        return []
    active_supports = [support for support in hyperedge_sup if support >= 0]
    if not active_supports:
        return []

    # 找到未删除 hyperedge 的最大 support
    max_support = max(active_supports)

    # 初始化，每个位置都是一个 set
    support_list = [set() for _ in range(max_support + 1)]

    # 填充
    for hyperedge, support in enumerate(hyperedge_sup):
        if support < 0:
            continue
        support_list[support].add(hyperedge)

    return support_list

def VertexList_to_HyperedgeList(
    k_value,
    data,
    candidate_vertices 
):
    hyperedge_trussness = data["hyperedge_trussness"]
    hyperedge_to_vertices = data["hyperedge_to_vertices"]
    vertex_to_hyperedges = data["vertex_to_hyperedges"]
    selected_vertex=[0]*len(vertex_to_hyperedges)
    selected_hyperedge=[1]*len(hyperedge_to_vertices)
    for vertex in candidate_vertices:
        selected_vertex[vertex]=1
    
    for hyperedge in range(len(hyperedge_to_vertices)):
        if hyperedge_trussness[hyperedge] < k_value:
            selected_hyperedge[hyperedge]=0
            continue
        for vertex in hyperedge_to_vertices[hyperedge]:
            if selected_vertex[vertex]==0:
                selected_hyperedge[hyperedge]=0
                break
            
    selected_vertex=[0]*len(vertex_to_hyperedges) 
    for hyperedge in range(len(hyperedge_to_vertices)):
        if selected_hyperedge[hyperedge]==0:
            continue
        for vertex in hyperedge_to_vertices[hyperedge]:
            selected_vertex[vertex]=1
    
    return selected_hyperedge, selected_vertex


def VertexList_to_HyperedgeList_AnyVertex(
    k_value,
    data,
    candidate_vertices,
):
    """
    Select every sufficiently cohesive hyperedge that contains at least one
    candidate vertex, then rebuild the vertex mask from the selected edges.
    """
    hyperedge_trussness = data["hyperedge_trussness"]
    hyperedge_to_vertices = data["hyperedge_to_vertices"]
    vertex_to_hyperedges = data["vertex_to_hyperedges"]

    candidate_vertex_mask = [0] * len(vertex_to_hyperedges)
    for vertex in candidate_vertices:
        candidate_vertex_mask[vertex] = 1

    selected_hyperedge = [0] * len(hyperedge_to_vertices)
    for hyperedge, vertices in enumerate(hyperedge_to_vertices):
        if hyperedge_trussness[hyperedge] < k_value:
            continue
        if any(candidate_vertex_mask[vertex] == 1 for vertex in vertices):
            selected_hyperedge[hyperedge] = 1

    selected_vertex = [0] * len(vertex_to_hyperedges)
    for hyperedge, vertices in enumerate(hyperedge_to_vertices):
        if selected_hyperedge[hyperedge] == 0:
            continue
        for vertex in vertices:
            selected_vertex[vertex] = 1

    return selected_hyperedge, selected_vertex


def find_connected_hyperedges(
    query_vertex: int,
    data: dict[str, Any],
    Community_info: dict[str, Any],
) -> list[int]:
 
    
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


def find_connected_vertex(
    V,
    data,
    Community_info,
) -> list[int]:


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



def Support_Compute(
    data, 
    Community_info,
)-> tuple[list[int], list[int]]:
    
    hyperedge_adj = Community_info["hyperedge_adj"]
    selected_hyperedge=Community_info["selected_hyperedge"]


    hyperedge_to_vertices = data["hyperedge_to_vertices"]
    vertex_to_hyperedges = data["vertex_to_hyperedges"]
    E = len(hyperedge_to_vertices)
    

    hyperedge_signal_firstlevel = [-1] * E
    hyperedge_signal_secondlevel = [-1] * E
        
        
    hyperedge_sup= [0] * E
    
    for hyperedge_1 in range(0,E):
        if selected_hyperedge[hyperedge_1]==0:
            hyperedge_sup[hyperedge_1]=-1
            continue

        adj1 = hyperedge_adj[hyperedge_1]
        for index_12, hyperedge_2 in enumerate(adj1):
            if hyperedge_2 <= hyperedge_1:
                continue
            if hyperedge_sup[hyperedge_2] == -1 or selected_hyperedge[hyperedge_2]==0:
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
                        if hyperedge_sup[hyperedge_3] == -1 or selected_hyperedge[hyperedge_3]==0:
                            continue
                        
                        if (
                            hyperedge_signal_firstlevel[hyperedge_3] == hyperedge_1
                            and hyperedge_signal_secondlevel[hyperedge_3] == hyperedge_2
                        ):
                            continue

                        hyperedge_signal_firstlevel[hyperedge_3] = hyperedge_1
                        hyperedge_signal_secondlevel[hyperedge_3] = hyperedge_2

                        hyperedge_sup[hyperedge_1] += 1
                        hyperedge_sup[hyperedge_2] += 1
                        hyperedge_sup[hyperedge_3] += 1

                    p += 1
                    t += 1

                elif node_1 < node_2:
                    p += 1

                else:
                    t += 1
                    
    
    return hyperedge_sup




def peeling_dense_truss(
    k_value,
    query_vertex,
    data, 
    Community_info,
)-> tuple[list[int], list[int]]:
    
    hyperedge_adj = Community_info["hyperedge_adj"]
    hyperedge_to_vertices = data["hyperedge_to_vertices"]
    vertex_to_hyperedges = data["vertex_to_hyperedges"]
    selected_hyperedge=Community_info["selected_hyperedge"]
    E = len(hyperedge_to_vertices)
        
    
    hyperedge_sup = Support_Compute(data, Community_info)
    hyperedge_sup_copy = hyperedge_sup.copy()
    support_list = build_support_list(hyperedge_sup)

    k = k_value-1
    

    

    k = k_value-1
    E = len(hyperedge_adj)
    
    adjust_list = set()
    current_hyperedges = deque()
    for hyperedge, sup in enumerate(hyperedge_sup):
        if selected_hyperedge[hyperedge] == 1 and sup <= k_value-3:
            current_hyperedges.append(hyperedge)
            adjust_list.add(hyperedge)
    

    
    hyperedge_signal_firstlevel = [-1] * E
    hyperedge_signal_secondlevel = [-1] * E
        
    trussness = [-1] * E

    for i in range(0,E):
        if hyperedge_sup[i] <= 0:
            trussness[i] = 0
            hyperedge_sup[i] = -1



        

    while len(current_hyperedges) != 0:
        hyperedge_1 = current_hyperedges.popleft()

        hyperedge_sup[hyperedge_1] = -1
        selected_hyperedge[hyperedge_1] = 0

        adj1 = hyperedge_adj[hyperedge_1]

        for index_12, hyperedge_2 in enumerate(adj1):
            if hyperedge_sup[hyperedge_2] == -1 or selected_hyperedge[hyperedge_2]==0:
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
                        if hyperedge_sup[hyperedge_3] == -1 or selected_hyperedge[hyperedge_3] == 0:
                            continue
                        

                        
                        if (
                            hyperedge_signal_firstlevel[hyperedge_3] == hyperedge_1
                            and hyperedge_signal_secondlevel[hyperedge_3] == hyperedge_2
                        ):
                            continue

                        hyperedge_signal_firstlevel[hyperedge_3] = hyperedge_1
                        hyperedge_signal_secondlevel[hyperedge_3] = hyperedge_2

                        if hyperedge_sup[hyperedge_2] == k - 1:
                            if hyperedge_2 not in adjust_list:
                                current_hyperedges.append(hyperedge_2)
    
                        if hyperedge_sup[hyperedge_3] == k - 1:
                            if hyperedge_3 not in adjust_list:
                                current_hyperedges.append(hyperedge_3)
    
                        hyperedge_sup[hyperedge_2] -= 1
                        hyperedge_sup[hyperedge_3] -= 1
                        

                        


                    p += 1
                    t += 1

                elif node_1 < node_2:
                    p += 1

                else:
                    t += 1

    
    
    for hyperedge in vertex_to_hyperedges[query_vertex]:
        if selected_hyperedge[hyperedge] == 1:
            return hyperedge_sup
    
    return None





def Community_Info_Copy_Adv(Community_info):
    return {
        "selected_hyperedge": Community_info["selected_hyperedge"].copy(),
        "selected_vertex":[],
        "hyperedge_adj": Community_info["hyperedge_adj"],
        "hyperedge_sup": Community_info["hyperedge_sup"].copy(),
        "hyperedge_sup_lower_bound": Community_info["hyperedge_sup_lower_bound"].copy(),
        "vertex_removal":Community_info["vertex_removal"].copy(),
    }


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


def Remove_hyperedge_of_removed_vertex(
    removed_vertex: int,
    data,
    Community_info,
) -> list[int]:

    selected_hyperedge=Community_info["selected_hyperedge"]
    
    removed_hyperedges=[]
    for hyperedge_id in data["vertex_to_hyperedges"][removed_vertex]:
        if selected_hyperedge[hyperedge_id] == 1:
            removed_hyperedges.append(hyperedge_id)

    return removed_hyperedges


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
