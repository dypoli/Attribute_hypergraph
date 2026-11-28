from __future__ import annotations
import ast
import struct
import sys
import zipfile
from pathlib import Path
from collections import deque
if __package__:
    from . import data_io as rd
else:
    import data_io as rd
from typing import Any
import subprocess

query_vertex = 24
#k_value = 450
k_value = 450
alpha = 0.5


DATASET = sys.argv[1] if len(sys.argv) > 1 else rd.DEFAULT_DATASET
DATA_DIR = rd.resolve_dataset_dir(DATASET)
dense_truss_dir = DATA_DIR / "DenseTruss"
dense_truss_dir.mkdir(exist_ok=True)


DATA_DIR_INFO = dense_truss_dir


DEFAULT_HYPERGRAPH_NPZ = DATA_DIR / "Hypergraph.npz"
DEFAULT_VERTEX_ATTRIBUTES_NPZ = DATA_DIR / "VertexAttribute.npz"
DEFAULT_HYPEREDGE_ATTRIBUTES_NPZ = DATA_DIR / "HyperedgeAttribute.npz"
DEFAULT_ADJACENT_TXT = DATA_DIR_INFO / "Adjacent.txt"
DEFAULT_TRUSSNESS_TXT = DATA_DIR_INFO / "Dense_Trussness.txt"
DEFAULT_SUPPORT_TXT = DATA_DIR_INFO / "Dense_Support.txt"
DEFAULT_SUPPORT_INFO_TXT = DATA_DIR_INFO / "Dense_SupportInfo.txt"
DEFAULT_H2V2H_INFO_TXT = DATA_DIR_INFO / "H2V2H.txt"







def DataRead() -> dict:
    hypergraph_path = rd.resolve_hypergraph_path(DEFAULT_HYPERGRAPH_NPZ)
    vertex_attributes_path = rd.resolve_vertex_attributes_path(DEFAULT_VERTEX_ATTRIBUTES_NPZ)
    hyperedge_attributes_path = rd.resolve_hyperedge_attributes_path(DEFAULT_HYPEREDGE_ATTRIBUTES_NPZ)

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


def set_to_queue(s):
    return deque(s)



def Support_count(DATA_DIR) -> None:
    algorithm_dir = Path(__file__).resolve().parent
    exe_path = algorithm_dir / "native" / "Dense_Support_count.exe"
    input_path = str(rd.resolve_dataset_dir(DATA_DIR)) + "/"

    subprocess.run(
        [str(exe_path), input_path],
        check=True,
        cwd=algorithm_dir,
    )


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


def main() -> None:
    
    '''
    Read the hypergraph and attributes data from the specified paths, and store them in a dictionary.
    '''
    
    data = DataRead()
    hyperedge_to_vertices = data["hyperedge_to_vertices"]
    vertex_to_hyperedges = data["vertex_to_hyperedges"]
    vertex_features = data["vertex_features"]
    hyperedge_features = data["hyperedge_features"]
    E = len(hyperedge_to_vertices)
    V = len(vertex_to_hyperedges)
    H = len(hyperedge_features)

    #data["vertex_feature_length"] = CheckFeaturesUniformity(vertex_features)
    #data["hyperedge_feature_length"] = CheckFeaturesUniformity(hyperedge_features)


    
    
    
    '''
    Get the set of hyperedges that are incident to the query vertex, and store it in a dictionary along with the query vertex.
    '''
    
    '''
    Count the support value for each hyperedge. 
    Get the adjacent list of hyperedges.
    '''
    Support_count(DATA_DIR)
    hyperedge_to_hyperedges = ReadAdjacentList_without_delete(DEFAULT_ADJACENT_TXT)
    
    
    #raise NotImplementedError("The following code is for testing purposes and can be deleted.")
    
    #                 count support value   
    origin_hyperedge_sup = ReadSupport(DEFAULT_SUPPORT_TXT)
    
    hyperedge_sup=origin_hyperedge_sup.copy()
    hyperedge_sup_copy = hyperedge_sup.copy()
    hyperedge2node2hyperedge = load_hyperedge2node2hyperedge(DEFAULT_H2V2H_INFO_TXT)
    
    
    
    support_list = build_support_list(hyperedge_sup)

    
    
    trussness, Support_delete_num = pre_peeling_Densetruss(
        {
            "hyperedge_sup": hyperedge_sup,
            "hyperedge_sup_copy": hyperedge_sup_copy,
            "support_list": support_list,
            "hyperedge_adj": hyperedge_to_hyperedges,
            "hyperedge2node2hyperedge": hyperedge2node2hyperedge,
            "hyperedge_to_vertices": hyperedge_to_vertices,
            "vertex_to_hyperedges": vertex_to_hyperedges
        },
    )
    
    
    #raise NotImplementedError("The following code is for testing purposes and can be deleted.")

    hyperedge_adj=hyperedge_to_hyperedges
    
    invert_Support_delete_num = [
        [0] * len(neighbors)
        for neighbors in hyperedge_adj
    ]

    # hyperedge_current_index[h] indicates the next position
    # to fill in hyperedge_adj[h].
    hyperedge_current_index = [0] * len(hyperedge_adj)

    for hyperedge_1 in range(len(hyperedge_adj)):
        for index_12, hyperedge_2 in enumerate(hyperedge_adj[hyperedge_1]):
            index_21 = hyperedge_current_index[hyperedge_2]

            # Optional correctness check
            assert hyperedge_adj[hyperedge_2][index_21] == hyperedge_1

            invert_Support_delete_num[hyperedge_2][index_21] = Support_delete_num[hyperedge_1][index_12]
            

            hyperedge_current_index[hyperedge_2] += 1

    
    
    # write trussness to file
    # write trussness, original support and invert support delete info to files
    try:
        # write trussness (#sym:hyperedge_id trussness) -> DEFAULT_TRUSSNESS_TXT
        path_DEFAULT_TRUSSNESS_TXT = DEFAULT_TRUSSNESS_TXT
        with path_DEFAULT_TRUSSNESS_TXT.open("w") as f:
            for hid, val in enumerate(trussness):
                f.write(f"{hid} {val}\n")

        # write original support (#sym:hyperedge_id support) -> DEFAULT_SUPPORT_TXT
        path_DEFAULT_SUPPORT_TXT = DEFAULT_SUPPORT_TXT
        with path_DEFAULT_SUPPORT_TXT.open("w") as f:
            for hid, val in enumerate(origin_hyperedge_sup):
                f.write(f"{hid} {val}\n")

        # write invert support delete info (#sym:invert_Support_delete_num) -> DEFAULT_SUPPORT_INFO_TXT
        path_DEFAULT_SUPPORT_INFO_TXT = DEFAULT_SUPPORT_INFO_TXT
        with path_DEFAULT_SUPPORT_INFO_TXT.open("w") as f:
            for row in invert_Support_delete_num:
                f.write(" ".join(map(str, row)) + "\n")
    except Exception as e:
        print(f"Failed to write output files: {e}")
    
    
    print("The truss computation done.")
    
    
if __name__ == "__main__":
    main()
