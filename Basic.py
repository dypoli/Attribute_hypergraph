from __future__ import annotations
import ast
import struct
import sys
import zipfile
from pathlib import Path
from typing import Any
import ReadData as rd

import HelperFunc as hf



query_vertex = 0
k_value = 8

DATA_DIR ="data/dblp-ca"

DEFAULT_HYPERGRAPH_NPZ = Path(f"{DATA_DIR}/hypergraph.npz")
DEFAULT_ATTRIBUTES_NPZ = Path(f"{DATA_DIR}/attributes.npz")
DEFAULT_TRUSSNESS_TXT = Path(f"{DATA_DIR}/Trussness.txt")
DEFAULT_ADJACENT_TXT = Path(f"{DATA_DIR}/Adjacent.txt")
DEFAULT_SUPPORT_TXT = Path(f"{DATA_DIR}/Support.txt")


def DataRead() -> None:
    hypergraph_path = rd.resolve_hypergraph_path(DEFAULT_HYPERGRAPH_NPZ)
    attributes_path = rd.resolve_attributes_path(DEFAULT_ATTRIBUTES_NPZ)

    (
        hyperedge_to_vertices,
        vertex_to_hyperedges,
        vertex_features,
        hyperedge_features,
    ) = rd.load_hypergraph_with_features(hypergraph_path, attributes_path)
    output_txt_path = rd.write_hyperedge_to_vertices_txt(hyperedge_to_vertices, hypergraph_path)
    
    return hyperedge_to_vertices, vertex_to_hyperedges, vertex_features, hyperedge_features


def main() -> None:
    hyperedge_to_vertices, vertex_to_hyperedges, vertex_features, hyperedge_features=DataRead()
    #hf.Hyper_truss_decomp(DATA_DIR, k_value)
    hf.Hyper_truss_decomp_basic(DATA_DIR, k_value)
    hyperedge_to_hyperedges = hf.ReadAdjacentList(DEFAULT_ADJACENT_TXT)
    connected_vertices, connected_hyperedges = hf.FindConnectedVertexAndHyperedgeMasks(
        query_vertex,
        hyperedge_to_vertices,
        vertex_to_hyperedges,
        hyperedge_to_hyperedges,
    )
    #trussness = hf.ReadTrussness(DEFAULT_TRUSSNESS_TXT)
    #support = hf.ReadSupport(DEFAULT_SUPPORT_TXT)
    
    
    
    



if __name__ == "__main__":
    main()
