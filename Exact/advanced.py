from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from aes import (
    build_vertex_hyperedge_features,
    compute_normalized_query_distances,
    create_problem,
    initialize_state,
    search_aes,
    selected_vertices,
)
from data_io import load_dataset, load_preprocessed, resolve_dataset_dir
from preprocessing import ensure_preprocessed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Exact community search on an attributed hypergraph (AES)."
    )
    parser.add_argument(
        "dataset",
        help="Dataset directory or a dataset name under FinalVersion/Data.",
    )
    parser.add_argument("--query", type=int, required=True, help="Query vertex ID.")
    parser.add_argument("--k", type=int, required=True, help="Hyper-truss parameter.")
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Vertex-attribute weight in [0, 1] (default: 0.5).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of first-level worker processes (default: 1).",
    )
    parser.add_argument(
        "--distance-block-size",
        type=int,
        default=1024,
        help="Block size for exact dataset-diameter computation.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON path for the full result, including hyperedge IDs.",
    )
    parser.add_argument(
        "--force-preprocess",
        action="store_true",
        help="Regenerate all DenseTruss preprocessing files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = resolve_dataset_dir(args.dataset)
    (
        edge_to_vertices,
        vertex_to_edges,
        vertex_features,
        edge_features,
    ) = load_dataset(dataset_dir)
    preprocessing_generated = ensure_preprocessed(
        dataset_dir,
        edge_to_vertices,
        vertex_to_edges,
        force=args.force_preprocess,
    )
    preprocessed = load_preprocessed(dataset_dir, len(edge_to_vertices))

    vertex_space, edge_space = build_vertex_hyperedge_features(
        vertex_features, edge_features, vertex_to_edges
    )
    distances = compute_normalized_query_distances(
        vertex_space,
        edge_space,
        args.query,
        args.alpha,
        args.distance_block_size,
    )
    problem = create_problem(
        edge_to_vertices,
        vertex_to_edges,
        preprocessed["adjacency"],
        preprocessed["overcount"],
        distances,
    )
    state = initialize_state(
        problem,
        preprocessed["trussness"],
        preprocessed["support"],
        preprocessed["support_delete"],
        args.k,
        args.query,
    )

    start = time.perf_counter()
    result = search_aes(
        problem,
        state,
        args.k,
        args.query,
        workers=args.workers,
    )
    elapsed = time.perf_counter() - start
    edge_ids = [
        edge for edge, is_selected in enumerate(result.selected_edges) if is_selected
    ]
    vertices = selected_vertices(problem, result.selected_edges)
    vertex_ids = [vertex for vertex, is_selected in enumerate(vertices) if is_selected]

    summary = {
        "dataset": dataset_dir.name,
        "query_vertex": args.query,
        "k": args.k,
        "alpha": args.alpha,
        "workers": args.workers,
        "preprocessing_generated": preprocessing_generated,
        "distance": result.distance,
        "vertex_count": len(vertex_ids),
        "hyperedge_count": len(edge_ids),
        "search_seconds": elapsed,
        "stats": result.stats,
    }
    print(json.dumps(summary, indent=2))

    if args.output is not None:
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {**summary, "vertex_ids": vertex_ids, "hyperedge_ids": edge_ids},
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
