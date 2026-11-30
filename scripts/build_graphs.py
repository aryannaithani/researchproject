"""Dynamic Graph Construction Script.

Constructs dynamic graph sequences for all clips and saves serialized graphs.
"""
import os
import sys
import argparse
import torch
import numpy as np
import pandas as pd
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils.config import load_config
from src.utils.logger import get_logger
from src.graph.graph_builder import DynamicGraphBuilder

logger = get_logger("build_graphs_script")


def run_graph_construction(
    config_path: str = "configs/config.yaml",
    input_file: str = None,
    output_file: str = None
):
    config = load_config(config_path)
    graph_cfg = config.graph

    target_input = input_file or os.path.join(config.dataset.preprocessing.output_dir, "processed_tracking.csv")
    if not os.path.exists(target_input):
        logger.error(f"Processed tracking file not found at: {target_input}. Running preprocessing first...")
        from scripts.preprocess import run_preprocessing
        target_input = run_preprocessing(config_path=config_path)

    logger.info(f"Loading processed tracking records from: {target_input}")
    df = pd.read_csv(target_input)

    builder = DynamicGraphBuilder(
        construction_method=str(graph_cfg.construction_method),
        knn_k=int(graph_cfg.knn_k),
        distance_threshold=float(graph_cfg.distance_threshold),
        edge_weight_type=str(graph_cfg.edge_weight_type),
        gaussian_sigma=float(graph_cfg.gaussian_sigma),
        include_ball_features=bool(graph_cfg.include_ball_features)
    )

    dataset_graphs = builder.build_dataset_graphs(df)

    # Save to disk
    out_dir = graph_cfg.output_dir
    os.makedirs(out_dir, exist_ok=True)
    target_output = output_file or os.path.join(out_dir, "graph_dataset.pt")
    torch.save(dataset_graphs, target_output)
    logger.info(f"Saved graph dataset to: {target_output}")

    # Compute graph statistics
    first_clip_id = next(iter(dataset_graphs))
    sample_snapshots = dataset_graphs[first_clip_id]["graph_sequence"]
    sample_snap = sample_snapshots[0]

    total_snapshots = sum(len(c["graph_sequence"]) for c in dataset_graphs.values())
    avg_nodes = np.mean([s.num_nodes for c in dataset_graphs.values() for s in c["graph_sequence"]])
    avg_edges = np.mean([s.edge_index.size(1) for c in dataset_graphs.values() for s in c["graph_sequence"]])

    print("\n" + "=" * 80)
    print("DYNAMIC GRAPH CONSTRUCTION COMPLETE")
    print("=" * 80)
    print(f"Graph dataset saved to:      {target_output}")
    print(f"Total Clips processed:       {len(dataset_graphs)}")
    print(f"Total Graph Snapshots:       {total_snapshots}")
    print(f"Graph Construction Method:   {graph_cfg.construction_method.upper()}")
    if graph_cfg.construction_method == "knn":
        print(f"  k-nearest neighbours:      k = {graph_cfg.knn_k}")
    else:
        print(f"  Distance threshold:        r = {graph_cfg.distance_threshold}")
    print(f"Avg Nodes per Snapshot:      {avg_nodes:.1f}")
    print(f"Avg Edges per Snapshot:      {avg_edges:.1f}")
    print(f"Node Feature Dimension:      {sample_snap.x.size(-1)}")
    print(f"Edge Feature Dimension:      {sample_snap.edge_attr.size(-1)}")
    print("=" * 80 + "\n")
    return target_output


if __name__ == "__main__":
    import numpy as np
    parser = argparse.ArgumentParser(description="Construct dynamic graphs from tracking data.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--input", type=str, default=None, help="Optional processed CSV path")
    parser.add_argument("--output", type=str, default=None, help="Optional output .pt graph dataset path")
    args = parser.parse_args()

    run_graph_construction(config_path=args.config, input_file=args.input, output_file=args.output)
