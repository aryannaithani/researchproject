"""Evaluation and Explainability Script.

Computes unsupervised metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz),
generates cluster-wise spatial tactical explainability reports,
and visualises pitch dynamic graph snapshots for representative clips.
"""
import os
import sys
import json
import argparse
import torch
import numpy as np
import pandas as pd
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils.config import load_config
from src.utils.logger import get_logger
from src.evaluation.metrics import compute_unsupervised_metrics, compute_external_metrics
from src.evaluation.visualisation import plot_pitch_snapshot
from src.evaluation.tactical_explainability import TacticalExplainer

logger = get_logger("evaluate_script")


def run_evaluation(config_path: str = "configs/config.yaml"):
    config = load_config(config_path)

    clusters_dir = config.clustering.clusters_dir
    embeddings_dir = config.clustering.embeddings_dir
    reports_dir = config.evaluation.reports_dir
    plots_dir = config.evaluation.plots_dir
    os.makedirs(reports_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    cluster_csv_path = os.path.join(clusters_dir, "cluster_assignments.csv")
    cluster_json_path = os.path.join(clusters_dir, "cluster_analysis.json")
    embeddings_npy_path = os.path.join(embeddings_dir, "clip_embeddings.npy")
    graphs_path = os.path.join(config.graph.output_dir, "graph_dataset.pt")
    processed_csv_path = os.path.join(config.dataset.preprocessing.output_dir, "processed_tracking.csv")

    if not os.path.exists(cluster_csv_path) or not os.path.exists(embeddings_npy_path):
        logger.error("Clustering outputs not found. Running clustering first...")
        from scripts.cluster import run_clustering
        run_clustering(config_path=config_path)

    # 1. Load data
    cluster_df = pd.read_csv(cluster_csv_path)
    embeddings = np.load(embeddings_npy_path)
    labels = cluster_df["cluster_label"].to_numpy()

    with open(cluster_json_path, "r") as f:
        cluster_analysis = json.load(f)

    # 2. Compute Unsupervised Metrics
    unsupervised_metrics = compute_unsupervised_metrics(embeddings, labels)

    # 3. Optional external metrics if ground truth scenario is present
    external_metrics = {}
    if "ground_truth_scenario" in cluster_df.columns:
        gt_arr = cluster_df["ground_truth_scenario"].to_numpy()
        external_metrics = compute_external_metrics(labels, gt_arr)

    # Save metrics report
    metrics_report = {
        "unsupervised_metrics": unsupervised_metrics,
        "external_validation_metrics (optional test-only)": external_metrics
    }
    metrics_json_path = os.path.join(reports_dir, "clustering_evaluation_metrics.json")
    with open(metrics_json_path, "w") as f:
        json.dump(metrics_report, f, indent=2)

    # 4. Tactical Explainability across clusters
    if os.path.exists(processed_csv_path):
        processed_df = pd.read_csv(processed_csv_path)
        explainer = TacticalExplainer(
            pitch_length=float(config.dataset.pitch.x_max),
            pitch_width=float(config.dataset.pitch.y_max)
        )
        explainer.explain_clusters(processed_df, cluster_df, output_dir=reports_dir)

    # 5. Visualise Representative Pitch Snapshots
    if os.path.exists(graphs_path):
        dataset_graphs = torch.load(graphs_path, weights_only=False)
        for c_key, c_val in cluster_analysis["cluster_breakdown"].items():
            if c_key == "noise_points":
                continue
            rep_clips = c_val.get("representative_clips", [])
            if rep_clips:
                top_clip_id = rep_clips[0]
                if top_clip_id in dataset_graphs:
                    snapshots = dataset_graphs[top_clip_id]["graph_sequence"]
                    # Pick middle timestamp snapshot for clear tactical layout
                    mid_snap = snapshots[len(snapshots) // 2]
                    out_pitch_path = os.path.join(plots_dir, f"representative_pitch_{c_key}.png")
                    plot_pitch_snapshot(
                        mid_snap,
                        output_path=out_pitch_path,
                        title=f"{c_key.upper()} Top Representative Clip ({top_clip_id})"
                    )

    print("\n" + "=" * 80)
    print("EVALUATION AND EXPLAINABILITY COMPLETE")
    print("=" * 80)
    print("Unsupervised Metrics:")
    print(f"  Silhouette Score:           {unsupervised_metrics['silhouette_score']}")
    print(f"  Davies-Bouldin Index:       {unsupervised_metrics['davies_bouldin_index']}")
    print(f"  Calinski-Harabasz Index:    {unsupervised_metrics['calinski_harabasz_index']}")
    if external_metrics.get("adjusted_rand_index") is not None:
        print("External Validation (Synthetic ground-truth check only):")
        print(f"  Adjusted Rand Index (ARI):  {external_metrics['adjusted_rand_index']}")
        print(f"  Normalized Mutual Info (NMI): {external_metrics['normalized_mutual_info']}")
    print(f"Metrics Report saved to:      {metrics_json_path}")
    print(f"Explainability Report saved:  {reports_dir}/tactical_explainability_report.txt")
    print(f"Representative Pitch Plots:   {plots_dir}/representative_pitch_*.png")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate clustering and explain tactical representations.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    run_evaluation(config_path=args.config)
