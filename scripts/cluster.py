"""Clustering Script for Learned Tactical Representations.

Extracts clip embeddings from trained ST-GNN and groups clips into unsupervised
tactical clusters using K-Means and DBSCAN.
"""
import os
import sys
import argparse
import torch
import numpy as np
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils.config import load_config
from src.utils.seed import set_seed
from src.utils.logger import get_logger
from src.models.stgnn import SpatioTemporalGNN
from src.clustering.embedding_extractor import EmbeddingExtractor
from src.clustering.clusterer import TacticalClusterer
from src.evaluation.visualisation import plot_cluster_distribution, plot_embeddings_2d

logger = get_logger("cluster_script")


def run_clustering(
    config_path: str = "configs/config.yaml",
    checkpoint_path: str = None,
    graph_dataset_path: str = None
):
    config = load_config(config_path)
    set_seed(int(config.experiment.seed))

    target_checkpoint = checkpoint_path or os.path.join(config.training.checkpoint_dir, "best_model.pt")
    target_graphs = graph_dataset_path or os.path.join(config.graph.output_dir, "graph_dataset.pt")

    if not os.path.exists(target_checkpoint):
        logger.error(f"Checkpoint not found at: {target_checkpoint}. Running training first...")
        from scripts.train import run_training
        target_checkpoint = run_training(config_path=config_path)

    logger.info(f"Loading graph dataset: {target_graphs}")
    dataset_graphs = torch.load(target_graphs, weights_only=False)

    # Detect feature dimensions
    sample_clip_id = next(iter(dataset_graphs))
    sample_snapshot = dataset_graphs[sample_clip_id]["graph_sequence"][0]
    node_in_dim = sample_snapshot.x.size(-1)
    edge_in_dim = sample_snapshot.edge_attr.size(-1) if hasattr(sample_snapshot, "edge_attr") and sample_snapshot.edge_attr is not None else 6

    m_cfg = config.model
    model = SpatioTemporalGNN(
        node_in_dim=node_in_dim,
        edge_in_dim=edge_in_dim,
        gnn_hidden_dim=int(m_cfg.gnn_hidden_dim),
        gnn_num_layers=int(m_cfg.gnn_num_layers),
        gnn_type=str(m_cfg.gnn_type),
        gnn_heads=int(m_cfg.gnn_heads),
        gnn_dropout=float(m_cfg.gnn_dropout),
        pooling_type=str(m_cfg.pooling_type),
        temporal_hidden_dim=int(m_cfg.temporal_hidden_dim),
        temporal_num_layers=int(m_cfg.temporal_num_layers),
        temporal_dropout=float(m_cfg.temporal_dropout),
        temporal_bidirectional=bool(m_cfg.temporal_bidirectional),
        projection_hidden_dim=int(m_cfg.projection_hidden_dim),
        embedding_dim=int(m_cfg.embedding_dim)
    )

    # Load weights
    logger.info(f"Loading model weights from: {target_checkpoint}")
    device = torch.device("cuda" if torch.cuda.is_available() and config.experiment.device == "auto" else "cpu")
    checkpoint = torch.load(target_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    # 1. Extract embeddings
    extractor = EmbeddingExtractor(model, device=device)
    embeddings_df = extractor.extract_all(dataset_graphs)
    extractor.save_embeddings(embeddings_df, output_dir=config.clustering.embeddings_dir)

    # 2. Perform clustering
    c_cfg = config.clustering
    clusterer = TacticalClusterer(
        algorithm=str(c_cfg.algorithm),
        num_clusters=int(c_cfg.num_clusters),
        dbscan_eps=float(c_cfg.dbscan_eps),
        dbscan_min_samples=int(c_cfg.dbscan_min_samples),
        seed=int(config.experiment.seed)
    )

    clip_ids = list(embeddings_df["clip_id"])
    embeddings_matrix = np.stack(embeddings_df["raw_embedding"].values)
    ground_truths = list(embeddings_df["ground_truth"]) if "ground_truth" in embeddings_df.columns else None

    labels, analysis = clusterer.cluster(embeddings_matrix, clip_ids)
    clusterer.save_cluster_results(
        clip_ids=clip_ids,
        labels=labels,
        analysis=analysis,
        output_dir=c_cfg.clusters_dir,
        ground_truths=ground_truths
    )

    # 3. Generate Visualisations
    plots_dir = config.evaluation.plots_dir
    os.makedirs(plots_dir, exist_ok=True)

    dist_plot_path = os.path.join(plots_dir, "cluster_distribution.png")
    plot_cluster_distribution(labels, output_path=dist_plot_path)

    pca_plot_path = os.path.join(plots_dir, "embeddings_pca.png")
    plot_embeddings_2d(embeddings_matrix, labels, output_path=pca_plot_path, method="pca")

    tsne_plot_path = os.path.join(plots_dir, "embeddings_tsne.png")
    plot_embeddings_2d(embeddings_matrix, labels, output_path=tsne_plot_path, method="tsne")

    print("\n" + "=" * 80)
    print("UNSUPERVISED TACTICAL CLUSTERING COMPLETE")
    print("=" * 80)
    print(f"Total Clips Clustered:       {len(clip_ids)}")
    print(f"Clusters Formed:             {analysis['num_clusters_found']}")
    print(f"Cluster Assignments CSV:     {c_cfg.clusters_dir}/cluster_assignments.csv")
    print(f"Cluster Summary Text:        {c_cfg.clusters_dir}/cluster_summary.txt")
    print(f"Distribution Plot:           {dist_plot_path}")
    print(f"PCA Plot:                    {pca_plot_path}")
    print(f"t-SNE Plot:                  {tsne_plot_path}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cluster tactical clip embeddings.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional model checkpoint path")
    parser.add_argument("--graphs", type=str, default=None, help="Optional graph dataset path")
    args = parser.parse_args()

    run_clustering(config_path=args.config, checkpoint_path=args.checkpoint, graph_dataset_path=args.graphs)
