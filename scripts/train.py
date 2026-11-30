"""Model Training Script.

Executes self-supervised contrastive learning on dynamic football graph sequences.
Splits data by match_id to prevent data leakage.
"""
import os
import sys
import argparse
import torch
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils.config import load_config
from src.utils.seed import set_seed
from src.utils.logger import get_logger
from src.data.dataset import split_by_match
from src.models.stgnn import SpatioTemporalGNN
from src.training.augmentations import TacticalGraphAugmentor
from src.training.trainer import STGNNTrainer
from src.evaluation.visualisation import plot_loss_curves

logger = get_logger("train_script")


def run_training(config_path: str = "configs/config.yaml", graph_dataset_path: str = None):
    config = load_config(config_path)
    set_seed(int(config.experiment.seed))

    target_graphs = graph_dataset_path or os.path.join(config.graph.output_dir, "graph_dataset.pt")
    if not os.path.exists(target_graphs):
        logger.error(f"Graph dataset not found at: {target_graphs}. Running graph construction first...")
        from scripts.build_graphs import run_graph_construction
        target_graphs = run_graph_construction(config_path=config_path)

    logger.info(f"Loading dynamic graph dataset from: {target_graphs}")
    dataset_graphs = torch.load(target_graphs, weights_only=False)

    # Split clips by match_id
    train_ratio = float(config.training.train_ratio)
    train_dataset, val_dataset = split_by_match(
        dataset_graphs,
        train_ratio=train_ratio,
        seed=int(config.experiment.seed)
    )

    # Detect feature dimensions from sample snapshot
    sample_clip_id = next(iter(dataset_graphs))
    sample_snapshot = dataset_graphs[sample_clip_id]["graph_sequence"][0]
    node_in_dim = sample_snapshot.x.size(-1)
    edge_in_dim = sample_snapshot.edge_attr.size(-1) if hasattr(sample_snapshot, "edge_attr") and sample_snapshot.edge_attr is not None else 6

    m_cfg = config.model
    t_cfg = config.training
    aug_cfg = config.training.augmentations

    # Instantiate model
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

    # Instantiate domain-aware augmentor
    augmentor = TacticalGraphAugmentor(
        coord_noise_std=float(aug_cfg.coord_noise_std),
        feature_mask_prob=float(aug_cfg.feature_mask_prob),
        temporal_subsample_ratio=float(aug_cfg.temporal_subsample_ratio),
        timestamp_drop_prob=float(aug_cfg.timestamp_drop_prob)
    )

    trainer = STGNNTrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        batch_size=int(t_cfg.batch_size),
        learning_rate=float(t_cfg.learning_rate),
        weight_decay=float(t_cfg.weight_decay),
        temperature=float(t_cfg.temperature),
        patience=int(t_cfg.patience),
        checkpoint_dir=str(t_cfg.checkpoint_dir),
        augmentor=augmentor,
        device=str(config.experiment.device)
    )

    history = trainer.fit(num_epochs=int(t_cfg.epochs))

    # Plot loss curves
    plots_dir = config.evaluation.plots_dir
    os.makedirs(plots_dir, exist_ok=True)
    loss_plot_path = os.path.join(plots_dir, "loss_curve.png")
    plot_loss_curves(history, output_path=loss_plot_path)

    print("\n" + "=" * 80)
    print("SELF-SUPERVISED MODEL TRAINING COMPLETE")
    print("=" * 80)
    print(f"Model checkpoints saved to: {t_cfg.checkpoint_dir}/best_model.pt")
    print(f"Loss plot saved to:         {loss_plot_path}")
    print(f"Final Train Loss:           {history['train_loss'][-1]:.4f}")
    print(f"Final Val Loss:             {history['val_loss'][-1]:.4f}")
    print("=" * 80 + "\n")

    return os.path.join(t_cfg.checkpoint_dir, "best_model.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train dynamic graph neural network.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--graphs", type=str, default=None, help="Optional path to graph_dataset.pt")
    args = parser.parse_args()

    run_training(config_path=args.config, graph_dataset_path=args.graphs)
