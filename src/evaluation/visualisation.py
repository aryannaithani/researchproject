"""Visualisation Pipeline for Dynamic Football Graph Analysis.

Generates:
1. Loss curves (training & validation).
2. Cluster distribution bar plots.
3. PCA and t-SNE 2D projections of tactical embeddings.
4. Pitch tactical snapshot graphs (players as nodes, interaction edges, velocity vectors).
"""
import os
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from typing import List, Dict, Any, Optional
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from torch_geometric.data import Data

from src.utils.logger import get_logger

logger = get_logger("visualisation")


def plot_loss_curves(history: Dict[str, List[float]], output_path: str = "outputs/plots/loss_curve.png"):
    """Plots training and validation contrastive loss curves over epochs."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    epochs = history.get("epoch", list(range(1, len(history["train_loss"]) + 1)))

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="Train NT-Xent Loss", color="#1f77b4", linewidth=2)
    if "val_loss" in history and len(history["val_loss"]) > 0:
        plt.plot(epochs, history["val_loss"], label="Val NT-Xent Loss", color="#ff7f0e", linewidth=2, linestyle="--")

    plt.title("Self-Supervised Dynamic Graph Contrastive Training Loss", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch", fontsize=10)
    plt.ylabel("NT-Xent Loss", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    logger.info(f"Saved loss curve plot to: {output_path}")


def plot_cluster_distribution(labels: np.ndarray, output_path: str = "outputs/plots/cluster_distribution.png"):
    """Plots bar chart of clip counts per discovered tactical cluster."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    unique_labels, counts = np.unique(labels, return_counts=True)

    labels_str = [f"Cluster {l}" if l != -1 else "Noise (-1)" for l in unique_labels]
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))

    plt.figure(figsize=(7, 4.5))
    bars = plt.bar(labels_str, counts, color=colors, edgecolor="black", alpha=0.85)

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.2, int(yval), ha="center", va="bottom", fontweight="bold")

    plt.title("Tactical Cluster Size Distribution", fontsize=12, fontweight="bold")
    plt.xlabel("Cluster Group", fontsize=10)
    plt.ylabel("Number of Clips", fontsize=10)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    logger.info(f"Saved cluster distribution plot to: {output_path}")


def plot_embeddings_2d(
    embeddings: np.ndarray,
    labels: np.ndarray,
    output_path: str = "outputs/plots/embeddings_2d.png",
    method: str = "pca",
    seed: int = 42
):
    """Generates 2D dimensionality reduction projection of clip embeddings."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    num_samples = len(embeddings)

    if method.lower() == "tsne":
        perp = min(5, max(1, num_samples - 1))
        reducer = TSNE(n_components=2, perplexity=perp, random_state=seed)
        coords_2d = reducer.fit_transform(embeddings)
        title = f"t-SNE Projection of Tactical Clip Embeddings (Perplexity={perp})"
    else:
        reducer = PCA(n_components=2, random_state=seed)
        coords_2d = reducer.fit_transform(embeddings)
        var_ratio = reducer.explained_variance_ratio_
        title = f"PCA Projection of Tactical Clip Embeddings (Exp Var: {var_ratio[0]*100:.1f}%, {var_ratio[1]*100:.1f}%)"

    unique_labels = sorted(list(np.unique(labels)))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(unique_labels), 1)))

    plt.figure(figsize=(8, 6))
    for idx, l in enumerate(unique_labels):
        mask = (labels == l)
        label_name = f"Cluster {l}" if l != -1 else "Noise (-1)"
        plt.scatter(
            coords_2d[mask, 0],
            coords_2d[mask, 1],
            label=label_name,
            color=colors[idx],
            s=80,
            edgecolors="black",
            alpha=0.85
        )

    plt.title(title, fontsize=12, fontweight="bold")
    plt.xlabel("Component 1", fontsize=10)
    plt.ylabel("Component 2", fontsize=10)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    logger.info(f"Saved 2D embedding plot to: {output_path}")


def draw_pitch_markings(ax, pitch_scale: float = 1.0):
    """Draws regulation football pitch outlines on matplotlib axes."""
    # Scale: coords in [0, 1] range
    # Pitch border
    ax.add_patch(patches.Rectangle((0, 0), 1.0, 1.0, fill=True, color="#2e7d32", alpha=0.88, zorder=0))
    ax.add_patch(patches.Rectangle((0.02, 0.02), 0.96, 0.96, fill=False, color="white", linewidth=1.5, zorder=1))

    # Halfway line
    ax.plot([0.5, 0.5], [0.02, 0.98], color="white", linewidth=1.5, zorder=1)

    # Center circle
    center_circle = patches.Circle((0.5, 0.5), 0.09, fill=False, color="white", linewidth=1.5, zorder=1)
    ax.add_patch(center_circle)
    ax.scatter([0.5], [0.5], color="white", s=15, zorder=1)

    # Penalty areas (Left and Right)
    # Left 16m box: x in [0.02, 0.18], y in [0.22, 0.78]
    ax.add_patch(patches.Rectangle((0.02, 0.22), 0.16, 0.56, fill=False, color="white", linewidth=1.5, zorder=1))
    # Right 16m box: x in [0.82, 0.98], y in [0.22, 0.78]
    ax.add_patch(patches.Rectangle((0.82, 0.22), 0.16, 0.56, fill=False, color="white", linewidth=1.5, zorder=1))

    # Goal boxes
    ax.add_patch(patches.Rectangle((0.02, 0.36), 0.06, 0.28, fill=False, color="white", linewidth=1.5, zorder=1))
    ax.add_patch(patches.Rectangle((0.92, 0.36), 0.06, 0.28, fill=False, color="white", linewidth=1.5, zorder=1))


def plot_pitch_snapshot(
    snapshot: Data,
    output_path: str,
    title: str = "Tactical Snapshot Dynamic Graph",
    show_velocities: bool = True
):
    """Plots a dynamic graph snapshot on a football pitch with nodes, edges, and velocity arrows."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    pos = snapshot.pos.cpu().numpy()  # [N, 2]
    edge_index = snapshot.edge_index.cpu().numpy()  # [2, E]
    weights = snapshot.edge_weight.cpu().numpy() if hasattr(snapshot, "edge_weight") and snapshot.edge_weight is not None else None
    x_feats = snapshot.x.cpu().numpy()

    fig, ax = plt.subplots(figsize=(10, 6.5))
    draw_pitch_markings(ax)

    # Draw dynamic interaction edges
    num_edges = edge_index.shape[1]
    if num_edges > 0:
        for e in range(num_edges):
            src, dst = edge_index[0, e], edge_index[1, e]
            alpha_val = float(weights[e]) * 0.7 if weights is not None else 0.35
            alpha_val = min(max(alpha_val, 0.05), 0.8)
            ax.plot(
                [pos[src, 0], pos[dst, 0]],
                [pos[src, 1], pos[dst, 1]],
                color="#ffffff",
                alpha=alpha_val,
                linewidth=1.2,
                linestyle="-",
                zorder=2
            )

    # Node positions and teams: column 5 is team_encoded
    team_ids = x_feats[:, 5] if x_feats.shape[1] > 5 else np.zeros(len(pos))

    team_a_mask = (team_ids == 0)
    team_b_mask = (team_ids == 1)

    # Plot Team A players (Blue)
    ax.scatter(
        pos[team_a_mask, 0], pos[team_a_mask, 1],
        color="#1565c0", s=180, edgecolors="white", linewidth=1.5,
        label="Team A", zorder=3
    )

    # Plot Team B players (Red)
    ax.scatter(
        pos[team_b_mask, 0], pos[team_b_mask, 1],
        color="#c62828", s=180, edgecolors="white", linewidth=1.5,
        label="Team B", zorder=3
    )

    # Plot velocity arrows
    if show_velocities and x_feats.shape[1] >= 4:
        vx = x_feats[:, 2]
        vy = x_feats[:, 3]
        scale_arrow = 0.005  # visual scaling factor
        for i in range(len(pos)):
            ax.arrow(
                pos[i, 0], pos[i, 1],
                vx[i] * scale_arrow, vy[i] * scale_arrow,
                color="#ffeb3b", width=0.003, head_width=0.015,
                alpha=0.85, zorder=4
            )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    ax.axis("off")

    timestamp_str = f"Timestamp: {snapshot.timestamp:.1f}s" if hasattr(snapshot, "timestamp") else ""
    ax.set_title(f"{title} | {timestamp_str}", fontsize=11, fontweight="bold", pad=10)
    ax.legend(loc="lower right", facecolor="#2e7d32", edgecolor="white", labelcolor="white")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    logger.info(f"Saved pitch snapshot to: {output_path}")
