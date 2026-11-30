"""
animate_clusters.py
--------------------
Generates an animated GIF for the top representative clip of each tactical
cluster discovered by the ST-GNN pipeline.

Each frame = one dynamic graph snapshot (timestamp t).
Players move across the pitch; interaction edges are redrawn every frame.
Ball position is shown if available.

Output:
    outputs/plots/cluster_animation_cluster_0.gif
    outputs/plots/cluster_animation_cluster_1.gif
    outputs/plots/cluster_animation_cluster_2.gif
    outputs/plots/cluster_animation_cluster_3.gif

Usage:
    .venv/bin/python scripts/animate_clusters.py --config configs/config.yaml
    .venv/bin/python scripts/animate_clusters.py --config configs/config.yaml --fps 4 --dpi 120
"""
import os
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
import argparse
import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
from PIL import Image

# ── ensure project root is on path ──────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("animate_clusters")

# ── pitch drawing helper ─────────────────────────────────────────────────────

TEAM_COLORS = {
    0: ("#1565c0", "Team A"),   # blue  (Away in Metrica)
    1: ("#c62828", "Team B"),   # red   (Home in Metrica)
}
BALL_COLOR   = "#fdd835"
EDGE_COLOR   = "#ffffff"
PITCH_GREEN  = "#2e7d32"


def draw_pitch(ax):
    """Draw regulation football pitch markings on [0,1] x [0,1] axes."""
    ax.add_patch(patches.Rectangle((0, 0), 1.0, 1.0,
                                   fill=True, color=PITCH_GREEN, alpha=0.90, zorder=0))
    ax.add_patch(patches.Rectangle((0.02, 0.02), 0.96, 0.96,
                                   fill=False, color="white", linewidth=1.5, zorder=1))
    ax.plot([0.5, 0.5], [0.02, 0.98], color="white", linewidth=1.5, zorder=1)
    ax.add_patch(patches.Circle((0.5, 0.5), 0.09,
                                fill=False, color="white", linewidth=1.5, zorder=1))
    ax.scatter([0.5], [0.5], color="white", s=12, zorder=1)
    # penalty areas
    ax.add_patch(patches.Rectangle((0.02, 0.22), 0.16, 0.56,
                                   fill=False, color="white", linewidth=1.5, zorder=1))
    ax.add_patch(patches.Rectangle((0.82, 0.22), 0.16, 0.56,
                                   fill=False, color="white", linewidth=1.5, zorder=1))
    # goal boxes
    ax.add_patch(patches.Rectangle((0.02, 0.36), 0.06, 0.28,
                                   fill=False, color="white", linewidth=1.5, zorder=1))
    ax.add_patch(patches.Rectangle((0.92, 0.36), 0.06, 0.28,
                                   fill=False, color="white", linewidth=1.5, zorder=1))


def snapshot_to_image(snapshot, frame_idx: int, total_frames: int,
                       cluster_name: str, clip_id: str,
                       dpi: int = 120) -> Image.Image:
    """Render a single graph snapshot as a PIL Image."""
    pos      = snapshot.pos.cpu().numpy()           # [N, 2]
    x_feats  = snapshot.x.cpu().numpy()             # [N, F]
    ei       = snapshot.edge_index.cpu().numpy()    # [2, E]
    ew       = (snapshot.edge_weight.cpu().numpy()
                if hasattr(snapshot, "edge_weight") and snapshot.edge_weight is not None
                else None)
    ts       = float(snapshot.timestamp) if hasattr(snapshot, "timestamp") else frame_idx

    # Ball coordinates stored as x_feats columns 7+ (norm_ball_x, norm_ball_y)
    # In our processed data: col index in x tensor:
    #   0:norm_x  1:norm_y  2:vel_x  3:vel_y  4:speed  5:team_encoded  6:dist_to_ball
    # Ball position is not stored directly in the graph x — read from mean of closest node
    # We'll recover ball pos from col 6 (dist_to_ball) by noting it's the min-dist node.
    # If unavailable we just skip ball drawing.
    ball_pos = None
    if x_feats.shape[1] >= 7:
        # Use stored dist_to_ball to infer: not directly recoverable without original coords.
        # Instead attempt to read ball from snapshot attribute if added during graph building.
        if hasattr(snapshot, "ball_pos") and snapshot.ball_pos is not None:
            ball_pos = snapshot.ball_pos.cpu().numpy()

    team_ids = x_feats[:, 5].astype(int) if x_feats.shape[1] > 5 else np.zeros(len(pos), dtype=int)

    fig, ax = plt.subplots(figsize=(9, 6), facecolor="#1a1a2e")
    ax.set_facecolor(PITCH_GREEN)

    draw_pitch(ax)

    # ── Edges ─────────────────────────────────────────────────────────────────
    for e in range(ei.shape[1]):
        src, dst = ei[0, e], ei[1, e]
        alpha_v = float(ew[e]) * 0.65 if ew is not None else 0.30
        alpha_v = float(np.clip(alpha_v, 0.05, 0.75))
        ax.plot([pos[src, 0], pos[dst, 0]],
                [pos[src, 1], pos[dst, 1]],
                color=EDGE_COLOR, alpha=alpha_v, linewidth=1.0,
                linestyle="-", zorder=2)

    # ── Players ───────────────────────────────────────────────────────────────
    for tid, (color, label) in TEAM_COLORS.items():
        mask = (team_ids == tid)
        if not mask.any():
            continue
        ax.scatter(pos[mask, 0], pos[mask, 1],
                   color=color, s=200, edgecolors="white",
                   linewidth=1.5, label=label, zorder=4)
        # Player numbers / indices as tiny labels
        for i, flag in enumerate(mask):
            if flag:
                ax.text(pos[i, 0], pos[i, 1] + 0.025,
                        str(i + 1), color="white",
                        fontsize=5.5, ha="center", va="bottom",
                        fontweight="bold", zorder=5)

    # ── Velocity arrows ───────────────────────────────────────────────────────
    if x_feats.shape[1] >= 4:
        vx = x_feats[:, 2]
        vy = x_feats[:, 3]
        scale = 0.006
        for i in range(len(pos)):
            if abs(vx[i]) > 1e-4 or abs(vy[i]) > 1e-4:
                ax.arrow(pos[i, 0], pos[i, 1],
                         vx[i] * scale, vy[i] * scale,
                         color=BALL_COLOR, width=0.003, head_width=0.013,
                         alpha=0.90, zorder=6)

    # ── Ball ──────────────────────────────────────────────────────────────────
    if ball_pos is not None:
        ax.scatter([ball_pos[0]], [ball_pos[1]],
                   color=BALL_COLOR, s=160, edgecolors="black",
                   linewidth=1.5, zorder=7, marker="o", label="Ball")

    # ── Axes & title ──────────────────────────────────────────────────────────
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.set_title(
        f"{cluster_name.upper()} │ {clip_id} │ t={ts:.1f}s  "
        f"[{frame_idx + 1}/{total_frames}]",
        fontsize=10, fontweight="bold",
        color="white", pad=8
    )
    ax.legend(loc="lower right", facecolor="#1b5e20",
              edgecolor="white", labelcolor="white",
              fontsize=8, framealpha=0.80)

    # Progress bar at bottom
    fig.text(0.10, 0.02,
             "█" * int(20 * (frame_idx + 1) / total_frames) +
             "░" * (20 - int(20 * (frame_idx + 1) / total_frames)),
             fontsize=8, color="white", family="monospace")

    fig.patch.set_facecolor("#1a1a2e")
    fig.tight_layout(pad=0.5)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    buf.seek(0)
    img = Image.open(buf).copy()
    buf.close()
    plt.close(fig)
    return img


def build_animation(snapshots, cluster_name: str, clip_id: str,
                    output_path: str, fps: int = 3, dpi: int = 120):
    """Render all snapshots and save as animated GIF."""
    total = len(snapshots)
    logger.info(f"Rendering {total} frames for {cluster_name} ({clip_id}) …")

    frames = []
    for i, snap in enumerate(snapshots):
        img = snapshot_to_image(snap, i, total, cluster_name, clip_id, dpi=dpi)
        frames.append(img)

    if not frames:
        logger.warning(f"No frames generated for {cluster_name}.")
        return

    duration_ms = max(80, int(1000 / fps))   # milliseconds per frame
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,          # loop forever
        optimize=False
    )
    logger.info(f"Saved animation → {output_path}  ({total} frames @ {fps} fps)")


# ── main ─────────────────────────────────────────────────────────────────────

def run_animations(config_path: str, fps: int = 4, dpi: int = 120):
    config = load_config(config_path)
    graphs_path  = os.path.join(config.graph.output_dir, "graph_dataset.pt")
    clusters_dir = config.clustering.clusters_dir
    plots_dir    = config.evaluation.plots_dir

    os.makedirs(plots_dir, exist_ok=True)

    # ── load graph dataset ───────────────────────────────────────────────────
    logger.info(f"Loading graph dataset from {graphs_path} …")
    dataset = torch.load(graphs_path, weights_only=False)

    # ── load cluster summary to get representative clips ────────────────────
    summary_json_path  = os.path.join(clusters_dir, "cluster_summary.json")
    analysis_json_path = os.path.join(clusters_dir, "cluster_analysis.json")
    summary_txt_path   = os.path.join(clusters_dir, "cluster_summary.txt")

    # Try JSON files first; fall back to parsing TXT if neither present
    rep_clips_by_cluster = {}

    json_path = summary_json_path if os.path.exists(summary_json_path) else (
                analysis_json_path if os.path.exists(analysis_json_path) else None)

    if json_path:
        with open(json_path) as f:
            summary = json.load(f)
        breakdown = summary.get("cluster_breakdown", {})
        for c_key, c_val in breakdown.items():
            if c_key == "noise_points":
                continue
            reps = c_val.get("representative_clips", [])
            if reps:
                rep_clips_by_cluster[c_key] = reps[0]
    elif os.path.exists(summary_txt_path):
        # Parse the plaintext summary
        with open(summary_txt_path) as f:
            current_cluster = None
            for line in f:
                line = line.strip()
                if line.startswith("--- CLUSTER_"):
                    current_cluster = line.strip("- ").lower()
                elif line.startswith("Top Representative Clips:") and current_cluster:
                    clips_str = line.split(":", 1)[1].strip()
                    first_clip = clips_str.split(",")[0].strip()
                    rep_clips_by_cluster[current_cluster] = first_clip
    else:
        logger.error("No cluster summary file found. Run cluster.py first.")
        sys.exit(1)

    logger.info(f"Representative clips: {rep_clips_by_cluster}")

    # ── render one animation per cluster ────────────────────────────────────
    for cluster_name, clip_id in sorted(rep_clips_by_cluster.items()):
        if clip_id not in dataset:
            logger.warning(f"Clip {clip_id} not found in graph dataset – skipping.")
            continue

        snapshots = dataset[clip_id]["graph_sequence"]
        out_path  = os.path.join(plots_dir, f"cluster_animation_{cluster_name}.gif")

        build_animation(
            snapshots    = snapshots,
            cluster_name = cluster_name,
            clip_id      = clip_id,
            output_path  = out_path,
            fps          = fps,
            dpi          = dpi
        )

    print("\n" + "=" * 70)
    print("CLUSTER ANIMATIONS GENERATED")
    print("=" * 70)
    for cluster_name in sorted(rep_clips_by_cluster.keys()):
        gif_path = os.path.join(plots_dir, f"cluster_animation_{cluster_name}.gif")
        status   = "✓" if os.path.exists(gif_path) else "✗"
        print(f"  {status}  {cluster_name:12s} → {gif_path}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Animate representative clips per cluster.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--fps",    type=int, default=4,
                        help="Frames per second for the GIF (default: 4)")
    parser.add_argument("--dpi",    type=int, default=120,
                        help="Resolution in DPI per frame (default: 120)")
    args = parser.parse_args()
    run_animations(config_path=args.config, fps=args.fps, dpi=args.dpi)
