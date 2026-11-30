"""Tactical Explainability and Spatial Cluster Interpretation.

Quantifies geometric spatial characteristics across discovered clusters:
- Team compactness & spread (longitudinal and lateral dimensions).
- Average inter-player distances (intra-team and inter-team).
- Distance to nearest opponent (defensive proximity / pressure intensity).
- Mean team speeds and movement vectors.
"""
import os
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, List

from src.utils.logger import get_logger

logger = get_logger("explainability")


class TacticalExplainer:
    """Analyzes and compares geometric tactical patterns across clusters."""

    def __init__(self, pitch_length: float = 105.0, pitch_width: float = 68.0):
        self.pitch_length = pitch_length
        self.pitch_width = pitch_width

    def analyze_clip(self, clip_df: pd.DataFrame) -> Dict[str, float]:
        """Calculates spatial and kinematic statistics for one clip."""
        # Convert normalized coords back to pitch meters if needed, or use raw x, y
        x = clip_df["x"].to_numpy()
        y = clip_df["y"].to_numpy()
        team = clip_df["team_encoded"].to_numpy()
        speed = clip_df["speed"].to_numpy()

        team_0_mask = (team == 0)
        team_1_mask = (team == 1)

        # Team longitudinal and lateral spreads (m)
        t0_x_spread = float(x[team_0_mask].max() - x[team_0_mask].min()) if team_0_mask.any() else 0.0
        t0_y_spread = float(y[team_0_mask].max() - y[team_0_mask].min()) if team_0_mask.any() else 0.0
        t1_x_spread = float(x[team_1_mask].max() - x[team_1_mask].min()) if team_1_mask.any() else 0.0
        t1_y_spread = float(y[team_1_mask].max() - y[team_1_mask].min()) if team_1_mask.any() else 0.0

        # Mean speeds
        mean_speed = float(np.mean(speed)) if len(speed) > 0 else 0.0
        t0_speed = float(np.mean(speed[team_0_mask])) if team_0_mask.any() else 0.0
        t1_speed = float(np.mean(speed[team_1_mask])) if team_1_mask.any() else 0.0

        # Centroids of teams
        t0_cx = float(np.mean(x[team_0_mask])) if team_0_mask.any() else 0.0
        t1_cx = float(np.mean(x[team_1_mask])) if team_1_mask.any() else 0.0
        inter_centroid_dist = abs(t0_cx - t1_cx)

        # Opponent proximity per timestamp
        opp_dists = []
        for ts, frame in clip_df.groupby("timestamp"):
            f_t0 = frame[frame["team_encoded"] == 0][["x", "y"]].to_numpy()
            f_t1 = frame[frame["team_encoded"] == 1][["x", "y"]].to_numpy()
            if len(f_t0) > 0 and len(f_t1) > 0:
                # Pairwise distances between team 0 and team 1
                diff = f_t0[:, None, :] - f_t1[None, :, :]
                d = np.linalg.norm(diff, axis=-1)
                # Min distance for each team 0 player to an opponent
                min_d = np.min(d, axis=1)
                opp_dists.extend(min_d.tolist())

        mean_opp_dist = float(np.mean(opp_dists)) if opp_dists else 0.0

        return {
            "team_a_x_spread": round(t0_x_spread, 2),
            "team_a_y_spread": round(t0_y_spread, 2),
            "team_b_x_spread": round(t1_x_spread, 2),
            "team_b_y_spread": round(t1_y_spread, 2),
            "overall_mean_speed": round(mean_speed, 2),
            "team_a_speed": round(t0_speed, 2),
            "team_b_speed": round(t1_speed, 2),
            "inter_team_centroid_dx": round(inter_centroid_dist, 2),
            "mean_opponent_proximity": round(mean_opp_dist, 2)
        }

    def explain_clusters(
        self,
        processed_df: pd.DataFrame,
        cluster_assignments_df: pd.DataFrame,
        output_dir: str = "outputs/reports"
    ) -> Dict[str, Any]:
        """Compares spatial organization across clusters."""
        os.makedirs(output_dir, exist_ok=True)
        merged = processed_df.merge(cluster_assignments_df, on="clip_id", how="inner")

        cluster_summaries = {}
        unique_clusters = sorted(list(cluster_assignments_df["cluster_label"].unique()))

        for c_id in unique_clusters:
            if c_id == -1:
                continue
            c_clips = cluster_assignments_df[cluster_assignments_df["cluster_label"] == c_id]["clip_id"].unique()
            c_metrics = []
            for clip_id in c_clips:
                clip_data = merged[merged["clip_id"] == clip_id]
                m = self.analyze_clip(clip_data)
                c_metrics.append(m)

            c_df = pd.DataFrame(c_metrics)
            summary_stats = {
                "num_clips": len(c_clips),
                "avg_speed_m_s": float(c_df["overall_mean_speed"].mean()),
                "avg_opponent_distance_m": float(c_df["mean_opponent_proximity"].mean()),
                "team_a_longitudinal_spread_m": float(c_df["team_a_x_spread"].mean()),
                "team_a_lateral_spread_m": float(c_df["team_a_y_spread"].mean()),
                "team_b_longitudinal_spread_m": float(c_df["team_b_x_spread"].mean()),
                "inter_team_distance_m": float(c_df["inter_team_centroid_dx"].mean())
            }
            cluster_summaries[f"cluster_{c_id}"] = summary_stats

        # Save to JSON
        json_path = os.path.join(output_dir, "tactical_explainability_report.json")
        with open(json_path, "w") as f:
            json.dump(cluster_summaries, f, indent=2)

        # Save readable summary table
        txt_path = os.path.join(output_dir, "tactical_explainability_report.txt")
        with open(txt_path, "w") as f:
            f.write("=" * 90 + "\n")
            f.write("TACTICAL INTERPRETATION & CLUSTER SPATIAL COMPARISON\n")
            f.write("=" * 90 + "\n\n")
            f.write("Comparative Spatial & Kinematic Profile Across Learned Clusters:\n")
            f.write("-" * 90 + "\n")
            header = f"{'Cluster':<12} | {'Clips':<6} | {'Speed(m/s)':<11} | {'Opp Dist(m)':<12} | {'Team A Spread (X)':<18} | {'Inter-Team Dist(m)':<18}\n"
            f.write(header)
            f.write("-" * 90 + "\n")

            for c_name, stats in cluster_summaries.items():
                row = (
                    f"{c_name:<12} | {stats['num_clips']:<6} | "
                    f"{stats['avg_speed_m_s']:<11.2f} | {stats['avg_opponent_distance_m']:<12.2f} | "
                    f"{stats['team_a_longitudinal_spread_m']:<18.2f} | {stats['inter_team_distance_m']:<18.2f}\n"
                )
                f.write(row)
            f.write("-" * 90 + "\n\n")
            f.write("Interpretation Notes:\n")
            f.write("  - Opponent Distance indicates defensive compactness/pressure intensity.\n")
            f.write("  - Speed reflects transition velocity (e.g. counter-attacks vs static positional play).\n")
            f.write("  - Longitudinal & lateral spreads indicate spatial compactness and width.\n")
            f.write("=" * 90 + "\n")

        logger.info(f"Saved tactical explainability report to: {json_path} and {txt_path}")
        return cluster_summaries
