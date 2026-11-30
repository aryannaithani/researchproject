"""Dynamic Graph Construction Module.

Converts timestamped football tracking observations into sequences of
PyTorch Geometric Data snapshots G_t = (V_t, E_t).
"""
import os
import torch
from typing import List, Dict, Any, Optional
import numpy as np
import pandas as pd
from torch_geometric.data import Data

from src.graph.graph_utils import (
    construct_knn_edges,
    construct_distance_edges,
    compute_edge_features,
    compute_edge_weights
)
from src.utils.logger import get_logger

logger = get_logger("graph_builder")


class DynamicGraphBuilder:
    """Constructs dynamic graph sequences from preprocessed football tracking data."""

    def __init__(
        self,
        construction_method: str = "knn",
        knn_k: int = 5,
        distance_threshold: float = 0.25,
        edge_weight_type: str = "gaussian",
        gaussian_sigma: float = 0.15,
        include_ball_features: bool = True
    ):
        """Initializes builder configuration.

        Args:
            construction_method: 'knn' or 'distance'.
            knn_k: Number of neighbours for KNN graphs.
            distance_threshold: Spatial distance threshold for distance graphs.
            edge_weight_type: 'gaussian' or 'inverse'.
            gaussian_sigma: Gaussian kernel bandwidth.
            include_ball_features: Whether to include dist_to_ball in node features.
        """
        self.construction_method = construction_method.lower()
        self.knn_k = knn_k
        self.distance_threshold = distance_threshold
        self.edge_weight_type = edge_weight_type
        self.gaussian_sigma = gaussian_sigma
        self.include_ball_features = include_ball_features

    def build_snapshot(self, frame_df: pd.DataFrame) -> Data:
        """Constructs a single graph snapshot G_t = (V_t, E_t) for one timestamp.

        Args:
            frame_df: DataFrame containing all detected players at one timestamp.

        Returns:
            torch_geometric.data.Data object for the snapshot.
        """
        num_players = len(frame_df)
        if num_players == 0:
            raise ValueError("Cannot construct graph snapshot from empty player frame.")

        # Extract node coordinates
        pos_np = frame_df[["norm_x", "norm_y"]].to_numpy(dtype=np.float32)
        pos = torch.from_numpy(pos_np)

        # Extract velocities
        vel_np = frame_df[["velocity_x", "velocity_y"]].to_numpy(dtype=np.float32)
        vel = torch.from_numpy(vel_np)

        # Extract speed and team
        speed_np = frame_df["speed"].to_numpy(dtype=np.float32)[:, None]
        team_np = frame_df["team_encoded"].to_numpy(dtype=np.float32)[:, None]
        team_tensor = torch.from_numpy(frame_df["team_encoded"].to_numpy(dtype=np.int64))

        # Node features: [norm_x, norm_y, vx, vy, speed, team]
        node_feats = [pos_np, vel_np, speed_np, team_np]

        if self.include_ball_features and "dist_to_ball" in frame_df.columns:
            dist_ball_np = frame_df["dist_to_ball"].to_numpy(dtype=np.float32)[:, None]
            node_feats.append(dist_ball_np)

        x_np = np.concatenate(node_feats, axis=-1)
        x = torch.from_numpy(x_np)

        # Edge construction
        if self.construction_method == "knn":
            edge_index, edge_dists = construct_knn_edges(pos, k=self.knn_k)
        elif self.construction_method == "distance":
            edge_index, edge_dists = construct_distance_edges(pos, threshold=self.distance_threshold)
        else:
            raise ValueError(f"Unknown construction method: {self.construction_method}")

        # Edge features and weights
        edge_attr = compute_edge_features(pos, vel, team_tensor, edge_index, edge_dists)
        edge_weight = compute_edge_weights(edge_dists, weight_type=self.edge_weight_type, sigma=self.gaussian_sigma)

        timestamp_val = float(frame_df["timestamp"].iloc[0])
        clip_id_val = str(frame_df["clip_id"].iloc[0])
        match_id_val = str(frame_df["match_id"].iloc[0])

        snapshot = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            edge_weight=edge_weight,
            pos=pos,
            num_nodes=num_players
        )
        snapshot.timestamp = timestamp_val
        snapshot.clip_id = clip_id_val
        snapshot.match_id = match_id_val

        return snapshot

    def build_clip_sequence(self, clip_df: pd.DataFrame) -> List[Data]:
        """Constructs a temporal sequence of graph snapshots [G_1, ..., G_T] for a clip.

        Args:
            clip_df: Preprocessed DataFrame for a single clip across all timestamps.

        Returns:
            List of Data snapshot objects.
        """
        snapshots = []
        # Sort timestamps chronologically
        unique_timestamps = sorted(clip_df["timestamp"].unique())

        for ts in unique_timestamps:
            frame_df = clip_df[clip_df["timestamp"] == ts]
            if len(frame_df) > 0:
                snapshot = self.build_snapshot(frame_df)
                snapshots.append(snapshot)

        return snapshots

    def build_dataset_graphs(self, processed_df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        """Processes all clips in the dataset into dynamic graph sequences.

        Args:
            processed_df: Full preprocessed DataFrame.

        Returns:
            Dictionary mapping clip_id -> {
                'match_id': match_id,
                'clip_id': clip_id,
                'graph_sequence': [Data, Data, ...],
                'num_timestamps': int,
                'ground_truth': str (if present)
            }
        """
        logger.info("Constructing dynamic graph sequences for all clips...")
        clip_groups = processed_df.groupby("clip_id")
        dataset_graphs = {}

        for clip_id, clip_df in clip_groups:
            match_id = str(clip_df["match_id"].iloc[0])
            gt = str(clip_df["scenario_ground_truth"].iloc[0]) if "scenario_ground_truth" in clip_df.columns else "unknown"
            snapshots = self.build_clip_sequence(clip_df)

            dataset_graphs[clip_id] = {
                "match_id": match_id,
                "clip_id": clip_id,
                "graph_sequence": snapshots,
                "num_timestamps": len(snapshots),
                "ground_truth": gt
            }

        logger.info(f"Built dynamic graph sequences for {len(dataset_graphs)} clips.")
        return dataset_graphs
