"""Tactical-Preserving Graph Sequence Augmentations for Contrastive Learning.

Applies domain-aware spatial, kinematic, and temporal transformations
while strictly preserving team identities and underlying tactical structures.
"""
import copy
import random
import torch
from typing import List, Tuple, Optional
from torch_geometric.data import Data


class TacticalGraphAugmentor:
    """Generates stochastic tactical views of dynamic graph sequences."""

    def __init__(
        self,
        coord_noise_std: float = 0.015,
        feature_mask_prob: float = 0.10,
        temporal_subsample_ratio: float = 0.85,
        timestamp_drop_prob: float = 0.05
    ):
        """Initializes augmentation hyperparameters.

        Args:
            coord_noise_std: Std dev of Gaussian perturbation added to normalized coordinates.
            feature_mask_prob: Probability of zeroing out kinematic features (velocity/speed).
            temporal_subsample_ratio: Minimum ratio of consecutive frames retained in temporal crop.
            timestamp_drop_prob: Probability of randomly dropping individual timestamps.
        """
        self.coord_noise_std = coord_noise_std
        self.feature_mask_prob = feature_mask_prob
        self.temporal_subsample_ratio = temporal_subsample_ratio
        self.timestamp_drop_prob = timestamp_drop_prob

    def augment_snapshot(self, snapshot: Data) -> Data:
        """Applies spatial coordinate perturbation and feature masking to a single snapshot.

        Preserves:
        - Player nodes and team assignments.
        - Graph topology (edge_index).
        """
        aug_data = copy.copy(snapshot)
        x = snapshot.x.clone()

        # 1. Coordinate perturbation (columns 0:2 are normalized x, y)
        if self.coord_noise_std > 0:
            noise = torch.randn_like(x[:, :2]) * self.coord_noise_std
            x[:, :2] = torch.clamp(x[:, :2] + noise, 0.0, 1.0)

        # 2. Random kinematic feature masking (columns 2:5 are vx, vy, speed)
        if self.feature_mask_prob > 0:
            mask = torch.rand(x.size(0), 3, device=x.device) > self.feature_mask_prob
            x[:, 2:5] = x[:, 2:5] * mask.float()

        aug_data.x = x

        # Edge features: update if present
        if hasattr(snapshot, "edge_attr") and snapshot.edge_attr is not None:
            edge_attr = snapshot.edge_attr.clone()
            if self.coord_noise_std > 0:
                # Add tiny perturbation to relative distance & displacement
                edge_noise = torch.randn_like(edge_attr[:, :3]) * (self.coord_noise_std * 0.5)
                edge_attr[:, :3] = edge_attr[:, :3] + edge_noise
            aug_data.edge_attr = edge_attr

        return aug_data

    def augment_sequence(self, graph_sequence: List[Data]) -> List[Data]:
        """Applies temporal cropping and timestamp dropout across the clip sequence.

        Args:
            graph_sequence: Original sequence of snapshot Data objects.

        Returns:
            Augmented sequence of snapshot Data objects.
        """
        T = len(graph_sequence)
        if T <= 4:
            # Sequence too short to crop or drop frames
            return [self.augment_snapshot(s) for s in graph_sequence]

        # 1. Temporal cropping: select random continuous sub-window
        min_len = max(4, int(round(T * self.temporal_subsample_ratio)))
        crop_len = random.randint(min_len, T)
        start_idx = random.randint(0, T - crop_len)
        cropped_seq = graph_sequence[start_idx : start_idx + crop_len]

        # 2. Random timestamp dropout
        retained_seq = []
        for snapshot in cropped_seq:
            if random.random() > self.timestamp_drop_prob or len(retained_seq) == 0:
                retained_seq.append(snapshot)

        # Ensure at least 3 timestamps remain
        if len(retained_seq) < 3:
            retained_seq = cropped_seq

        # 3. Apply snapshot-level spatial augmentations
        aug_seq = [self.augment_snapshot(s) for s in retained_seq]
        return aug_seq

    def get_two_views(self, graph_sequence: List[Data]) -> Tuple[List[Data], List[Data]]:
        """Generates two distinct stochastic views of the same football clip."""
        view_1 = self.augment_sequence(graph_sequence)
        view_2 = self.augment_sequence(graph_sequence)
        return view_1, view_2
