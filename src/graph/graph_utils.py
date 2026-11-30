"""Graph computation utilities for sports spatial tracking."""
import torch
import numpy as np
from typing import Tuple, Optional


def compute_pairwise_distances(pos: torch.Tensor) -> torch.Tensor:
    """Computes full pairwise Euclidean distance matrix for N points.

    Args:
        pos: [N, 2] tensor of 2D coordinates.

    Returns:
        [N, N] pairwise distance matrix.
    """
    diff = pos.unsqueeze(1) - pos.unsqueeze(0)  # [N, N, 2]
    dist = torch.norm(diff, dim=-1)             # [N, N]
    return dist


def construct_knn_edges(pos: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Constructs directed k-nearest-neighbour edges excluding self-loops.

    Args:
        pos: [N, 2] coordinates tensor.
        k: Number of nearest neighbours per node.

    Returns:
        edge_index: [2, E] LongTensor
        distances: [E] FloatTensor of corresponding edge lengths
    """
    num_nodes = pos.size(0)
    if num_nodes <= 1:
        # Trivial single-node graph: no edges
        edge_index = torch.empty((2, 0), dtype=torch.long)
        distances = torch.empty((0,), dtype=torch.float32)
        return edge_index, distances

    # k cannot exceed available other nodes (num_nodes - 1)
    effective_k = min(k, num_nodes - 1)

    dist_matrix = compute_pairwise_distances(pos)  # [N, N]
    # Set diagonal (self-distance) to infinity to exclude self-loops
    dist_matrix.fill_diagonal_(float("inf"))

    # Top-k smallest distances
    topk_dist, topk_idx = torch.topk(dist_matrix, k=effective_k, dim=1, largest=False)

    source_nodes = torch.arange(num_nodes, device=pos.device).unsqueeze(1).expand(-1, effective_k).reshape(-1)
    target_nodes = topk_idx.reshape(-1)
    edge_distances = topk_dist.reshape(-1)

    edge_index = torch.stack([source_nodes, target_nodes], dim=0)
    return edge_index, edge_distances


def construct_distance_edges(pos: torch.Tensor, threshold: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Constructs edges between players within a Euclidean distance threshold.

    Args:
        pos: [N, 2] coordinates tensor.
        threshold: Max distance for edge connection.

    Returns:
        edge_index: [2, E] LongTensor
        distances: [E] FloatTensor
    """
    num_nodes = pos.size(0)
    if num_nodes <= 1:
        return torch.empty((2, 0), dtype=torch.long), torch.empty((0,), dtype=torch.float32)

    dist_matrix = compute_pairwise_distances(pos)
    # Mask out self-loops
    dist_matrix.fill_diagonal_(float("inf"))

    mask = dist_matrix <= threshold
    source_nodes, target_nodes = torch.nonzero(mask, as_tuple=True)
    edge_distances = dist_matrix[source_nodes, target_nodes]

    edge_index = torch.stack([source_nodes, target_nodes], dim=0)
    return edge_index, edge_distances


def compute_edge_features(
    pos: torch.Tensor,
    vel: torch.Tensor,
    team: torch.Tensor,
    edge_index: torch.Tensor,
    edge_distances: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Computes spatial, kinematic, and tactical edge features.

    Features per edge (u -> v):
    - Euclidean distance: ||p_v - p_u||
    - Relative dx: (x_v - x_u)
    - Relative dy: (y_v - y_u)
    - Relative velocity x: (vx_v - vx_u)
    - Relative velocity y: (vy_v - vy_u)
    - Same team indicator: 1.0 if team_u == team_v else 0.0

    Args:
        pos: [N, 2] coordinates.
        vel: [N, 2] velocities.
        team: [N] team indicators.
        edge_index: [2, E] edge tensor.
        edge_distances: Optional precomputed distances [E].

    Returns:
        edge_attr: [E, 6] edge feature matrix.
    """
    if edge_index.size(1) == 0:
        return torch.empty((0, 6), dtype=torch.float32)

    src, dst = edge_index[0], edge_index[1]

    d_pos = pos[dst] - pos[src]  # [E, 2]
    if edge_distances is None:
        dist = torch.norm(d_pos, dim=-1, keepdim=True)
    else:
        dist = edge_distances.unsqueeze(-1)

    d_vel = vel[dst] - vel[src]  # [E, 2]
    same_team = (team[src] == team[dst]).float().unsqueeze(-1)  # [E, 1]

    edge_attr = torch.cat([dist, d_pos, d_vel, same_team], dim=-1)
    return edge_attr


def compute_edge_weights(distances: torch.Tensor, weight_type: str = "gaussian", sigma: float = 0.15) -> torch.Tensor:
    """Computes edge scalar weights based on spatial proximity."""
    if distances.numel() == 0:
        return torch.empty((0,), dtype=torch.float32)

    if weight_type == "gaussian":
        # Proximity weight: closer players have weight near 1.0
        weights = torch.exp(- (distances ** 2) / (2.0 * (sigma ** 2) + 1e-6))
    elif weight_type == "inverse":
        weights = 1.0 / (1.0 + distances)
    else:
        weights = torch.ones_like(distances)

    return weights
