"""Unit tests for graph construction and spatial utilities."""
import pytest
import torch
import numpy as np
import pandas as pd
from torch_geometric.data import Data

from src.graph.graph_utils import (
    construct_knn_edges,
    construct_distance_edges,
    compute_edge_features,
    compute_edge_weights
)
from src.graph.graph_builder import DynamicGraphBuilder


def test_knn_edges_and_no_self_loops():
    # 5 nodes on 2D plane
    pos = torch.tensor([
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [10.0, 10.0],
        [10.0, 11.0]
    ], dtype=torch.float32)

    k = 2
    edge_index, dists = construct_knn_edges(pos, k=k)

    # 5 nodes * 2 neighbours = 10 directed edges
    assert edge_index.size(0) == 2
    assert edge_index.size(1) == 10

    # Ensure no self-loops: source != target
    assert (edge_index[0] != edge_index[1]).all()


def test_distance_edges():
    pos = torch.tensor([
        [0.0, 0.0],
        [0.1, 0.0],
        [5.0, 5.0]
    ], dtype=torch.float32)

    threshold = 0.5
    edge_index, dists = construct_distance_edges(pos, threshold=threshold)

    # Only node 0 and node 1 are within 0.5 distance (mutual 2 edges)
    assert edge_index.size(1) == 2
    assert set(edge_index[0].tolist()) == {0, 1}


def test_dynamic_graph_builder_snapshot():
    records = [
        {"norm_x": 0.2, "norm_y": 0.3, "velocity_x": 1.0, "velocity_y": 0.5, "speed": 1.12, "team_encoded": 0, "timestamp": 0.0, "clip_id": "c1", "match_id": "m1", "dist_to_ball": 0.1},
        {"norm_x": 0.4, "norm_y": 0.5, "velocity_x": -0.5, "velocity_y": 0.2, "speed": 0.54, "team_encoded": 1, "timestamp": 0.0, "clip_id": "c1", "match_id": "m1", "dist_to_ball": 0.3},
        {"norm_x": 0.6, "norm_y": 0.7, "velocity_x": 0.0, "velocity_y": 0.0, "speed": 0.0, "team_encoded": 0, "timestamp": 0.0, "clip_id": "c1", "match_id": "m1", "dist_to_ball": 0.5}
    ]
    frame_df = pd.DataFrame(records)

    builder = DynamicGraphBuilder(construction_method="knn", knn_k=2)
    snapshot = builder.build_snapshot(frame_df)

    assert isinstance(snapshot, Data)
    assert snapshot.num_nodes == 3
    assert snapshot.x.size(0) == 3
    assert snapshot.x.size(1) == 7  # norm_x, norm_y, vx, vy, speed, team, dist_to_ball
    assert snapshot.edge_index.size(1) == 6  # 3 nodes * 2 neighbours
    assert snapshot.edge_attr.size(1) == 6
    assert snapshot.edge_weight.size(0) == 6
