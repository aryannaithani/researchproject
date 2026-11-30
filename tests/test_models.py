"""Unit tests for GNN, pooling, temporal GRU, and ST-GNN architectures."""
import pytest
import torch
from torch_geometric.data import Data

from src.models.spatial_encoder import SpatialGraphEncoder
from src.models.temporal_encoder import GraphPooling, TemporalGRUEncoder
from src.models.projection_head import ProjectionHead
from src.models.stgnn import SpatioTemporalGNN
from src.training.contrastive_loss import NTXentLoss


def create_dummy_snapshot(num_nodes=10, node_dim=7, edge_dim=6):
    x = torch.randn(num_nodes, node_dim)
    # Complete or random directed edges
    src = torch.randint(0, num_nodes, (20,))
    dst = torch.randint(0, num_nodes, (20,))
    edge_index = torch.stack([src, dst], dim=0)
    edge_attr = torch.randn(20, edge_dim)
    edge_weight = torch.rand(20)
    snap = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, edge_weight=edge_weight, pos=x[:, :2], num_nodes=num_nodes)
    snap.timestamp = 0.0
    return snap


def test_spatial_encoders():
    snap = create_dummy_snapshot()

    # Test GAT
    gat_encoder = SpatialGraphEncoder(node_in_dim=7, edge_in_dim=6, hidden_dim=32, gnn_type="GAT", heads=2)
    h_gat = gat_encoder(snap.x, snap.edge_index, edge_attr=snap.edge_attr)
    assert h_gat.shape == (10, 32)

    # Test GraphSAGE
    sage_encoder = SpatialGraphEncoder(node_in_dim=7, edge_in_dim=6, hidden_dim=32, gnn_type="GraphSAGE")
    h_sage = sage_encoder(snap.x, snap.edge_index)
    assert h_sage.shape == (10, 32)


def test_graph_pooling():
    h = torch.randn(10, 32)

    # Attention pooling
    attn_pool = GraphPooling(in_dim=32, pooling_type="attention")
    z_attn = attn_pool(h)
    assert z_attn.shape == (1, 32)

    # Mean pooling
    mean_pool = GraphPooling(in_dim=32, pooling_type="mean")
    z_mean = mean_pool(h)
    assert z_mean.shape == (1, 32)


def test_stgnn_end_to_end_forward():
    # Create batch of 3 clips, each with 4 snapshots
    batch_sequences = []
    for _ in range(3):
        seq = [create_dummy_snapshot(num_nodes=10) for _ in range(4)]
        batch_sequences.append(seq)

    model = SpatioTemporalGNN(
        node_in_dim=7,
        edge_in_dim=6,
        gnn_hidden_dim=32,
        gnn_num_layers=2,
        gnn_type="GAT",
        gnn_heads=2,
        pooling_type="attention",
        temporal_hidden_dim=64,
        temporal_num_layers=1,
        projection_hidden_dim=64,
        embedding_dim=32
    )

    z_proj, z_clip = model(batch_sequences)

    # Check batch shapes
    assert z_proj.shape == (3, 32)
    assert z_clip.shape == (3, 64)

    # Check that projected embeddings are L2 normalized to unit sphere
    norms = torch.norm(z_proj, p=2, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


def test_contrastive_loss():
    criterion = NTXentLoss(temperature=0.1)

    z1 = torch.randn(4, 32)
    z2 = torch.randn(4, 32)

    loss = criterion(z1, z2)
    assert loss.item() > 0.0

    # Ensure identical views produce low loss
    loss_identical = criterion(z1, z1)
    assert loss_identical.item() < loss.item()
