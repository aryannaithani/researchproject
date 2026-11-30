"""Spatiotemporal Graph Neural Network (ST-GNN) for Football Tactical Analysis.

End-to-end architecture combining:
1. Spatial GNN encoder (GATv2 or GraphSAGE)
2. Graph-level pooling (Attention or Mean)
3. Temporal GRU encoder
4. Contrastive projection head
"""
import torch
import torch.nn as nn
from typing import List, Dict, Any, Tuple, Optional
from torch_geometric.data import Data

from src.models.spatial_encoder import SpatialGraphEncoder
from src.models.temporal_encoder import GraphPooling, TemporalGRUEncoder
from src.models.projection_head import ProjectionHead


class SpatioTemporalGNN(nn.Module):
    """Spatiotemporal Graph Neural Network for football dynamic interaction learning."""

    def __init__(
        self,
        node_in_dim: int = 7,
        edge_in_dim: int = 6,
        gnn_hidden_dim: int = 64,
        gnn_num_layers: int = 2,
        gnn_type: str = "GAT",
        gnn_heads: int = 4,
        gnn_dropout: float = 0.1,
        pooling_type: str = "attention",
        temporal_hidden_dim: int = 128,
        temporal_num_layers: int = 2,
        temporal_dropout: float = 0.1,
        temporal_bidirectional: bool = False,
        projection_hidden_dim: int = 128,
        embedding_dim: int = 64
    ):
        super().__init__()
        # Stage 1: Spatial Graph Encoder
        self.spatial_encoder = SpatialGraphEncoder(
            node_in_dim=node_in_dim,
            edge_in_dim=edge_in_dim,
            hidden_dim=gnn_hidden_dim,
            num_layers=gnn_num_layers,
            gnn_type=gnn_type,
            heads=gnn_heads,
            dropout=gnn_dropout
        )

        # Stage 2: Graph-Level Pooling
        self.graph_pooling = GraphPooling(
            in_dim=gnn_hidden_dim,
            pooling_type=pooling_type
        )

        # Stage 3: Temporal GRU Encoder
        self.temporal_encoder = TemporalGRUEncoder(
            in_dim=gnn_hidden_dim,
            hidden_dim=temporal_hidden_dim,
            num_layers=temporal_num_layers,
            dropout=temporal_dropout,
            bidirectional=temporal_bidirectional
        )

        temporal_out_dim = temporal_hidden_dim * (2 if temporal_bidirectional else 1)

        # Stage 4: Projection Head
        self.projection_head = ProjectionHead(
            in_dim=temporal_out_dim,
            hidden_dim=projection_hidden_dim,
            out_dim=embedding_dim
        )

    def encode_clip(self, graph_sequence: List[Data]) -> torch.Tensor:
        """Encodes one clip graph sequence [G_1, ..., G_T] into representation vector.

        Args:
            graph_sequence: List of Data objects representing dynamic snapshots.

        Returns:
            z_clip: [1, temporal_out_dim] clip representation tensor.
        """
        device = next(self.parameters()).device
        snapshot_embeddings = []

        for snapshot in graph_sequence:
            x = snapshot.x.to(device)
            edge_index = snapshot.edge_index.to(device)
            edge_attr = snapshot.edge_attr.to(device) if hasattr(snapshot, "edge_attr") and snapshot.edge_attr is not None else None
            edge_weight = snapshot.edge_weight.to(device) if hasattr(snapshot, "edge_weight") and snapshot.edge_weight is not None else None

            # Spatial node embeddings: [N, gnn_hidden_dim]
            h_nodes = self.spatial_encoder(x, edge_index, edge_attr=edge_attr, edge_weight=edge_weight)

            # Pool to single snapshot embedding: [1, gnn_hidden_dim]
            z_t = self.graph_pooling(h_nodes)
            snapshot_embeddings.append(z_t)

        # Stack into sequence tensor: [1, T, gnn_hidden_dim]
        z_seq = torch.cat(snapshot_embeddings, dim=0).unsqueeze(0)

        # Temporal aggregation: [1, temporal_out_dim]
        z_clip = self.temporal_encoder(z_seq)
        return z_clip

    def forward(self, batch_graph_sequences: List[List[Data]]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for a batch of clip graph sequences.

        Args:
            batch_graph_sequences: List of clip sequences (length B).

        Returns:
            Tuple of:
            - z_proj: [B, embedding_dim] contrastive projection vectors.
            - z_clip: [B, temporal_out_dim] raw clip representations.
        """
        clip_embeddings = []
        for graph_seq in batch_graph_sequences:
            z_c = self.encode_clip(graph_seq)
            clip_embeddings.append(z_c)

        z_clips = torch.cat(clip_embeddings, dim=0)  # [B, temporal_out_dim]
        z_proj = self.projection_head(z_clips)       # [B, embedding_dim]

        return z_proj, z_clips

    @torch.no_grad()
    def extract_clip_embeddings(self, batch_graph_sequences: List[List[Data]]) -> torch.Tensor:
        """Extracts fixed clip-level embeddings for downstream clustering."""
        self.eval()
        _, z_clips = self.forward(batch_graph_sequences)
        return z_clips
