"""Spatial Graph Neural Network Encoder.

Processes static snapshot graphs G_t using GATv2 or GraphSAGE to learn
player-level spatial interaction representations.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, SAGEConv
from typing import Optional


class SpatialGraphEncoder(nn.Module):
    """GNN for encoding spatial player interactions at snapshot timestamp t."""

    def __init__(
        self,
        node_in_dim: int = 7,
        edge_in_dim: int = 6,
        hidden_dim: int = 64,
        num_layers: int = 2,
        gnn_type: str = "GAT",
        heads: int = 4,
        dropout: float = 0.1
    ):
        """Initializes the spatial encoder.

        Args:
            node_in_dim: Input dimensionality of player node features.
            edge_in_dim: Input dimensionality of pairwise edge features.
            hidden_dim: Target hidden feature size.
            num_layers: Number of message-passing GNN layers.
            gnn_type: 'GAT' (uses GATv2) or 'GraphSAGE'.
            heads: Number of attention heads for GAT.
            dropout: Dropout probability.
        """
        super().__init__()
        self.gnn_type = gnn_type.upper()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.dropout = dropout

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        if self.gnn_type == "GAT":
            # Layer 1: node_in_dim -> hidden_dim (split over heads)
            out_per_head = hidden_dim // heads
            self.convs.append(
                GATv2Conv(
                    in_channels=node_in_dim,
                    out_channels=out_per_head,
                    heads=heads,
                    edge_dim=edge_in_dim,
                    concat=True,
                    dropout=dropout
                )
            )
            self.norms.append(nn.LayerNorm(hidden_dim))

            # Subsequent layers
            for _ in range(num_layers - 1):
                self.convs.append(
                    GATv2Conv(
                        in_channels=hidden_dim,
                        out_channels=out_per_head,
                        heads=heads,
                        edge_dim=edge_in_dim,
                        concat=True,
                        dropout=dropout
                    )
                )
                self.norms.append(nn.LayerNorm(hidden_dim))

        elif self.gnn_type == "GRAPHSAGE":
            # Edge projection to enrich node features before SAGE
            self.edge_proj = nn.Linear(edge_in_dim, node_in_dim)
            self.convs.append(SAGEConv(in_channels=node_in_dim, out_channels=hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))

            for _ in range(num_layers - 1):
                self.convs.append(SAGEConv(in_channels=hidden_dim, out_channels=hidden_dim))
                self.norms.append(nn.LayerNorm(hidden_dim))
        else:
            raise ValueError(f"Unsupported GNN type: {gnn_type}. Choose 'GAT' or 'GraphSAGE'.")

        self.act = nn.ELU() if self.gnn_type == "GAT" else nn.ReLU()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        edge_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass over a single snapshot graph.

        Args:
            x: [N, node_in_dim] node feature matrix.
            edge_index: [2, E] edge connectivity.
            edge_attr: [E, edge_in_dim] edge features.
            edge_weight: [E] optional proximity edge weights.

        Returns:
            h: [N, hidden_dim] player node embeddings.
        """
        h = x

        for i in range(self.num_layers):
            if self.gnn_type == "GAT":
                h_new = self.convs[i](h, edge_index, edge_attr=edge_attr)
            else:  # GraphSAGE
                h_new = self.convs[i](h, edge_index)

            h = self.norms[i](h_new)
            h = self.act(h)
            h = F.dropout(h, p=self.dropout, training=self.training)

        return h
