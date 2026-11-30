"""Graph-Level Pooling and Temporal GRU Encoder.

Aggregates node embeddings into snapshot graph embeddings z_t, and encodes
temporal evolution across timestamps into a unified clip-level representation z_clip.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List


class GraphPooling(nn.Module):
    """Pools node embeddings of snapshot G_t into graph embedding z_t."""

    def __init__(self, in_dim: int, pooling_type: str = "attention"):
        """Initializes pooling layer.

        Args:
            in_dim: Dimensionality of node embeddings.
            pooling_type: 'attention' or 'mean'.
        """
        super().__init__()
        self.pooling_type = pooling_type.lower()
        if self.pooling_type == "attention":
            self.attn_net = nn.Sequential(
                nn.Linear(in_dim, in_dim // 2),
                nn.Tanh(),
                nn.Linear(in_dim // 2, 1)
            )

    def forward(self, h: torch.Tensor, batch: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Pools [N, in_dim] node embeddings into [1, in_dim] graph embedding.

        Args:
            h: [N, in_dim] node embeddings.
            batch: Optional batch assignment tensor.

        Returns:
            z_t: [1, in_dim] or [B, in_dim] graph-level representation.
        """
        if self.pooling_type == "mean":
            return torch.mean(h, dim=0, keepdim=True)
        elif self.pooling_type == "attention":
            # Compute unnormalized attention scores
            scores = self.attn_net(h)  # [N, 1]
            weights = F.softmax(scores, dim=0)  # [N, 1]
            z_t = torch.sum(weights * h, dim=0, keepdim=True)  # [1, in_dim]
            return z_t
        else:
            raise ValueError(f"Unknown pooling type: {self.pooling_type}")


class TemporalGRUEncoder(nn.Module):
    """Encodes sequence of graph embeddings [z_1, ..., z_T] using GRU."""

    def __init__(
        self,
        in_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = False
    ):
        """Initializes the temporal GRU.

        Args:
            in_dim: Dimensionality of graph snapshot embedding z_t.
            hidden_dim: GRU hidden state dimensionality.
            num_layers: Number of stacked GRU layers.
            dropout: Dropout probability between GRU layers.
            bidirectional: Whether to run bidirectional GRU.
        """
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.gru = nn.GRU(
            input_size=in_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional
        )

        out_dim = hidden_dim * self.num_directions
        # Optional self-attention aggregation over time
        self.temporal_attn = nn.Sequential(
            nn.Linear(out_dim, out_dim // 2),
            nn.Tanh(),
            nn.Linear(out_dim // 2, 1)
        )

    def forward(self, z_seq: torch.Tensor) -> torch.Tensor:
        """Forward pass over sequence of graph snapshot representations.

        Args:
            z_seq: [B, T, in_dim] tensor of snapshot representations.

        Returns:
            z_clip: [B, hidden_dim * num_directions] fixed-size clip representation.
        """
        # gru_out: [B, T, hidden_dim * num_directions]
        # h_n: [num_layers * num_directions, B, hidden_dim]
        gru_out, h_n = self.gru(z_seq)

        # Attentive aggregation over temporal dimension T
        # scores: [B, T, 1]
        attn_scores = self.temporal_attn(gru_out)
        attn_weights = F.softmax(attn_scores, dim=1)

        z_clip = torch.sum(attn_weights * gru_out, dim=1)  # [B, out_dim]
        return z_clip
