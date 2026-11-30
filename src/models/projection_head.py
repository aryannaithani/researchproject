"""Projection Head for Self-Supervised Contrastive Learning.

Projects high-level clip representations into a lower-dimensional normalized
hypersphere suitable for NT-Xent contrastive loss computation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    """Two-layer MLP projection head with LayerNorm and L2 normalization."""

    def __init__(self, in_dim: int = 128, hidden_dim: int = 128, out_dim: int = 64):
        """Initializes projection head.

        Args:
            in_dim: Input dimensionality from temporal encoder.
            hidden_dim: Intermediate hidden dimension.
            out_dim: Output embedding dimension for contrastive learning.
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Projects and normalizes embeddings.

        Args:
            x: [B, in_dim] clip-level representation.

        Returns:
            p: [B, out_dim] unit-normalized representation on hypersphere.
        """
        p = self.net(x)
        p = F.normalize(p, p=2, dim=-1)
        return p
