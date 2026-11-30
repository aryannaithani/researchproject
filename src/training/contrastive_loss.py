"""NT-Xent (Normalized Temperature-scaled Cross Entropy) Loss.

Self-supervised objective for optimizing similarity between augmented views
of the same clip while contrasting against all negative samples in the batch.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class NTXentLoss(nn.Module):
    """Normalized Temperature-scaled Cross Entropy Loss (SimCLR/Tactic dynamic adaptation)."""

    def __init__(self, temperature: float = 0.1):
        """Initializes contrastive loss.

        Args:
            temperature: Softmax scaling temperature parameter (tau).
        """
        super().__init__()
        self.temperature = temperature

    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        """Computes NT-Xent loss across two views of a batch.

        Args:
            z_i: [B, D] Projected embeddings from View 1.
            z_j: [B, D] Projected embeddings from View 2.

        Returns:
            loss: Scalar tensor representing contrastive cross-entropy loss.
        """
        device = z_i.device
        batch_size = z_i.size(0)

        # L2-normalize representations
        z_i = F.normalize(z_i, p=2, dim=-1)
        z_j = F.normalize(z_j, p=2, dim=-1)

        # Concatenate into [2B, D]
        representations = torch.cat([z_i, z_j], dim=0)

        # Pairwise cosine similarities: [2B, 2B]
        sim_matrix = torch.matmul(representations, representations.T) / self.temperature

        # Create self-similarity mask to exclude diagonal (self-loops)
        mask = torch.eye(2 * batch_size, dtype=torch.bool, device=device)
        sim_matrix.masked_fill_(mask, -1e9)

        # Positive target indices:
        # For item k in [0, B-1], positive is k + B
        # For item k in [B, 2B-1], positive is k - B
        pos_targets = torch.cat([
            torch.arange(batch_size, 2 * batch_size, device=device),
            torch.arange(0, batch_size, device=device)
        ])

        loss = F.cross_entropy(sim_matrix, pos_targets)
        return loss
