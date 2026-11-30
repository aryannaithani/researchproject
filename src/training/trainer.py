"""Training Engine for Self-Supervised Spatiotemporal GNN.

Handles contrastive representation training, match-based evaluation,
early stopping, and checkpoint management.
"""
import os
import json
import torch
import torch.optim as optim
from typing import Dict, Any, List, Optional
from torch.utils.data import DataLoader

from src.models.stgnn import SpatioTemporalGNN
from src.training.augmentations import TacticalGraphAugmentor
from src.training.contrastive_loss import NTXentLoss
from src.data.dataset import FootballClipGraphDataset, graph_sequence_collate
from src.utils.logger import get_logger

logger = get_logger("trainer")


class STGNNTrainer:
    """Trainer orchestrating self-supervised representation learning."""

    def __init__(
        self,
        model: SpatioTemporalGNN,
        train_dataset: FootballClipGraphDataset,
        val_dataset: FootballClipGraphDataset,
        batch_size: int = 8,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0001,
        temperature: float = 0.1,
        patience: int = 10,
        checkpoint_dir: str = "outputs/checkpoints",
        augmentor: Optional[TacticalGraphAugmentor] = None,
        device: Optional[str] = None
    ):
        self.device = self._select_device(device)
        self.model = model.to(self.device)
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.batch_size = batch_size
        self.patience = patience
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

        self.augmentor = augmentor or TacticalGraphAugmentor()
        self.criterion = NTXentLoss(temperature=temperature)

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=graph_sequence_collate
        )

        self.val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=graph_sequence_collate
        ) if len(val_dataset) > 0 else None

        self.history = {"train_loss": [], "val_loss": [], "epoch": []}

    def _select_device(self, req_device: Optional[str]) -> torch.device:
        if req_device and req_device != "auto":
            return torch.device(req_device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def train_epoch(self) -> float:
        """Trains for one full epoch over the dataset."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for batch in self.train_loader:
            graph_sequences = batch["graph_sequences"]
            batch_size = len(graph_sequences)
            if batch_size < 2:
                # Contrastive learning requires at least 2 samples in batch
                continue

            # Generate View 1 and View 2 via domain-preserving augmentations
            view_1_seqs = []
            view_2_seqs = []
            for seq in graph_sequences:
                v1, v2 = self.augmentor.get_two_views(seq)
                view_1_seqs.append(v1)
                view_2_seqs.append(v2)

            self.optimizer.zero_grad()

            # Forward pass both views
            z1_proj, _ = self.model(view_1_seqs)
            z2_proj, _ = self.model(view_2_seqs)

            # Compute NT-Xent contrastive loss
            loss = self.criterion(z1_proj, z2_proj)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def evaluate(self) -> float:
        """Evaluates contrastive loss on the validation partition."""
        if not self.val_loader or len(self.val_dataset) == 0:
            return 0.0

        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch in self.val_loader:
            graph_sequences = batch["graph_sequences"]
            if len(graph_sequences) < 2:
                continue

            view_1_seqs = []
            view_2_seqs = []
            for seq in graph_sequences:
                v1, v2 = self.augmentor.get_two_views(seq)
                view_1_seqs.append(v1)
                view_2_seqs.append(v2)

            z1_proj, _ = self.model(view_1_seqs)
            z2_proj, _ = self.model(view_2_seqs)

            loss = self.criterion(z1_proj, z2_proj)
            total_loss += loss.item()
            num_batches += 1

        return total_loss / max(num_batches, 1)

    def fit(self, num_epochs: int = 30) -> Dict[str, Any]:
        """Runs the complete training loop with early stopping."""
        logger.info(f"Starting ST-GNN training on device: {self.device} for {num_epochs} epochs")
        best_val_loss = float("inf")
        epochs_no_improve = 0
        best_checkpoint_path = os.path.join(self.checkpoint_dir, "best_model.pt")

        for epoch in range(1, num_epochs + 1):
            train_loss = self.train_epoch()
            val_loss = self.evaluate() if self.val_loader else train_loss

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["epoch"].append(epoch)

            logger.info(
                f"Epoch [{epoch:02d}/{num_epochs:02d}] "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}"
            )

            # Checkpoint best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_no_improve = 0
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "val_loss": val_loss,
                    "train_loss": train_loss
                }, best_checkpoint_path)
                logger.info(f"  -> Saved best model checkpoint (Val Loss: {val_loss:.4f})")
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    logger.info(f"Early stopping triggered after {epoch} epochs (patience: {self.patience})")
                    break

        # Save last checkpoint
        last_checkpoint_path = os.path.join(self.checkpoint_dir, "last_model.pt")
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "val_loss": val_loss,
            "train_loss": train_loss
        }, last_checkpoint_path)

        # Save training history JSON
        history_path = os.path.join(self.checkpoint_dir, "training_history.json")
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)

        # Reload best weights
        if os.path.exists(best_checkpoint_path):
            checkpoint = torch.load(best_checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            logger.info(f"Loaded best checkpoint from epoch {checkpoint['epoch']}")

        return self.history
