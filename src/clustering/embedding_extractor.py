"""Embedding Extraction Module.

Passes all dynamic clip graph sequences through the trained ST-GNN encoder
to generate and store fixed-dimensional tactical clip representations.
"""
import os
import torch
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List, Optional
from torch_geometric.data import Data

from src.models.stgnn import SpatioTemporalGNN
from src.utils.logger import get_logger

logger = get_logger("embedding_extractor")


class EmbeddingExtractor:
    """Extracts clip-level tactical embeddings using trained ST-GNN."""

    def __init__(self, model: SpatioTemporalGNN, device: Optional[torch.device] = None):
        self.device = device or next(model.parameters()).device
        self.model = model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def extract_all(self, dataset_graphs: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
        """Extracts embeddings for every clip in the graph dataset.

        Args:
            dataset_graphs: Dict mapping clip_id -> clip dictionary.

        Returns:
            DataFrame with columns:
            ['clip_id', 'match_id', 'num_timestamps', 'ground_truth', 'embedding', ...]
        """
        logger.info(f"Extracting embeddings for {len(dataset_graphs)} clips...")
        records = []

        for clip_id, item in dataset_graphs.items():
            graph_seq = item["graph_sequence"]
            match_id = item["match_id"]
            gt = item.get("ground_truth", "unknown")

            # Extract representation: [1, D]
            z_proj, z_clip = self.model([graph_seq])
            embedding_vec = z_clip.squeeze(0).cpu().numpy()
            proj_vec = z_proj.squeeze(0).cpu().numpy()

            record = {
                "clip_id": clip_id,
                "match_id": match_id,
                "num_timestamps": len(graph_seq),
                "ground_truth": gt,
                "raw_embedding": embedding_vec,
                "proj_embedding": proj_vec
            }
            records.append(record)

        df = pd.DataFrame(records)
        logger.info(f"Successfully extracted embeddings. Dimensionality: {len(records[0]['raw_embedding'])}")
        return df

    def save_embeddings(self, df: pd.DataFrame, output_dir: str = "outputs/embeddings") -> Tuple[str, str]:
        """Saves extracted embeddings to CSV and NPY."""
        os.makedirs(output_dir, exist_ok=True)

        # Save numpy matrix of embeddings
        embed_matrix = np.stack(df["raw_embedding"].values)
        npy_path = os.path.join(output_dir, "clip_embeddings.npy")
        np.save(npy_path, embed_matrix)

        # Save metadata CSV (without storing giant vector inline, or with first 5 dims)
        meta_df = df[["clip_id", "match_id", "num_timestamps", "ground_truth"]].copy()
        meta_path = os.path.join(output_dir, "clip_metadata.csv")
        meta_df.to_csv(meta_path, index=False)

        logger.info(f"Saved embeddings matrix to {npy_path} and metadata to {meta_path}")
        return npy_path, meta_path
