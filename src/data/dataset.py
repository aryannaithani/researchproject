"""PyTorch Dataset and match-based data splitting for football graph sequences."""
import random
from typing import List, Dict, Any, Tuple, Optional
import torch
from torch.utils.data import Dataset

from src.utils.logger import get_logger

logger = get_logger("dataset")


class FootballClipGraphDataset(Dataset):
    """PyTorch Dataset wrapping dynamic football graph sequences."""

    def __init__(self, clip_data_list: List[Dict[str, Any]]):
        """Initializes dataset with a list of clip graph dictionaries.

        Args:
            clip_data_list: List of dictionaries with keys:
                'clip_id', 'match_id', 'graph_sequence', 'num_timestamps', 'ground_truth'
        """
        self.clip_data_list = clip_data_list

    def __len__(self) -> int:
        return len(self.clip_data_list)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.clip_data_list[idx]


def split_by_match(
    dataset_graphs: Dict[str, Dict[str, Any]],
    train_ratio: float = 0.8,
    seed: int = 42
) -> Tuple[FootballClipGraphDataset, FootballClipGraphDataset]:
    """Splits clips by match_id to prevent data leakage between train and val.

    Args:
        dataset_graphs: Dict mapping clip_id -> clip dictionary.
        train_ratio: Proportion of matches assigned to train partition.
        seed: Random seed for partition reproducibility.

    Returns:
        (train_dataset, val_dataset)
    """
    rng = random.Random(seed)
    all_clips = list(dataset_graphs.values())

    # Group clips by match_id
    matches_to_clips = {}
    for clip in all_clips:
        m_id = clip["match_id"]
        matches_to_clips.setdefault(m_id, []).append(clip)

    unique_matches = sorted(list(matches_to_clips.keys()))
    rng.shuffle(unique_matches)

    num_train_matches = max(1, int(round(len(unique_matches) * train_ratio)))
    if num_train_matches >= len(unique_matches) and len(unique_matches) > 1:
        num_train_matches = len(unique_matches) - 1

    train_matches = set(unique_matches[:num_train_matches])
    val_matches = set(unique_matches[num_train_matches:])

    train_clips = [clip for m in train_matches for clip in matches_to_clips[m]]
    val_clips = [clip for m in val_matches for clip in matches_to_clips[m]]

    logger.info(
        f"Match-based Split: {len(train_matches)} train matches ({len(train_clips)} clips), "
        f"{len(val_matches)} val matches ({len(val_clips)} clips)"
    )

    return FootballClipGraphDataset(train_clips), FootballClipGraphDataset(val_clips)


def graph_sequence_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Custom collator for dynamic graph sequences.

    Returns:
        Dictionary containing:
        - 'graph_sequences': list of list of Data objects [batch_size][num_timestamps]
        - 'clip_ids': list of str
        - 'match_ids': list of str
        - 'ground_truths': list of str
    """
    return {
        "graph_sequences": [item["graph_sequence"] for item in batch],
        "clip_ids": [item["clip_id"] for item in batch],
        "match_ids": [item["match_id"] for item in batch],
        "ground_truths": [item.get("ground_truth", "unknown") for item in batch]
    }
