"""Evaluation Metrics for Unsupervised Tactical Clustering.

Computes intrinsic unsupervised cluster validation metrics:
- Silhouette Score
- Davies-Bouldin Index
- Calinski-Harabasz Index
And optional external validation metrics when ground-truth labels are available.
"""
from typing import Dict, Any, Optional
import numpy as np
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)

from src.utils.logger import get_logger

logger = get_logger("metrics")


def compute_unsupervised_metrics(embeddings: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
    """Computes unsupervised clustering quality metrics.

    Args:
        embeddings: [N, D] array of clip representations.
        labels: [N] array of cluster assignments.

    Returns:
        Dictionary of computed metric values.
    """
    metrics = {
        "silhouette_score": None,
        "davies_bouldin_index": None,
        "calinski_harabasz_index": None,
        "valid_clusters": 0
    }

    # Filter out noise points (-1 in DBSCAN) for metric computation
    mask = labels != -1
    clean_embeds = embeddings[mask]
    clean_labels = labels[mask]

    unique_labels = np.unique(clean_labels)
    n_clusters = len(unique_labels)
    metrics["valid_clusters"] = int(n_clusters)

    # Metrics require at least 2 distinct clusters and fewer than N samples
    if 2 <= n_clusters < len(clean_embeds):
        try:
            sil = float(silhouette_score(clean_embeds, clean_labels, metric="euclidean"))
            metrics["silhouette_score"] = round(sil, 4)
        except Exception as e:
            logger.warning(f"Could not compute Silhouette Score: {e}")

        try:
            db = float(davies_bouldin_score(clean_embeds, clean_labels))
            metrics["davies_bouldin_index"] = round(db, 4)
        except Exception as e:
            logger.warning(f"Could not compute Davies-Bouldin Index: {e}")

        try:
            ch = float(calinski_harabasz_score(clean_embeds, clean_labels))
            metrics["calinski_harabasz_index"] = round(ch, 4)
        except Exception as e:
            logger.warning(f"Could not compute Calinski-Harabasz Index: {e}")
    else:
        logger.warning(
            f"Insufficient valid clusters ({n_clusters}) for cluster metric computation."
        )

    return metrics


def compute_external_metrics(labels: np.ndarray, ground_truths: np.ndarray) -> Dict[str, Any]:
    """Computes external evaluation metrics against ground-truth labels if present.

    Used ONLY for validation check; never utilized during representation learning.
    """
    metrics = {
        "adjusted_rand_index": None,
        "normalized_mutual_info": None
    }
    if ground_truths is None or len(ground_truths) == 0:
        return metrics

    # Filter out noise points if any
    mask = labels != -1
    if mask.sum() < 2:
        return metrics

    c_labels = labels[mask]
    c_gt = ground_truths[mask]

    try:
        ari = float(adjusted_rand_score(c_gt, c_labels))
        metrics["adjusted_rand_index"] = round(ari, 4)
    except Exception as e:
        logger.warning(f"Could not compute ARI: {e}")

    try:
        nmi = float(normalized_mutual_info_score(c_gt, c_labels))
        metrics["normalized_mutual_info"] = round(nmi, 4)
    except Exception as e:
        logger.warning(f"Could not compute NMI: {e}")

    return metrics
