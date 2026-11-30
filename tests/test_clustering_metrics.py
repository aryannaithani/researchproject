"""Unit tests for tactical clustering and unsupervised metrics."""
import pytest
import numpy as np
from src.clustering.clusterer import TacticalClusterer
from src.evaluation.metrics import compute_unsupervised_metrics, compute_external_metrics


def test_kmeans_clustering():
    # 20 samples in 2 distinct 8-dim clusters
    cluster_1 = np.random.normal(loc=-2.0, scale=0.2, size=(10, 8))
    cluster_2 = np.random.normal(loc=2.0, scale=0.2, size=(10, 8))
    embeddings = np.vstack([cluster_1, cluster_2])
    clip_ids = [f"clip_{i}" for i in range(20)]

    clusterer = TacticalClusterer(algorithm="kmeans", num_clusters=2, seed=42)
    labels, analysis = clusterer.cluster(embeddings, clip_ids)

    assert len(labels) == 20
    assert analysis["num_clusters_found"] == 2
    assert "cluster_0" in analysis["cluster_breakdown"]
    assert "cluster_1" in analysis["cluster_breakdown"]
    assert len(analysis["cluster_breakdown"]["cluster_0"]["representative_clips"]) > 0


def test_unsupervised_metrics():
    cluster_1 = np.random.normal(loc=-3.0, scale=0.2, size=(15, 8))
    cluster_2 = np.random.normal(loc=3.0, scale=0.2, size=(15, 8))
    embeddings = np.vstack([cluster_1, cluster_2])
    labels = np.array([0] * 15 + [1] * 15)

    metrics = compute_unsupervised_metrics(embeddings, labels)

    assert metrics["silhouette_score"] is not None
    assert metrics["silhouette_score"] > 0.5  # Well-separated clusters have high silhouette
    assert metrics["davies_bouldin_index"] is not None
    assert metrics["calinski_harabasz_index"] is not None


def test_external_metrics():
    labels = np.array([0, 0, 1, 1])
    gt = np.array(["press", "press", "block", "block"])

    ext_metrics = compute_external_metrics(labels, gt)
    assert ext_metrics["adjusted_rand_index"] == 1.0
    assert ext_metrics["normalized_mutual_info"] == 1.0
