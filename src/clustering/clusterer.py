"""Tactical Clustering and Pattern Discovery Module.

Applies unsupervised clustering (K-Means and DBSCAN) on clip-level embeddings,
computes cluster statistics, centroids, and identifies representative clips.
"""
import os
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List, Optional
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances

from src.utils.logger import get_logger

logger = get_logger("clusterer")


class TacticalClusterer:
    """Performs unsupervised clustering on learned football tactical embeddings."""

    def __init__(
        self,
        algorithm: str = "kmeans",
        num_clusters: int = 4,
        dbscan_eps: float = 0.5,
        dbscan_min_samples: int = 3,
        seed: int = 42
    ):
        self.algorithm = algorithm.lower()
        self.num_clusters = num_clusters
        self.dbscan_eps = dbscan_eps
        self.dbscan_min_samples = dbscan_min_samples
        self.seed = seed

    def cluster(self, embeddings: np.ndarray, clip_ids: List[str]) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Fits clustering model on clip embeddings.

        Args:
            embeddings: [N, D] array of clip representations.
            clip_ids: List of N corresponding clip identifiers.

        Returns:
            Tuple of:
            - cluster_labels: [N] array of integer cluster assignments.
            - cluster_analysis: Dictionary containing comprehensive cluster metrics.
        """
        num_samples = len(embeddings)
        if num_samples == 0:
            raise ValueError("Cannot cluster empty embedding array.")

        if self.algorithm == "kmeans":
            # Adjust num_clusters if samples < requested clusters
            effective_k = min(self.num_clusters, num_samples)
            clusterer = KMeans(
                n_clusters=effective_k,
                random_state=self.seed,
                n_init=10
            )
            labels = clusterer.fit_predict(embeddings)
            centroids = clusterer.cluster_centers_

        elif self.algorithm == "dbscan":
            clusterer = DBSCAN(
                eps=self.dbscan_eps,
                min_samples=self.dbscan_min_samples,
                metric="euclidean"
            )
            labels = clusterer.fit_predict(embeddings)
            # Compute empirical centroids for DBSCAN clusters (excluding noise -1)
            unique_labels = [l for l in np.unique(labels) if l != -1]
            centroids = np.zeros((len(unique_labels), embeddings.shape[1]))
            for idx, l in enumerate(unique_labels):
                centroids[idx] = embeddings[labels == l].mean(axis=0)
        else:
            raise ValueError(f"Unsupported clustering algorithm: {self.algorithm}")

        # Perform cluster analysis
        analysis = self._analyze_clusters(embeddings, labels, clip_ids, centroids)
        return labels, analysis

    def _analyze_clusters(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        clip_ids: List[str],
        centroids: np.ndarray
    ) -> Dict[str, Any]:
        """Calculates cluster statistics, within-cluster similarity, and representative clips."""
        clip_ids_arr = np.array(clip_ids)
        unique_labels = sorted(list(np.unique(labels)))

        cluster_info = {}
        for l in unique_labels:
            mask = (labels == l)
            cluster_embeds = embeddings[mask]
            cluster_clips = clip_ids_arr[mask]
            size = int(mask.sum())

            if l == -1:
                # Noise points in DBSCAN
                cluster_info["noise_points"] = {
                    "cluster_id": -1,
                    "count": size,
                    "clips": list(cluster_clips)
                }
                continue

            centroid = cluster_embeds.mean(axis=0)

            # Distances to centroid
            dists = euclidean_distances(cluster_embeds, centroid.reshape(1, -1)).flatten()
            # Cosine similarities to centroid
            cos_sims = cosine_similarity(cluster_embeds, centroid.reshape(1, -1)).flatten()

            # Rank clips by proximity to centroid
            ranked_indices = np.argsort(dists)
            top_k_indices = ranked_indices[:min(5, size)]
            representative_clips = list(cluster_clips[top_k_indices])

            cluster_info[f"cluster_{l}"] = {
                "cluster_id": int(l),
                "count": size,
                "percentage": float(size / len(embeddings) * 100.0),
                "mean_distance_to_centroid": float(dists.mean()),
                "mean_cosine_similarity": float(cos_sims.mean()),
                "representative_clips": representative_clips,
                "all_clips": list(cluster_clips)
            }

        return {
            "algorithm": self.algorithm,
            "total_clips": len(embeddings),
            "num_clusters_found": len([l for l in unique_labels if l != -1]),
            "cluster_breakdown": cluster_info,
            "centroids": centroids.tolist() if len(centroids) > 0 else []
        }

    def save_cluster_results(
        self,
        clip_ids: List[str],
        labels: np.ndarray,
        analysis: Dict[str, Any],
        output_dir: str = "outputs/clusters",
        ground_truths: Optional[List[str]] = None
    ) -> Tuple[str, str]:
        """Saves cluster assignments CSV and analysis JSON."""
        os.makedirs(output_dir, exist_ok=True)

        res_df = pd.DataFrame({
            "clip_id": clip_ids,
            "cluster_label": labels
        })
        if ground_truths is not None:
            res_df["ground_truth_scenario"] = ground_truths

        csv_path = os.path.join(output_dir, "cluster_assignments.csv")
        res_df.to_csv(csv_path, index=False)

        json_path = os.path.join(output_dir, "cluster_analysis.json")
        with open(json_path, "w") as f:
            json.dump(analysis, f, indent=2)

        txt_path = os.path.join(output_dir, "cluster_summary.txt")
        with open(txt_path, "w") as f:
            f.write("=" * 80 + "\n")
            f.write("TACTICAL CLUSTER ANALYSIS SUMMARY\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Clustering Algorithm:        {analysis['algorithm'].upper()}\n")
            f.write(f"Total Clips Clustered:       {analysis['total_clips']}\n")
            f.write(f"Active Clusters Formed:      {analysis['num_clusters_found']}\n\n")

            for c_key, c_val in analysis["cluster_breakdown"].items():
                if c_key == "noise_points":
                    f.write(f"Noise Points (Label -1):   Count={c_val['count']}\n\n")
                    continue
                f.write(f"--- {c_key.upper()} ---\n")
                f.write(f"  Clips count:               {c_val['count']} ({c_val['percentage']:.1f}%)\n")
                f.write(f"  Within-Cluster Cosine Sim: {c_val['mean_cosine_similarity']:.4f}\n")
                f.write(f"  Mean Distance to Centroid: {c_val['mean_distance_to_centroid']:.4f}\n")
                f.write(f"  Top Representative Clips:  {', '.join(c_val['representative_clips'])}\n\n")

            f.write("=" * 80 + "\n")

        logger.info(f"Saved cluster results to {csv_path}, {json_path}, and {txt_path}")
        return csv_path, json_path
