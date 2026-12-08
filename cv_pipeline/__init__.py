"""Computer Vision Football Tracking & Analytics Pipeline.

Two-pass modular pipeline that extracts player, ball, and pitch homography
tracks from broadcast or tactical match video (Pass 1) and computes metric
pitch analytics, annotated video overlays, heatmaps, and 25-column Metrica-style
tracking CSVs compatible with the ST-GNN tactical clustering pipeline (Pass 2).
"""

from __future__ import annotations

from .config import Config
from .pipeline import build_pass1, main, run_pass2

__version__ = "0.5.0"

__all__ = [
    "__version__",
    "Config",
    "build_pass1",
    "run_pass2",
    "main",
]
