"""Homography application and bounding-box coordinate helpers."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

DEFAULT_PITCH_LENGTH_CM = 12000.0
DEFAULT_PITCH_WIDTH_CM = 7000.0


def bottom_center_from_boxes(boxes: np.ndarray) -> np.ndarray:
    """Return bottom-centre ``(x, y)`` coordinates for ``(N, 4)`` xyxy boxes."""
    arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if arr.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)
    x = (arr[:, 0] + arr[:, 2]) / 2.0
    y = arr[:, 3]
    return np.stack([x, y], axis=1)


def bottom_center_from_stub(stub: dict) -> np.ndarray:
    """Return bottom-centre ``(N, 2)`` pixel points from a detection stub dict."""
    x = (np.asarray(stub["x1"]) + np.asarray(stub["x2"])) / 2.0
    y = np.asarray(stub["y2"])
    return np.stack([x, y], axis=1).astype(np.float64)


def resolve_pitch_dimensions_cm(
    length_override: Optional[float] = None,
    width_override: Optional[float] = None,
) -> Tuple[float, float]:
    """Return ``(length_cm, width_cm)`` matching ``SoccerPitchConfiguration``."""
    if length_override is not None and width_override is not None:
        return float(length_override), float(width_override)
    try:
        from sports.configs.soccer import SoccerPitchConfiguration

        cfg = SoccerPitchConfiguration()
        length = float(length_override) if length_override is not None else float(cfg.length)
        width = float(width_override) if width_override is not None else float(cfg.width)
        return length, width
    except Exception:
        return (
            float(length_override) if length_override is not None else DEFAULT_PITCH_LENGTH_CM,
            float(width_override) if width_override is not None else DEFAULT_PITCH_WIDTH_CM,
        )


def apply_homography(points: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography ``m`` to an ``(N, 2)`` array of points."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] == 0:
        return pts.reshape(0, 2)
    homogeneous = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
    transformed = homogeneous @ np.asarray(m, dtype=np.float64).T
    denom = transformed[:, 2:3]
    denom[np.abs(denom) < 1e-12] = 1e-12
    return transformed[:, :2] / denom


def frame_homography(pitch_stub: dict, frame_index: int) -> Optional[np.ndarray]:
    """Look up the homography matrix for a single frame index."""
    frames = np.asarray(pitch_stub["frame"])
    idx = np.where(frames == frame_index)[0]
    if idx.size == 0:
        return None
    pos = int(idx[0])
    if "valid" in pitch_stub and not bool(pitch_stub["valid"][pos]):
        return None
    return np.asarray(pitch_stub["H"][pos], dtype=np.float64)


def transform_points_per_frame(
    points_per_frame: np.ndarray,
    pitch_stub: dict,
) -> np.ndarray:
    """Transform a ``(T, 2)`` pixel track to pitch coordinates."""
    pts = np.asarray(points_per_frame, dtype=np.float64).reshape(-1, 2)
    out = np.full_like(pts, np.nan)
    for t in range(pts.shape[0]):
        if np.isnan(pts[t]).any():
            continue
        m = frame_homography(pitch_stub, t)
        if m is None:
            continue
        out[t] = apply_homography(pts[t][None, :], m)[0]
    return out


def transform_rows(
    points: np.ndarray,
    frames: np.ndarray,
    pitch_stub: dict,
) -> np.ndarray:
    """Transform an ``(N, 2)`` array of pixel points, each tagged with its frame index."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    frames = np.asarray(frames)
    out = np.full_like(pts, np.nan)
    for f in np.unique(frames):
        m = frame_homography(pitch_stub, int(f))
        if m is None:
            continue
        rows = np.where(frames == f)[0]
        valid = ~np.isnan(pts[rows]).any(axis=1)
        if valid.any():
            out[rows[valid]] = apply_homography(pts[rows[valid]], m)
    return out
