"""Temporal smoothing utilities for homographies and metric tracks."""

from __future__ import annotations

import numpy as np


def nan_moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """NaN-aware trailing moving average along axis 0 for 1D or 2D arrays."""
    arr = np.asarray(values, dtype=np.float64)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[:, None]

    n, d = arr.shape
    if n == 0:
        return arr[:, 0] if was_1d else arr

    valid = ~np.isnan(arr)
    filled = np.where(valid, arr, 0.0)

    prefix = np.vstack([np.zeros((1, d)), np.cumsum(filled, axis=0)])
    counts = np.vstack([np.zeros((1, d)), np.cumsum(valid.astype(np.float64), axis=0)])

    idx = np.arange(n)
    start = np.maximum(0, idx - max(1, int(window)) + 1)
    sums = prefix[idx + 1] - prefix[start]
    cnts = counts[idx + 1] - counts[start]
    out = np.where(cnts > 0, sums / np.maximum(cnts, 1.0), np.nan)
    return out[:, 0] if was_1d else out


class HomographySmoother:
    """Moving-average smoothing of per-frame pitch homography matrices."""

    def __init__(self, window: int = 5) -> None:
        self.window = max(1, int(window))

    def run(self, pitch: dict) -> dict:
        H = np.asarray(pitch["H"], dtype=np.float64).copy()
        valid = np.asarray(pitch["valid"], dtype=bool)
        smoothed = H.copy()

        for pos in range(H.shape[0]):
            if not valid[pos]:
                continue
            start = max(0, pos - self.window + 1)
            window_idx = [k for k in range(start, pos + 1) if valid[k]]
            if window_idx:
                smoothed[pos] = np.mean(H[window_idx], axis=0)

        out = dict(pitch)
        out["H"] = smoothed
        return out


class TrackSmoother:
    """Moving-average smoothing of tracked metric positions."""

    def __init__(self, window: int = 5) -> None:
        self.window = max(1, int(window))

    def smooth(
        self,
        frames: np.ndarray,
        tracker_ids: np.ndarray,
        xy: np.ndarray,
        window: int | None = None,
    ) -> np.ndarray:
        """Smooth an ``(N, 2)`` metric position table independently per ``tracker_id``."""
        w = self.window if window is None else max(1, int(window))
        frames = np.asarray(frames)
        tracker_ids = np.asarray(tracker_ids)
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        out = xy.copy()

        for tid in np.unique(tracker_ids):
            rows = np.where(tracker_ids == tid)[0]
            rows = rows[np.argsort(frames[rows])]
            if rows.size:
                out[rows] = nan_moving_average(xy[rows], w)
        return out

    def smooth_single(self, xy: np.ndarray, window: int | None = None) -> np.ndarray:
        """Smooth a single ``(T, 2)`` track."""
        w = self.window if window is None else max(1, int(window))
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        return nan_moving_average(xy, w)
