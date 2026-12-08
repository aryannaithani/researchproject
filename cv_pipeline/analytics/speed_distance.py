"""Per-player instantaneous speed and cumulative distance in metric space."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from ..geometry.smoothing import nan_moving_average


class SpeedDistanceEstimator:
    """Compute speed (m/s, km/h) and cumulative distance (m) per tracked player."""

    def __init__(self, fps: float, smooth_window: int = 5, max_speed_kmh: float = 40.0) -> None:
        self.fps = float(fps)
        self.smooth_window = max(1, int(smooth_window))
        self.max_speed_kmh = float(max_speed_kmh)

    def run(
        self,
        frames: np.ndarray,
        tracker_ids: np.ndarray,
        xy_m: np.ndarray,
    ) -> Tuple[dict, Dict[int, float]]:
        """Return ``(per_row_metrics, totals)`` aligned 1:1 with input rows."""
        frames = np.asarray(frames)
        tracker_ids = np.asarray(tracker_ids)
        xy_m = np.asarray(xy_m, dtype=np.float64).reshape(-1, 2)

        n = frames.shape[0]
        speed_kmh = np.full(n, np.nan, dtype=np.float64)
        distance_m = np.zeros(n, dtype=np.float64)
        totals: Dict[int, float] = {}

        for tid in np.unique(tracker_ids):
            rows = np.where(tracker_ids == tid)[0]
            rows = rows[np.argsort(frames[rows])]
            if rows.size == 0:
                continue

            pos = xy_m[rows]
            fr = frames[rows]
            cumulative = 0.0
            track_speed = np.full(rows.size, np.nan, dtype=np.float64)

            for k in range(1, rows.size):
                dt = (fr[k] - fr[k - 1]) / self.fps
                if dt <= 0 or np.isnan(pos[k]).any() or np.isnan(pos[k - 1]).any():
                    continue
                distance = float(np.linalg.norm(pos[k] - pos[k - 1]))
                kmh = min((distance / dt) * 3.6, self.max_speed_kmh)
                cumulative += distance
                track_speed[k] = kmh
                distance_m[rows[k]] = cumulative

            speed_kmh[rows] = nan_moving_average(track_speed, self.smooth_window)
            totals[int(tid)] = cumulative

        speed_kmh_f32 = speed_kmh.astype(np.float32)
        speed_ms_f32 = (speed_kmh / 3.6).astype(np.float32)

        metrics = {
            "speed_kmh": speed_kmh_f32,
            "speed_ms": speed_ms_f32,
            "distance_m": distance_m.astype(np.float32),
        }
        return metrics, totals
