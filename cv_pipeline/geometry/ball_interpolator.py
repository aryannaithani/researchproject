"""Fill missing ball detections so the pixel-space trajectory is continuous."""

from __future__ import annotations

import numpy as np


class BallInterpolator:
    """Interpolate the ball track between valid detections."""

    def __init__(self, method: str = "linear", max_gap: int = 30) -> None:
        if method not in {"linear", "spline"}:
            raise ValueError(f"Unsupported interpolation method: {method!r}")
        self.method = method
        self.max_gap = int(max_gap)

    def _gated_interp(
        self, valid_idx: np.ndarray, values: np.ndarray, total: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Interpolate ``values`` at ``valid_idx`` onto ``range(total)`` within ``max_gap``."""
        out = np.full(total, np.nan, dtype=np.float64)
        mask = np.zeros(total, dtype=bool)

        if valid_idx.size == 0:
            return out, mask

        grid = np.arange(total)
        lo = np.clip(np.searchsorted(valid_idx, grid, side="right") - 1, 0, valid_idx.size - 1)
        hi = np.clip(np.searchsorted(valid_idx, grid, side="left"), 0, valid_idx.size - 1)

        inside = (grid >= valid_idx[0]) & (grid <= valid_idx[-1])
        gap_ok = (valid_idx[hi] - valid_idx[lo]) <= self.max_gap
        fillable = inside & gap_ok

        if self.method == "linear" or valid_idx.size < 3:
            interp = np.interp(grid, valid_idx, values)
        else:
            from scipy.interpolate import CubicSpline

            interp = CubicSpline(valid_idx, values)(grid)

        out[fillable] = interp[fillable]
        mask[fillable] = True
        return out, mask

    def run(self, ball_stub: dict, total_frames: int) -> dict:
        """Interpolate the raw ``ball`` stub into a dense per-frame track."""
        total = int(total_frames)
        cx = np.full(total, np.nan)
        cy = np.full(total, np.nan)
        x1 = np.full(total, np.nan)
        y1 = np.full(total, np.nan)
        x2 = np.full(total, np.nan)
        y2 = np.full(total, np.nan)
        conf = np.full(total, np.nan)
        detected = np.zeros(total, dtype=bool)

        frames = np.asarray(ball_stub.get("frame", []))
        if frames.size:
            for f in np.unique(frames):
                rows = np.where(frames == f)[0]
                best = rows[np.argmax(np.asarray(ball_stub["confidence"])[rows])]
                bx1, by1, bx2, by2 = (
                    ball_stub["x1"][best],
                    ball_stub["y1"][best],
                    ball_stub["x2"][best],
                    ball_stub["y2"][best],
                )
                x1[f], y1[f], x2[f], y2[f] = bx1, by1, bx2, by2
                cx[f] = (bx1 + bx2) / 2.0
                cy[f] = by2
                conf[f] = ball_stub["confidence"][best]
                detected[f] = True

        valid_idx = np.where(detected)[0]
        interp_cx, fill_mask = self._gated_interp(valid_idx, cx[valid_idx], total)
        interp_cy, _ = self._gated_interp(valid_idx, cy[valid_idx], total)

        cx = np.where(detected, cx, interp_cx)
        cy = np.where(detected, cy, interp_cy)
        interpolated = fill_mask & ~detected
        valid = detected | interpolated

        return {
            "frame": np.arange(total, dtype=np.int32),
            "cx": cx.astype(np.float32),
            "cy": cy.astype(np.float32),
            "x1": x1.astype(np.float32),
            "y1": y1.astype(np.float32),
            "x2": x2.astype(np.float32),
            "y2": y2.astype(np.float32),
            "confidence": conf.astype(np.float32),
            "detected": detected,
            "interpolated": interpolated,
            "valid": valid,
        }

    def positions(self, track: dict) -> np.ndarray:
        """Return the ``(T, 2)`` pixel-space ball track (NaN where unknown)."""
        return np.stack([track["cx"], track["cy"]], axis=1).astype(np.float64)
