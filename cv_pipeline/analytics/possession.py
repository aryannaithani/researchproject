"""Ball-to-player assignment and team possession statistics in metric space."""

from __future__ import annotations

from collections import defaultdict
from typing import Tuple

import numpy as np


class PlayerBallAssigner:
    """Assign ball possession to the closest player within a metric threshold."""

    def __init__(self, max_distance_m: float = 2.0) -> None:
        self.max_distance_m = float(max_distance_m)

    def assign(
        self,
        ball_xy: np.ndarray,
        players_xy: np.ndarray,
        players_team_id: np.ndarray,
    ) -> Tuple[int, int]:
        """Return ``(player_index, team_id)`` owning the ball on one frame."""
        players_xy = np.asarray(players_xy, dtype=np.float64).reshape(-1, 2)
        players_team_id = np.asarray(players_team_id)

        if players_xy.shape[0] == 0 or np.isnan(ball_xy).any():
            return -1, -1

        distances = np.linalg.norm(players_xy - np.asarray(ball_xy, dtype=np.float64), axis=1)
        nearest = int(np.argmin(distances))
        if distances[nearest] <= self.max_distance_m:
            team = int(players_team_id[nearest]) if players_team_id.size else -1
            return nearest, team
        return -1, -1


class PossessionEstimator:
    """Compute overall and sliding-window team possession percentages."""

    def __init__(
        self,
        assigner: PlayerBallAssigner,
        fps: float,
        window_seconds: float = 10.0,
        n_teams: int = 2,
    ) -> None:
        self.assigner = assigner
        self.fps = float(fps)
        self.window_frames = max(1, int(round(window_seconds * self.fps)))
        self.n_teams = n_teams

    def run(
        self,
        ball_metric: np.ndarray,
        frames: np.ndarray,
        players_xy: np.ndarray,
        players_team_id: np.ndarray,
    ) -> dict:
        """Compute possession statistics from metric ball and player tracks."""
        ball_metric = np.asarray(ball_metric, dtype=np.float64).reshape(-1, 2)
        frames = np.asarray(frames)
        players_xy = np.asarray(players_xy, dtype=np.float64).reshape(-1, 2)
        players_team_id = np.asarray(players_team_id)
        total_frames = ball_metric.shape[0]

        rows_by_frame: dict[int, list[int]] = defaultdict(list)
        for row, f in enumerate(frames):
            rows_by_frame[int(f)].append(row)

        per_frame_team = np.full(total_frames, -1, dtype=np.int32)
        team_counts = np.zeros(self.n_teams, dtype=np.int64)

        for t in range(total_frames):
            rows = rows_by_frame.get(t)
            if not rows:
                continue
            rows_arr = np.asarray(rows)
            _, team = self.assigner.assign(
                ball_metric[t], players_xy[rows_arr], players_team_id[rows_arr]
            )
            if 0 <= team < self.n_teams:
                per_frame_team[t] = team
                team_counts[team] += 1

        assigned_total = int(team_counts.sum())
        overall = {
            team: (100.0 * team_counts[team] / assigned_total if assigned_total else 0.0)
            for team in range(self.n_teams)
        }

        return {
            "per_frame_team": per_frame_team,
            "overall": overall,
            "window": self._rolling_percentage(per_frame_team, total_frames),
            "window_frames": self.window_frames,
            "assigned_frames": assigned_total,
        }

    def _rolling_percentage(self, per_frame_team: np.ndarray, total_frames: int) -> np.ndarray:
        """Rolling possession percentage per team, shape ``(T, n_teams)``."""
        rolling = np.zeros((total_frames, self.n_teams), dtype=np.float64)
        if total_frames == 0:
            return rolling

        idx = np.arange(total_frames)
        start = np.maximum(0, idx - self.window_frames + 1)
        assigned_cum = np.concatenate([[0], np.cumsum((per_frame_team >= 0).astype(np.int64))])
        denom = assigned_cum[idx + 1] - assigned_cum[start]

        for team in range(self.n_teams):
            team_cum = np.concatenate([[0], np.cumsum((per_frame_team == team).astype(np.int64))])
            count = team_cum[idx + 1] - team_cum[start]
            rolling[:, team] = np.where(denom > 0, 100.0 * count / np.maximum(denom, 1), 0.0)
        return rolling
