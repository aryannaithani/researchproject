"""Export CV pipeline Pass-2 tracks and analytics to the 25-column tracking CSV schema.

Schema (25 columns, compatible with the Metrica-style sample and ST-GNN loader):
    match_id, clip_id, timestamp, player_id, team_id, x, y, player_role,
    jersey_number, ball_x, ball_y, possession_team, is_synthetic, norm_x,
    norm_y, norm_ball_x, norm_ball_y, velocity_x, velocity_y, speed,
    acceleration_x, acceleration_y, acceleration_mag, team_encoded,
    dist_to_ball
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..config import ClassIds, Config

CSV_COLUMNS: Tuple[str, ...] = (
    "match_id",
    "clip_id",
    "timestamp",
    "player_id",
    "team_id",
    "x",
    "y",
    "player_role",
    "jersey_number",
    "ball_x",
    "ball_y",
    "possession_team",
    "is_synthetic",
    "norm_x",
    "norm_y",
    "norm_ball_x",
    "norm_ball_y",
    "velocity_x",
    "velocity_y",
    "speed",
    "acceleration_x",
    "acceleration_y",
    "acceleration_mag",
    "team_encoded",
    "dist_to_ball",
)

TEAM_LABEL_AWAY = "Away"
TEAM_LABEL_HOME = "Home"
POSSESSION_UNKNOWN = "Unknown"
TEAM_ENCODED = {TEAM_LABEL_AWAY: 0, TEAM_LABEL_HOME: 1}


def _select_sample_frames(total_frames: int, fps: float, sample_dt: Optional[float]) -> np.ndarray:
    """Return sorted unique frame indices to export."""
    if total_frames <= 0:
        return np.empty(0, dtype=np.int32)
    if sample_dt is None or sample_dt <= 0:
        return np.arange(total_frames, dtype=np.int32)

    max_time = (total_frames - 1) / float(fps)
    n_steps = int(math.floor(max_time / float(sample_dt) + 1e-9)) + 1
    selected: List[int] = []
    seen = set()
    for k in range(n_steps):
        frame_idx = int(round(k * float(sample_dt) * float(fps)))
        if 0 <= frame_idx < total_frames and frame_idx not in seen:
            selected.append(frame_idx)
            seen.add(frame_idx)
    return np.asarray(selected, dtype=np.int32)


def _format_float(value: float, coord_decimals: Optional[int] = None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if coord_decimals is not None:
        value = round(float(value), coord_decimals)
    return repr(float(value))


class CsvExporter:
    """Build and write the 25-column tracking CSV from Pass-2 outputs."""

    def __init__(
        self,
        match_id: str = "match_001",
        clip_id: str = "clip_001",
        fps: float = 25.0,
        pitch_length: float = 12000.0,
        pitch_width: float = 7000.0,
        sample_dt: Optional[float] = 0.48,
        home_team_id: Optional[int] = None,
        is_synthetic: bool = False,
        coord_decimals: Optional[int] = 5,
        classes: Optional[ClassIds] = None,
    ) -> None:
        self.match_id = str(match_id)
        self.clip_id = str(clip_id)
        self.fps = float(fps)
        self.pitch_length = float(pitch_length)
        self.pitch_width = float(pitch_width)
        self.sample_dt = sample_dt
        self.home_team_id = home_team_id
        self.is_synthetic = bool(is_synthetic)
        self.coord_decimals = coord_decimals
        self.classes = classes or ClassIds()

    @classmethod
    def from_config(
        cls,
        cfg: Config,
        fps: float,
        pitch_length: float,
        pitch_width: float,
    ) -> "CsvExporter":
        clip_id = cfg.csv.clip_id or cfg.source_video.stem
        return cls(
            match_id=cfg.csv.match_id,
            clip_id=clip_id,
            fps=fps,
            pitch_length=pitch_length,
            pitch_width=pitch_width,
            sample_dt=cfg.csv.sample_dt,
            home_team_id=cfg.csv.home_team_id,
            is_synthetic=cfg.csv.is_synthetic,
            coord_decimals=cfg.csv.coord_decimals,
            classes=cfg.classes,
        )

    def _resolve_team_map(
        self,
        norm_xy: np.ndarray,
        raw_team: np.ndarray,
        include_mask: np.ndarray,
    ) -> Dict[int, str]:
        """Map raw cluster IDs (0/1) to ('Home', 'Away')."""
        if self.home_team_id in (0, 1):
            home = int(self.home_team_id)
            return {home: TEAM_LABEL_HOME, 1 - home: TEAM_LABEL_AWAY}

        valid0 = include_mask & (raw_team == 0) & ~np.isnan(norm_xy[:, 0])
        valid1 = include_mask & (raw_team == 1) & ~np.isnan(norm_xy[:, 0])
        if valid0.any() and valid1.any():
            if float(np.mean(norm_xy[valid0, 0])) <= float(np.mean(norm_xy[valid1, 0])):
                return {0: TEAM_LABEL_HOME, 1: TEAM_LABEL_AWAY}
            return {1: TEAM_LABEL_HOME, 0: TEAM_LABEL_AWAY}

        return {0: TEAM_LABEL_AWAY, 1: TEAM_LABEL_HOME}

    def _normalize_xy(self, xy: np.ndarray) -> np.ndarray:
        out = np.asarray(xy, dtype=np.float64).reshape(-1, 2).copy()
        out[:, 0] /= self.pitch_length
        out[:, 1] /= self.pitch_width
        return out

    def _role_label(self, class_id: int) -> Optional[str]:
        if class_id == self.classes.goalkeeper:
            return "GK"
        if class_id == self.classes.player:
            return "Player"
        return None

    def build_rows(
        self,
        players_stub: dict,
        players_pitch: np.ndarray,
        ball_pitch: np.ndarray,
        possession: Optional[dict] = None,
    ) -> List[dict]:
        """Build ordered row dictionaries matching :data:`CSV_COLUMNS`."""
        frames = np.asarray(players_stub["frame"], dtype=np.int32)
        tracker_ids = np.asarray(players_stub["tracker_id"], dtype=np.int32)
        class_ids = np.asarray(players_stub["class_id"], dtype=np.int32)
        raw_teams = np.asarray(players_stub["team_id"], dtype=np.int32)

        ball_norm = self._normalize_xy(ball_pitch)
        total_frames = ball_norm.shape[0]
        players_norm = self._normalize_xy(players_pitch)

        sample_frames = _select_sample_frames(total_frames, self.fps, self.sample_dt)
        sample_set = set(int(f) for f in sample_frames)

        include_mask = (
            np.isin(class_ids, [self.classes.player, self.classes.goalkeeper])
            & np.isin(raw_teams, [0, 1])
            & ~np.isnan(players_norm).any(axis=1)
        )
        team_map = self._resolve_team_map(players_norm, raw_teams, include_mask)

        rows_by_frame: Dict[int, List[int]] = defaultdict(list)
        for row_idx in np.where(include_mask)[0]:
            f = int(frames[row_idx])
            if f in sample_set:
                rows_by_frame[f].append(int(row_idx))

        prev_state: Dict[int, Tuple[float, float, float, float, float]] = {}

        per_frame_poss = (
            np.asarray(possession["per_frame_team"], dtype=np.int32)
            if possession is not None and "per_frame_team" in possession
            else None
        )

        output_rows: List[dict] = []

        for f in sample_frames:
            f_int = int(f)
            ts = round(f_int / self.fps, 6)

            bx = float(ball_norm[f_int, 0]) if not np.isnan(ball_norm[f_int, 0]) else math.nan
            by = float(ball_norm[f_int, 1]) if not np.isnan(ball_norm[f_int, 1]) else math.nan
            if self.coord_decimals is not None:
                if not math.isnan(bx):
                    bx = round(bx, self.coord_decimals)
                if not math.isnan(by):
                    by = round(by, self.coord_decimals)

            poss_label = POSSESSION_UNKNOWN
            if per_frame_poss is not None and f_int < per_frame_poss.shape[0]:
                raw_poss = int(per_frame_poss[f_int])
                if raw_poss in team_map:
                    poss_label = team_map[raw_poss]

            frame_entries = []
            seen_tids = set()
            for r_idx in rows_by_frame.get(f_int, []):
                tid = int(tracker_ids[r_idx])
                if tid in seen_tids:
                    continue
                seen_tids.add(tid)

                role = self._role_label(int(class_ids[r_idx]))
                if role is None:
                    continue

                raw_t = int(raw_teams[r_idx])
                team_label = team_map[raw_t]
                player_id = f"{team_label}_{tid}"

                px = float(players_norm[r_idx, 0])
                py = float(players_norm[r_idx, 1])
                if self.coord_decimals is not None:
                    px = round(px, self.coord_decimals)
                    py = round(py, self.coord_decimals)

                frame_entries.append((team_label, player_id, tid, role, px, py))

            frame_entries.sort(key=lambda item: (item[0], item[1]))

            for team_label, player_id, tid, role, px, py in frame_entries:
                if tid not in prev_state:
                    vx = vy = speed = ax = ay = amag = 0.0
                else:
                    prev_t, prev_x, prev_y, prev_vx, prev_vy = prev_state[tid]
                    dt = ts - prev_t
                    if dt > 0:
                        vx = (px - prev_x) / dt
                        vy = (py - prev_y) / dt
                        speed = math.hypot(vx, vy)
                        ax = (vx - prev_vx) / dt
                        ay = (vy - prev_vy) / dt
                        amag = math.hypot(ax, ay)
                    else:
                        vx = vy = speed = ax = ay = amag = 0.0

                prev_state[tid] = (ts, px, py, vx, vy)

                dist_ball = (
                    math.hypot(px - bx, py - by)
                    if not (math.isnan(bx) or math.isnan(by))
                    else math.nan
                )

                output_rows.append(
                    {
                        "match_id": self.match_id,
                        "clip_id": self.clip_id,
                        "timestamp": ts,
                        "player_id": player_id,
                        "team_id": team_label,
                        "x": px,
                        "y": py,
                        "player_role": role,
                        "jersey_number": tid,
                        "ball_x": bx,
                        "ball_y": by,
                        "possession_team": poss_label,
                        "is_synthetic": self.is_synthetic,
                        "norm_x": px,
                        "norm_y": py,
                        "norm_ball_x": bx,
                        "norm_ball_y": by,
                        "velocity_x": vx,
                        "velocity_y": vy,
                        "speed": speed,
                        "acceleration_x": ax,
                        "acceleration_y": ay,
                        "acceleration_mag": amag,
                        "team_encoded": TEAM_ENCODED[team_label],
                        "dist_to_ball": dist_ball,
                    }
                )

        return output_rows

    def write(
        self,
        output_path: Path | str,
        players_stub: dict,
        players_pitch: np.ndarray,
        ball_pitch: np.ndarray,
        possession: Optional[dict] = None,
    ) -> Path:
        """Compute rows and write them to ``output_path``."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = self.build_rows(players_stub, players_pitch, ball_pitch, possession)

        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(CSV_COLUMNS)
            for row in rows:
                writer.writerow(
                    [
                        row["match_id"],
                        row["clip_id"],
                        repr(float(row["timestamp"])),
                        row["player_id"],
                        row["team_id"],
                        _format_float(row["x"]),
                        _format_float(row["y"]),
                        row["player_role"],
                        int(row["jersey_number"]),
                        _format_float(row["ball_x"]),
                        _format_float(row["ball_y"]),
                        row["possession_team"],
                        str(bool(row["is_synthetic"])),
                        _format_float(row["norm_x"]),
                        _format_float(row["norm_y"]),
                        _format_float(row["norm_ball_x"]),
                        _format_float(row["norm_ball_y"]),
                        _format_float(row["velocity_x"]),
                        _format_float(row["velocity_y"]),
                        _format_float(row["speed"]),
                        _format_float(row["acceleration_x"]),
                        _format_float(row["acceleration_y"]),
                        _format_float(row["acceleration_mag"]),
                        int(row["team_encoded"]),
                        _format_float(row["dist_to_ball"]),
                    ]
                )

        print(f"[pass2] wrote {len(rows)} rows -> {path}")
        return path
