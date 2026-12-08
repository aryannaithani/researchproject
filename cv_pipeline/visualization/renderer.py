"""Render annotated output video from Pass-1 stubs and Pass-2 analytics."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..config import Config

TEAM_BGR = {0: (255, 191, 0), 1: (147, 20, 255)}
REFEREE_BGR = (0, 215, 255)
UNKNOWN_BGR = (160, 160, 160)
BALL_BGR = (255, 255, 255)
TEAM_NAME = {0: "TEAM A", 1: "TEAM B"}


def _team_color(team_id: int) -> tuple:
    return TEAM_BGR.get(team_id, REFEREE_BGR if team_id == -1 else UNKNOWN_BGR)


class Renderer:
    """Render annotated frames to ``target_video``."""

    def __init__(self, config: Config) -> None:
        self.config = config

    @staticmethod
    def _draw_player(frame, box, color, label: str) -> None:
        x1, y1, x2, y2 = (int(v) for v in box)
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        axes = (max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2))
        cv2.ellipse(frame, center, axes, 0, 0, 360, color, 2)

        if label:
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            tx, ty = x1, y1 - 6
            cv2.rectangle(frame, (tx, ty - th - 4), (tx + tw + 4, ty + 2), (0, 0, 0), -1)
            cv2.putText(
                frame, label, (tx + 2, ty - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
            )

    @staticmethod
    def _draw_ball(frame, cx: float, cy: float, interpolated: bool) -> None:
        center = (int(cx), int(cy))
        if interpolated:
            cv2.circle(frame, center, 6, BALL_BGR, 1)
        else:
            cv2.circle(frame, center, 5, BALL_BGR, -1)

    def _draw_possession(
        self,
        frame,
        team: int,
        window_pct: np.ndarray,
        overall: dict,
    ) -> None:
        """Draw per-team possession text and sliding-window progress bar."""
        width = 380
        bar_h = 16
        x, y = 20, 20
        cv2.rectangle(frame, (x - 8, y - 8), (x + width + 8, y + 78), (0, 0, 0), -1)

        p0 = window_pct[0] if window_pct is not None else overall.get(0, 0.0)
        p1 = window_pct[1] if window_pct is not None else overall.get(1, 0.0)
        cv2.putText(
            frame, f"POSSESSION  {TEAM_NAME[0]} {p0:4.0f}%  -  {TEAM_NAME[1]} {p1:4.0f}%",
            (x, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
        )

        bar_y = y + 30
        total = max(1e-6, p0 + p1)
        split = int(width * (p0 / total))
        cv2.rectangle(frame, (x, bar_y), (x + split, bar_y + bar_h), TEAM_BGR[0], -1)
        cv2.rectangle(frame, (x + split, bar_y), (x + width, bar_y + bar_h), TEAM_BGR[1], -1)
        cv2.rectangle(frame, (x, bar_y), (x + width, bar_y + bar_h), (255, 255, 255), 1)

        cv2.putText(
            frame, f"OVERALL  {overall.get(0, 0):.0f}% - {overall.get(1, 0):.0f}%",
            (x, bar_y + bar_h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA,
        )

    def render(
        self,
        source_video: Path,
        target_video: Path,
        video_info,
        players_stub: dict,
        ball_track: Optional[dict],
        possession: Optional[dict],
        speed_metrics: Optional[dict],
    ) -> None:
        import supervision as sv
        from tqdm import tqdm

        target_video = Path(target_video)
        target_video.parent.mkdir(parents=True, exist_ok=True)

        classes = self.config.classes
        show_speed = speed_metrics is not None
        show_possession = possession is not None

        frame_arr = np.asarray(players_stub["frame"])
        rows_by_frame: dict[int, list[int]] = defaultdict(list)
        for row, f in enumerate(frame_arr):
            rows_by_frame[int(f)].append(row)
        rows_by_frame_arr = {f: np.asarray(r) for f, r in rows_by_frame.items()}

        team_arr = (
            np.asarray(players_stub["team_id"])
            if "team_id" in players_stub
            else np.full(frame_arr.shape[0], -1)
        )

        frame_generator = sv.get_video_frames_generator(str(source_video))
        with sv.VideoSink(str(target_video), video_info) as sink:
            for t, frame in enumerate(tqdm(frame_generator, total=video_info.total_frames, desc="[render]")):
                rows = rows_by_frame_arr.get(t)
                if rows is not None:
                    for row in rows:
                        team_id = int(team_arr[row])
                        color = _team_color(team_id)
                        label = f"#{int(players_stub['tracker_id'][row])}"
                        if show_speed and int(players_stub["class_id"][row]) in (
                            classes.player,
                            classes.goalkeeper,
                        ):
                            kmh = speed_metrics["speed_kmh"][row]
                            dist = speed_metrics["distance_m"][row]
                            if not np.isnan(kmh):
                                label += f" {kmh:.0f}km/h {dist:.0f}m"
                            else:
                                label += f" {dist:.0f}m"
                        box = (
                            players_stub["x1"][row],
                            players_stub["y1"][row],
                            players_stub["x2"][row],
                            players_stub["y2"][row],
                        )
                        self._draw_player(frame, box, color, label)

                if ball_track is not None and bool(ball_track["valid"][t]):
                    self._draw_ball(
                        frame,
                        float(ball_track["cx"][t]),
                        float(ball_track["cy"][t]),
                        bool(ball_track["interpolated"][t]),
                    )

                if show_possession:
                    self._draw_possession(
                        frame,
                        int(possession["per_frame_team"][t]),
                        possession["window"][t],
                        possession["overall"],
                    )

                sink.write_frame(frame)
