"""Combined single-pass player + ball detection/tracking (fast Pass-1 producer)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

from ..config import Config
from .base import (
    append_ball_detections,
    append_player_detections,
    empty_ball_columns,
    empty_player_columns,
    finalize_ball_stub,
    finalize_players_stub,
    load_inference_model,
)


class CombinedTracker:
    """Detect players/goalkeepers/referees and the ball in a single model pass."""

    def __init__(self, config: Config) -> None:
        self.config = config

    def run(self, source_video: Optional[Path] = None) -> Tuple[dict, dict]:
        """Run single-pass detection + ByteTrack and return ``(players, ball)``."""
        import supervision as sv
        from tqdm import tqdm

        source = str(source_video or self.config.source_video)
        video_info = sv.VideoInfo.from_video_path(source)
        model = load_inference_model(
            self.config.detection.player_model_id,
            self.config.roboflow_api_key,
        )

        tracker = sv.ByteTrack()
        tracker.reset()
        p_cols = empty_player_columns()
        b_cols = empty_ball_columns()

        frame_generator = sv.get_video_frames_generator(source)
        for frame_index, frame in enumerate(
            tqdm(frame_generator, total=video_info.total_frames, desc="[pass1] players+ball")
        ):
            result = model.infer(frame, confidence=self.config.detection.confidence)[0]
            detections = sv.Detections.from_inference(result)

            append_ball_detections(b_cols, frame_index, detections, self.config, sv)

            other = detections[detections.class_id != self.config.classes.ball]
            other = other.with_nms(
                threshold=self.config.detection.nms_threshold, class_agnostic=True
            )
            other = tracker.update_with_detections(detections=other)
            append_player_detections(p_cols, frame_index, other)

        return finalize_players_stub(p_cols), finalize_ball_stub(b_cols)
