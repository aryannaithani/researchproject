"""Ball detection loop (Pass-1 producer)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from ..config import Config
from .base import (
    append_ball_detections,
    empty_ball_columns,
    finalize_ball_stub,
    load_inference_model,
)


class BallTracker:
    """Detect the ball on every frame, producing the ``ball`` stub."""

    def __init__(self, config: Config) -> None:
        self.config = config

    def run(self, source_video: Optional[Path] = None) -> dict:
        import supervision as sv
        from tqdm import tqdm

        source = str(source_video or self.config.source_video)
        video_info = sv.VideoInfo.from_video_path(source)
        model = load_inference_model(
            self.config.detection.player_model_id,
            self.config.roboflow_api_key,
        )

        cols = empty_ball_columns()
        frame_generator = sv.get_video_frames_generator(source)
        for frame_index, frame in enumerate(
            tqdm(frame_generator, total=video_info.total_frames, desc="[pass1] ball")
        ):
            result = model.infer(frame, confidence=self.config.detection.confidence)[0]
            detections = sv.Detections.from_inference(result)
            append_ball_detections(cols, frame_index, detections, self.config, sv)

        return finalize_ball_stub(cols)
