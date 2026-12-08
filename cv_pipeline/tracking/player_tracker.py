"""Player / goalkeeper / referee detection + ByteTrack tracking (Pass-1 producer)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from ..config import Config
from .base import (
    append_player_detections,
    empty_player_columns,
    finalize_players_stub,
    load_inference_model,
)


class PlayerTracker:
    """Detect and track all non-ball objects, producing the ``players`` stub."""

    def __init__(self, config: Config) -> None:
        self.config = config

    def run(self, source_video: Optional[Path] = None) -> dict:
        """Run the detection + ByteTrack loop and return the ``players`` stub."""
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
        cols = empty_player_columns()

        frame_generator = sv.get_video_frames_generator(source)
        for frame_index, frame in enumerate(
            tqdm(frame_generator, total=video_info.total_frames, desc="[pass1] players")
        ):
            result = model.infer(frame, confidence=self.config.detection.confidence)[0]
            detections = sv.Detections.from_inference(result)

            other = detections[detections.class_id != self.config.classes.ball]
            other = other.with_nms(
                threshold=self.config.detection.nms_threshold, class_agnostic=True
            )
            other = tracker.update_with_detections(detections=other)
            append_player_detections(cols, frame_index, other)

        return finalize_players_stub(cols)
