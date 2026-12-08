"""Pitch keypoint detection + dynamic homography (Pass-1 producer)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from ..config import Config
from .base import load_inference_model

MIN_KEYPOINTS = 4


class PitchTracker:
    """Extract the per-frame pitch homography, producing the ``pitch`` stub."""

    def __init__(self, config: Config) -> None:
        self.config = config

    def run(
        self,
        source_video: Optional[Path] = None,
        stride: int = 1,
        static_camera: bool = False,
        static_samples: int = 15,
    ) -> dict:
        import supervision as sv
        from sports.common.view import ViewTransformer
        from sports.configs.soccer import SoccerPitchConfiguration
        from tqdm import tqdm

        source = str(source_video or self.config.source_video)
        video_info = sv.VideoInfo.from_video_path(source)
        total = int(video_info.total_frames)
        model = load_inference_model(
            self.config.detection.field_model_id,
            self.config.roboflow_api_key,
        )
        pitch_vertices = np.array(SoccerPitchConfiguration().vertices)

        def _estimate_h(frame) -> tuple[np.ndarray, bool]:
            result = model.infer(frame, confidence=self.config.detection.confidence)[0]
            key_points = sv.KeyPoints.from_inference(result)
            frame_pts = key_points.xy[0]
            conf = key_points.confidence[0]
            filt = conf > self.config.detection.keypoint_confidence
            frame_ref = frame_pts[filt]
            if frame_ref.shape[0] >= MIN_KEYPOINTS:
                pitch_ref = pitch_vertices[filt]
                transformer = ViewTransformer(source=frame_ref, target=pitch_ref)
                return np.asarray(transformer.m, dtype=np.float64), True
            return np.full((3, 3), np.nan, dtype=np.float64), False

        if static_camera and total > 0:
            n_samples = min(max(1, int(static_samples)), total)
            sample_indices = set(np.linspace(0, total - 1, n_samples, dtype=int).tolist())
            max_idx = max(sample_indices)
            valid_mats = []
            frame_generator = sv.get_video_frames_generator(source)
            for frame_index, frame in enumerate(
                tqdm(frame_generator, total=max_idx + 1, desc="[pass1] pitch (static)")
            ):
                if frame_index > max_idx:
                    break
                if frame_index not in sample_indices:
                    continue
                h_mat, ok = _estimate_h(frame)
                if ok:
                    valid_mats.append(h_mat)

            frames = np.arange(total, dtype=np.int32)
            if valid_mats:
                median_h = np.median(np.stack(valid_mats, axis=0), axis=0)
                matrices = np.repeat(median_h[None, :, :], total, axis=0)
                valids = np.ones(total, dtype=bool)
            else:
                matrices = np.full((total, 3, 3), np.nan, dtype=np.float64)
                valids = np.zeros(total, dtype=bool)
            return {"frame": frames, "H": matrices, "valid": valids}

        stride = max(1, int(stride))
        frames, matrices, valids = [], [], []

        frame_generator = sv.get_video_frames_generator(source)
        for frame_index, frame in enumerate(
            tqdm(frame_generator, total=total, desc="[pass1] pitch")
        ):
            frames.append(frame_index)
            if frame_index % stride != 0:
                matrices.append(np.full((3, 3), np.nan, dtype=np.float64))
                valids.append(False)
                continue
            h_mat, ok = _estimate_h(frame)
            matrices.append(h_mat)
            valids.append(ok)

        return {
            "frame": np.asarray(frames, dtype=np.int32),
            "H": np.asarray(matrices, dtype=np.float64),
            "valid": np.asarray(valids, dtype=bool),
        }
