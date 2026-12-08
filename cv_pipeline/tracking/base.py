"""Shared helpers for Pass-1 Roboflow inference and stub construction."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from ..config import Config


def load_inference_model(model_id: str, api_key: str):
    """Lazily import ``inference`` and load a Roboflow model."""
    from inference import get_model

    return get_model(model_id=model_id, api_key=api_key)


def empty_player_columns() -> Dict[str, List]:
    return {k: [] for k in ("frame", "tracker_id", "x1", "y1", "x2", "y2", "class_id", "confidence")}


def empty_ball_columns() -> Dict[str, List]:
    return {k: [] for k in ("frame", "x1", "y1", "x2", "y2", "confidence")}


def append_player_detections(cols: Dict[str, List], frame_index: int, detections) -> None:
    """Append tracked non-ball detections into column buffers."""
    for i in range(len(detections)):
        tracker_id = detections.tracker_id[i]
        if tracker_id is None:
            continue
        x1, y1, x2, y2 = detections.xyxy[i]
        cols["frame"].append(frame_index)
        cols["tracker_id"].append(int(tracker_id))
        cols["x1"].append(float(x1))
        cols["y1"].append(float(y1))
        cols["x2"].append(float(x2))
        cols["y2"].append(float(y2))
        cols["class_id"].append(int(detections.class_id[i]))
        cols["confidence"].append(float(detections.confidence[i]))


def append_ball_detections(
    cols: Dict[str, List], frame_index: int, detections, cfg: Config, sv
) -> None:
    """Filter ball class, pad boxes, and append detections into column buffers."""
    ball = detections[detections.class_id == cfg.classes.ball]
    if len(ball) == 0:
        return
    ball.xyxy = sv.pad_boxes(xyxy=ball.xyxy, px=cfg.detection.ball_padding_px)
    for i in range(len(ball)):
        x1, y1, x2, y2 = ball.xyxy[i]
        cols["frame"].append(frame_index)
        cols["x1"].append(float(x1))
        cols["y1"].append(float(y1))
        cols["x2"].append(float(x2))
        cols["y2"].append(float(y2))
        cols["confidence"].append(float(ball.confidence[i]))


def finalize_players_stub(cols: Dict[str, List]) -> dict:
    """Convert player column lists to typed NumPy stub arrays."""
    return {
        "frame": np.asarray(cols["frame"], dtype=np.int32),
        "tracker_id": np.asarray(cols["tracker_id"], dtype=np.int32),
        "x1": np.asarray(cols["x1"], dtype=np.float32),
        "y1": np.asarray(cols["y1"], dtype=np.float32),
        "x2": np.asarray(cols["x2"], dtype=np.float32),
        "y2": np.asarray(cols["y2"], dtype=np.float32),
        "class_id": np.asarray(cols["class_id"], dtype=np.int32),
        "confidence": np.asarray(cols["confidence"], dtype=np.float32),
    }


def finalize_ball_stub(cols: Dict[str, List]) -> dict:
    """Convert ball column lists to typed NumPy stub arrays."""
    return {
        "frame": np.asarray(cols["frame"], dtype=np.int32),
        "x1": np.asarray(cols["x1"], dtype=np.float32),
        "y1": np.asarray(cols["y1"], dtype=np.float32),
        "x2": np.asarray(cols["x2"], dtype=np.float32),
        "y2": np.asarray(cols["y2"], dtype=np.float32),
        "confidence": np.asarray(cols["confidence"], dtype=np.float32),
    }
