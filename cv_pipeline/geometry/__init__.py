"""Pitch geometry projection, camera motion refinement, ball interpolation, and smoothing."""

from __future__ import annotations

from .ball_interpolator import BallInterpolator
from .camera_motion import CameraMotionEstimator
from .homography import (
    apply_homography,
    bottom_center_from_boxes,
    bottom_center_from_stub,
    frame_homography,
    resolve_pitch_dimensions_cm,
    transform_points_per_frame,
    transform_rows,
)
from .smoothing import HomographySmoother, TrackSmoother, nan_moving_average

__all__ = [
    "BallInterpolator",
    "CameraMotionEstimator",
    "HomographySmoother",
    "TrackSmoother",
    "apply_homography",
    "bottom_center_from_boxes",
    "bottom_center_from_stub",
    "frame_homography",
    "nan_moving_average",
    "resolve_pitch_dimensions_cm",
    "transform_points_per_frame",
    "transform_rows",
]
