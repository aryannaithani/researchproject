"""Central configuration for the computer vision football analysis pipeline.

Environment-agnostic
--------------------
Every path and secret can be overridden through environment variables so the
exact same code runs inside Google Colab or on a local machine, e.g.::

    export SOURCE_VIDEO=/data/match.mp4
    export TARGET_VIDEO=/data/match_result.mp4
    export ROBOFLOW_API_KEY=xxxx
    export ENABLE_CAMERA_MOTION=1

Feature flags
-------------
Each optional module is gated by a flag inside :class:`FeatureFlags`. When a
flag is ``False``, the corresponding stage is skipped.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# --------------------------------------------------------------------------- #
# Environment helpers                                                          #
# --------------------------------------------------------------------------- #


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw not in (None, "") else default


def _env_path(name: str, default: str) -> Path:
    return Path(os.path.expanduser(_env_str(name, default)))


def _env_opt_int(name: str) -> Optional[int]:
    raw = os.environ.get(name)
    return int(raw) if raw not in (None, "") else None


def _env_opt_float(name: str) -> Optional[float]:
    raw = os.environ.get(name)
    return float(raw) if raw not in (None, "") else None


def _env_int_tuple(name: str) -> tuple:
    """Parse a comma-separated list of ints, e.g. ``"2,5,9"`` -> ``(2, 5, 9)``."""
    raw = os.environ.get(name, "")
    return tuple(int(x) for x in raw.replace(" ", "").split(",") if x.lstrip("-").isdigit())


# --------------------------------------------------------------------------- #
# Locations                                                                    #
# --------------------------------------------------------------------------- #

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
DEFAULT_STUBS_DIR = PACKAGE_ROOT / "stubs"
DEFAULT_OUTPUTS_DIR = PACKAGE_ROOT / "outputs"


# --------------------------------------------------------------------------- #
# Runtime resolvers                                                            #
# --------------------------------------------------------------------------- #


def resolve_roboflow_api_key(required: bool = True) -> str:
    """Return the Roboflow API key from the environment or Colab ``userdata``."""
    key = os.environ.get("ROBOFLOW_API_KEY")
    if key:
        return key.strip()
    try:  # pragma: no cover - only available in Colab
        from google.colab import userdata  # type: ignore

        key = userdata.get("soccer_key")
        if key:
            return key.strip()
    except Exception:
        pass
    if required:
        raise RuntimeError(
            "Roboflow API key not found. Set the ROBOFLOW_API_KEY environment "
            "variable (or the Colab userdata 'soccer_key')."
        )
    return ""


def resolve_device() -> str:
    """Select Apple GPU (mps), NVIDIA GPU (cuda) or CPU."""
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# --------------------------------------------------------------------------- #
# Sub-configurations                                                           #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ClassIds:
    """Roboflow ``football-players-detection`` class IDs."""

    ball: int = 0
    goalkeeper: int = 1
    player: int = 2
    referee: int = 3


@dataclass(frozen=True)
class DetectionConfig:
    """Detection-model parameters."""

    player_model_id: str = "football-players-detection-3zvbc/20"
    field_model_id: str = "football-field-detection-f07vi/14"
    confidence: float = 0.3
    nms_threshold: float = 0.5
    ball_padding_px: int = 10
    keypoint_confidence: float = 0.5


@dataclass(frozen=True)
class FeatureFlags:
    """Optional-feature switches."""

    cache: bool = True
    ball_interpolation: bool = True
    possession: bool = True
    speed_distance: bool = True
    camera_motion: bool = False
    temporal_smoothing: bool = True
    heatmaps: bool = False
    csv_export: bool = False
    render_video: bool = True


@dataclass(frozen=True)
class BallInterpolationConfig:
    method: str = "linear"  # "linear" | "spline"
    max_gap: int = 30  # do not interpolate gaps longer than this (frames)


@dataclass(frozen=True)
class PossessionConfig:
    max_distance_m: float = 2.0  # ball-to-player distance threshold (metres)
    window_seconds: float = 10.0  # sliding-window size for possession %


@dataclass(frozen=True)
class SpeedDistanceConfig:
    smooth_window: int = 5  # moving-average window (frames)
    max_speed_kmh: float = 40.0  # clamp for physically implausible outliers


@dataclass(frozen=True)
class TemporalSmoothingConfig:
    homography_window: int = 5  # moving average over the homography matrix
    position_window: int = 5  # moving average over player positions


@dataclass(frozen=True)
class HeatmapConfig:
    """Settings for the pitch heatmap visualizer."""

    output_dir: Optional[Path] = None  # default: TARGET_VIDEO parent / "heatmaps"
    scale: float = 0.1
    padding: int = 50
    blur_sigma: float = 15.0
    opacity: float = 0.6
    colormap: str = "JET"
    per_player_ids: tuple = ()


@dataclass(frozen=True)
class CsvExportConfig:
    """Settings for the Metrica-style 25-column CSV exporter."""

    output_path: Optional[Path] = None
    match_id: str = "match_001"
    clip_id: Optional[str] = None
    sample_dt: Optional[float] = 0.48
    home_team_id: Optional[int] = None
    is_synthetic: bool = False
    coord_decimals: Optional[int] = 5
    pitch_length_cm: Optional[float] = None
    pitch_width_cm: Optional[float] = None


@dataclass(frozen=True)
class Pass1Config:
    """Performance options for Pass-1 inference on tactical/clip footage."""

    fast_mode: bool = False
    team_samples_per_track: int = 8
    static_camera: bool = False
    static_samples: int = 15
    pitch_stride: int = 1


# --------------------------------------------------------------------------- #
# Top-level configuration                                                      #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Config:
    """Immutable run configuration for the CV pipeline."""

    source_video: Path
    target_video: Path
    stubs_dir: Path
    roboflow_api_key: str
    device: str

    classes: ClassIds = field(default_factory=ClassIds)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    features: FeatureFlags = field(default_factory=FeatureFlags)
    interpolation: BallInterpolationConfig = field(default_factory=BallInterpolationConfig)
    possession: PossessionConfig = field(default_factory=PossessionConfig)
    speed_distance: SpeedDistanceConfig = field(default_factory=SpeedDistanceConfig)
    smoothing: TemporalSmoothingConfig = field(default_factory=TemporalSmoothingConfig)
    heatmaps: HeatmapConfig = field(default_factory=HeatmapConfig)
    csv: CsvExportConfig = field(default_factory=CsvExportConfig)
    pass1: Pass1Config = field(default_factory=Pass1Config)

    fps_override: Optional[float] = None

    @classmethod
    def from_env(cls) -> "Config":
        """Build a :class:`Config` from environment variables and defaults."""
        source = _env_path("SOURCE_VIDEO", str(PACKAGE_ROOT / "121364_0.mp4"))
        target = _env_path("TARGET_VIDEO", str(DEFAULT_OUTPUTS_DIR / "output.mp4"))
        stubs = _env_path("STUBS_DIR", str(DEFAULT_STUBS_DIR))

        fps = os.environ.get("FPS_OVERRIDE")
        fps_override = float(fps) if fps not in (None, "") else None

        return cls(
            source_video=source,
            target_video=target,
            stubs_dir=stubs,
            roboflow_api_key=resolve_roboflow_api_key(required=False),
            device=_env_str("FOOTBALL_DEVICE", resolve_device()),
            fps_override=fps_override,
            detection=DetectionConfig(
                player_model_id=_env_str(
                    "PLAYER_MODEL_ID", "football-players-detection-3zvbc/20"
                ),
                field_model_id=_env_str(
                    "FIELD_MODEL_ID", "football-field-detection-f07vi/14"
                ),
                confidence=_env_float("DETECTION_CONFIDENCE", 0.3),
            ),
            features=FeatureFlags(
                cache=_env_bool("ENABLE_CACHE", True),
                ball_interpolation=_env_bool("ENABLE_BALL_INTERPOLATION", True),
                possession=_env_bool("ENABLE_POSSESSION", True),
                speed_distance=_env_bool("ENABLE_SPEED_DISTANCE", True),
                camera_motion=_env_bool("ENABLE_CAMERA_MOTION", False),
                temporal_smoothing=_env_bool("ENABLE_TEMPORAL_SMOOTHING", True),
                heatmaps=_env_bool("ENABLE_HEATMAPS", False),
                csv_export=_env_bool("ENABLE_CSV_EXPORT", False),
                render_video=_env_bool("ENABLE_RENDER_VIDEO", True),
            ),
            interpolation=BallInterpolationConfig(
                method=_env_str("BALL_INTERP_METHOD", "linear"),
                max_gap=_env_int("BALL_INTERP_MAX_GAP", 30),
            ),
            possession=PossessionConfig(
                max_distance_m=_env_float("POSSESSION_MAX_DISTANCE_M", 2.0),
                window_seconds=_env_float("POSSESSION_WINDOW_SECONDS", 10.0),
            ),
            speed_distance=SpeedDistanceConfig(
                smooth_window=_env_int("SPEED_SMOOTH_WINDOW", 5),
                max_speed_kmh=_env_float("SPEED_MAX_KMH", 40.0),
            ),
            smoothing=TemporalSmoothingConfig(
                homography_window=_env_int("HOMOGRAPHY_SMOOTH_WINDOW", 5),
                position_window=_env_int("POSITION_SMOOTH_WINDOW", 5),
            ),
            heatmaps=HeatmapConfig(
                output_dir=(
                    _env_path("HEATMAP_DIR", "")
                    if os.environ.get("HEATMAP_DIR")
                    else None
                ),
                scale=_env_float("HEATMAP_SCALE", 0.1),
                padding=_env_int("HEATMAP_PADDING", 50),
                blur_sigma=_env_float("HEATMAP_BLUR_SIGMA", 15.0),
                opacity=_env_float("HEATMAP_OPACITY", 0.6),
                colormap=_env_str("HEATMAP_COLORMAP", "JET"),
                per_player_ids=_env_int_tuple("HEATMAP_PER_PLAYER_IDS"),
            ),
            csv=CsvExportConfig(
                output_path=(
                    _env_path("OUTPUT_CSV", "")
                    if os.environ.get("OUTPUT_CSV")
                    else None
                ),
                match_id=_env_str("MATCH_ID", "match_001"),
                clip_id=os.environ.get("CLIP_ID") or None,
                sample_dt=(
                    _env_opt_float("CSV_SAMPLE_DT")
                    if os.environ.get("CSV_SAMPLE_DT") is not None
                    else 0.48
                ),
                home_team_id=_env_opt_int("HOME_TEAM_ID"),
                is_synthetic=_env_bool("CSV_IS_SYNTHETIC", False),
                coord_decimals=(
                    _env_opt_int("CSV_COORD_DECIMALS")
                    if os.environ.get("CSV_COORD_DECIMALS") is not None
                    else 5
                ),
                pitch_length_cm=_env_opt_float("PITCH_LENGTH_CM"),
                pitch_width_cm=_env_opt_float("PITCH_WIDTH_CM"),
            ),
            pass1=Pass1Config(
                fast_mode=_env_bool("FAST_PASS1", False),
                team_samples_per_track=_env_int("TEAM_SAMPLES_PER_TRACK", 8),
                static_camera=_env_bool("STATIC_CAMERA", False),
                static_samples=_env_int("STATIC_CAMERA_SAMPLES", 15),
                pitch_stride=_env_int("PITCH_STRIDE", 1),
            ),
        )

    def cache_key(self, *parts: object) -> str:
        """Build a stable cache key from the source video and extra parts."""
        return "|".join([str(self.source_video), *(str(p) for p in parts)])
