"""Two-pass CV football tracking, analytics, and CSV export orchestration.

Order of operations
-------------------
Pass 1 (model inference — produces cacheable stubs):
    1. PlayerTracker + BallTracker (or CombinedTracker with ``--fast-pass1``)
    2. PitchTracker -> per-frame keypoint homography
    3. TeamAssigner -> adds ``team_id`` to the players stub

Pass 2 (lightweight analytics & export — consumes stubs):
    4. Optional temporal smoothing / optical-flow camera-motion refinement
    5. BallInterpolator -> continuous ball track
    6. Homography projection -> pitch coordinates (cm -> m)
    7. PossessionEstimator & SpeedDistanceEstimator
    8. Optional HeatmapVisualizer, CsvExporter (25-col schema), and Renderer
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np

from .analytics import PlayerBallAssigner, PossessionEstimator, SpeedDistanceEstimator
from .config import Config
from .geometry import (
    BallInterpolator,
    CameraMotionEstimator,
    HomographySmoother,
    TrackSmoother,
    bottom_center_from_stub,
    resolve_pitch_dimensions_cm,
    transform_points_per_frame,
    transform_rows,
)
from .io import CsvExporter, StubCache
from .tracking import (
    BallTracker,
    CombinedTracker,
    PitchTracker,
    PlayerTracker,
    TeamAssigner,
)


def _ensure_api_key(cfg: Config) -> None:
    if not cfg.roboflow_api_key:
        raise RuntimeError(
            "Roboflow API key not found. Set the ROBOFLOW_API_KEY environment "
            "variable (or the Colab userdata 'soccer_key')."
        )


def _forward_fill_homography(pitch: dict) -> dict:
    """Fill skipped frames with the nearest valid homography when ``pitch_stride > 1``."""
    H = np.asarray(pitch["H"], dtype=np.float64).copy()
    valid = np.asarray(pitch["valid"], dtype=bool).copy()
    if valid.all() or not valid.any():
        return pitch

    valid_idx = np.where(valid)[0]
    for i in range(valid.shape[0]):
        if valid[i]:
            continue
        nearest = valid_idx[int(np.argmin(np.abs(valid_idx - i)))]
        H[i] = H[nearest]
        valid[i] = True

    out = dict(pitch)
    out["H"] = H
    out["valid"] = valid
    return out


# --------------------------------------------------------------------------- #
# Pass 1                                                                       #
# --------------------------------------------------------------------------- #
def build_pass1(cfg: Config, cache: StubCache) -> tuple[dict, dict, dict]:
    """Run or load all Pass-1 inference stubs."""
    p_key = cfg.cache_key("players", cfg.detection.player_model_id)
    b_key = cfg.cache_key("ball", cfg.detection.player_model_id)
    pitch_key = cfg.cache_key(
        "pitch",
        cfg.detection.field_model_id,
        f"stride={cfg.pass1.pitch_stride}",
        f"static={cfg.pass1.static_camera}",
        f"samples={cfg.pass1.static_samples}",
    )
    t_key = cfg.cache_key(
        "teams",
        cfg.detection.player_model_id,
        f"fast={cfg.pass1.fast_mode}",
        f"k={cfg.pass1.team_samples_per_track}",
    )

    if cfg.pass1.fast_mode:
        if cache.exists("players", p_key) and cache.exists("ball", b_key):
            players = cache.load("players", p_key)
            ball = cache.load("ball", b_key)
        else:
            _ensure_api_key(cfg)
            players, ball = CombinedTracker(cfg).run()
            if cfg.features.cache:
                cache.save("players", players, p_key)
                cache.save("ball", ball, b_key)
    else:
        def _build_players() -> dict:
            _ensure_api_key(cfg)
            return PlayerTracker(cfg).run()

        def _build_ball() -> dict:
            _ensure_api_key(cfg)
            return BallTracker(cfg).run()

        players = cache.get_or_build("players", _build_players, key=p_key)
        ball = cache.get_or_build("ball", _build_ball, key=b_key)

    def _build_pitch() -> dict:
        _ensure_api_key(cfg)
        return PitchTracker(cfg).run(
            stride=cfg.pass1.pitch_stride,
            static_camera=cfg.pass1.static_camera,
            static_samples=cfg.pass1.static_samples,
        )

    pitch = cache.get_or_build("pitch", _build_pitch, key=pitch_key)
    team_assigner = TeamAssigner(cfg, cache)

    def _assign_teams() -> dict:
        if cfg.pass1.fast_mode:
            team_assigner.fit(cfg.source_video, players_stub=players)
            return team_assigner.assign_fast(
                cfg.source_video,
                players,
                max_samples_per_track=cfg.pass1.team_samples_per_track,
            )
        _ensure_api_key(cfg)
        team_assigner.fit(cfg.source_video)
        return team_assigner.assign(cfg.source_video, players)

    players = cache.get_or_build("players_teams", _assign_teams, key=t_key)
    return players, ball, pitch


# --------------------------------------------------------------------------- #
# Pass 2                                                                       #
# --------------------------------------------------------------------------- #
def run_pass2(
    cfg: Config,
    players: dict,
    ball: dict,
    pitch: dict,
    total_frames: int,
    fps: float,
    video_info=None,
    cache: Optional[StubCache] = None,
) -> dict:
    """Execute Pass-2 analytics, CSV export, heatmaps, and optional video rendering."""
    if cfg.features.temporal_smoothing:
        pitch = HomographySmoother(cfg.smoothing.homography_window).run(pitch)

    if cfg.features.camera_motion and video_info is not None and cache is not None:
        pitch = CameraMotionEstimator(cfg, cache).refine(pitch, video_info)

    if cfg.pass1.pitch_stride > 1 and not cfg.features.camera_motion:
        pitch = _forward_fill_homography(pitch)

    interp = BallInterpolator(
        method=cfg.interpolation.method,
        max_gap=cfg.interpolation.max_gap if cfg.features.ball_interpolation else 0,
    )
    ball_track = interp.run(ball, total_frames)
    n_interp = int(np.count_nonzero(ball_track["interpolated"]))
    print(f"[main] ball interpolation filled {n_interp} frames")

    ball_pitch_cm = transform_points_per_frame(interp.positions(ball_track), pitch)
    players_pitch_cm = transform_rows(bottom_center_from_stub(players), players["frame"], pitch)

    if cfg.features.temporal_smoothing:
        smoother = TrackSmoother(cfg.smoothing.position_window)
        players_pitch_cm = smoother.smooth(players["frame"], players["tracker_id"], players_pitch_cm)
        ball_pitch_cm = smoother.smooth_single(ball_pitch_cm)

    ball_metric_m = ball_pitch_cm / 100.0
    players_metric_m = players_pitch_cm / 100.0

    possession = None
    if cfg.features.possession:
        mask = np.asarray(players["team_id"]) >= 0
        possession = PossessionEstimator(
            assigner=PlayerBallAssigner(cfg.possession.max_distance_m),
            fps=fps,
            window_seconds=cfg.possession.window_seconds,
        ).run(
            ball_metric_m,
            np.asarray(players["frame"])[mask],
            players_metric_m[mask],
            np.asarray(players["team_id"])[mask],
        )
        ov = possession["overall"]
        print(f"[main] possession (overall): TEAM A {ov[0]:.1f}% | TEAM B {ov[1]:.1f}%")

    speed_metrics = None
    if cfg.features.speed_distance:
        speed_metrics, totals = SpeedDistanceEstimator(
            fps=fps,
            smooth_window=cfg.speed_distance.smooth_window,
            max_speed_kmh=cfg.speed_distance.max_speed_kmh,
        ).run(np.asarray(players["frame"]), np.asarray(players["tracker_id"]), players_metric_m)
        top = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)[:3]
        print("[main] top distance covered:", ", ".join(f"#{tid}:{d:.0f}m" for tid, d in top))

    heatmaps = {}
    if cfg.features.heatmaps:
        from .visualization import HeatmapVisualizer

        heatmaps = HeatmapVisualizer(cfg).run(players, players_pitch_cm, ball_pitch_cm)

    csv_path = None
    if cfg.features.csv_export:
        pitch_length_cm, pitch_width_cm = resolve_pitch_dimensions_cm(
            cfg.csv.pitch_length_cm, cfg.csv.pitch_width_cm
        )
        out_csv = (
            cfg.csv.output_path
            if cfg.csv.output_path is not None
            else cfg.target_video.parent / f"{cfg.source_video.stem}_tracking.csv"
        )
        csv_path = CsvExporter.from_config(
            cfg,
            fps=fps,
            pitch_length=pitch_length_cm,
            pitch_width=pitch_width_cm,
        ).write(
            output_path=out_csv,
            players_stub=players,
            players_pitch=players_pitch_cm,
            ball_pitch=ball_pitch_cm,
            possession=possession,
        )

    if cfg.features.render_video and video_info is not None:
        from .visualization import Renderer

        Renderer(cfg).render(
            source_video=cfg.source_video,
            target_video=cfg.target_video,
            video_info=video_info,
            players_stub=players,
            ball_track=ball_track,
            possession=possession,
            speed_metrics=speed_metrics,
        )
        print(f"[main] done -> {cfg.target_video}")

    return {
        "players": players,
        "ball": ball,
        "pitch": pitch,
        "ball_track": ball_track,
        "possession": possession,
        "speed_distance": speed_metrics,
        "heatmaps": heatmaps,
        "csv_path": csv_path,
    }


# --------------------------------------------------------------------------- #
# CLI + Main                                                                   #
# --------------------------------------------------------------------------- #
def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CV Football video-to-analytics/CSV pipeline")
    parser.add_argument("--source", type=Path, help="Input video clip path")
    parser.add_argument("--target-video", type=Path, help="Annotated output video path")
    parser.add_argument("--output-csv", type=Path, help="Output CSV path (enables CSV export)")
    parser.add_argument("--skip-video", action="store_true", help="Skip rendering the output MP4")
    parser.add_argument("--match-id", type=str, help="match_id column value")
    parser.add_argument("--clip-id", type=str, help="clip_id column value (default: video stem)")
    parser.add_argument(
        "--sample-dt",
        type=float,
        help="Export interval in seconds (default: 0.48; <=0 exports every frame)",
    )
    parser.add_argument(
        "--home-team",
        type=int,
        choices=[0, 1],
        help="Raw cluster id (0 or 1) to label as 'Home' (default: auto left-side team)",
    )
    parser.add_argument(
        "--fast-pass1",
        action="store_true",
        help="Use single-pass player+ball detection and per-track team voting",
    )
    parser.add_argument(
        "--static-camera",
        action="store_true",
        help="Estimate median pitch homography from sampled frames (best for fixed tactical cams)",
    )
    parser.add_argument(
        "--pitch-stride",
        type=int,
        help="Run field keypoint detection every N frames (default: 1)",
    )
    parser.add_argument("--no-possession", action="store_true", help="Leave possession_team as Unknown")
    parser.add_argument("--no-cache", action="store_true", help="Disable stub caching")
    parser.add_argument("--camera-motion", action="store_true", help="Enable optical-flow homography fill")
    parser.add_argument("--heatmaps", action="store_true", help="Export pitch heatmap PNGs")
    return parser


def apply_cli_args(cfg: Config, args: argparse.Namespace) -> Config:
    """Return a copy of ``cfg`` with CLI overrides applied."""
    features = cfg.features
    csv_cfg = cfg.csv
    pass1_cfg = cfg.pass1

    if args.output_csv is not None:
        features = replace(features, csv_export=True)
        csv_cfg = replace(csv_cfg, output_path=args.output_csv)
    if args.skip_video:
        features = replace(features, render_video=False)
    if args.no_possession:
        features = replace(features, possession=False)
    if args.no_cache:
        features = replace(features, cache=False)
    if args.camera_motion:
        features = replace(features, camera_motion=True)
    if args.heatmaps:
        features = replace(features, heatmaps=True)

    if args.match_id is not None:
        csv_cfg = replace(csv_cfg, match_id=args.match_id)
    if args.clip_id is not None:
        csv_cfg = replace(csv_cfg, clip_id=args.clip_id)
    if args.sample_dt is not None:
        csv_cfg = replace(csv_cfg, sample_dt=args.sample_dt)
    if args.home_team is not None:
        csv_cfg = replace(csv_cfg, home_team_id=args.home_team)

    if args.fast_pass1:
        pass1_cfg = replace(pass1_cfg, fast_mode=True)
    if args.static_camera:
        pass1_cfg = replace(pass1_cfg, static_camera=True)
    if args.pitch_stride is not None:
        pass1_cfg = replace(pass1_cfg, pitch_stride=max(1, args.pitch_stride))

    return replace(
        cfg,
        source_video=args.source or cfg.source_video,
        target_video=args.target_video or cfg.target_video,
        features=features,
        csv=csv_cfg,
        pass1=pass1_cfg,
    )


def main(cfg: Optional[Config] = None) -> dict:
    if cfg is None:
        args = _build_arg_parser().parse_args()
        cfg = apply_cli_args(Config.from_env(), args)

    cache = StubCache(cfg.stubs_dir, enabled=cfg.features.cache)

    import supervision as sv

    video_info = sv.VideoInfo.from_video_path(str(cfg.source_video))
    fps = cfg.fps_override or video_info.fps
    total_frames = video_info.total_frames
    print(f"[main] video={cfg.source_video} frames={total_frames} fps={fps:.2f} device={cfg.device}")

    players, ball, pitch = build_pass1(cfg, cache)
    return run_pass2(
        cfg=cfg,
        players=players,
        ball=ball,
        pitch=pitch,
        total_frames=total_frames,
        fps=fps,
        video_info=video_info,
        cache=cache,
    )
