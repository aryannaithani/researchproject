"""Preprocessing pipeline for football player-tracking data.

Handles cleaning, validation, coordinate normalization, chronological sorting,
kinematic calculation (velocity and acceleration), and report generation.
"""
import os
import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger("preprocessor")


class TrackingPreprocessor:
    """Preprocesses raw player-tracking dataframe into structured kinematic sequences."""

    def __init__(
        self,
        x_min: float = 0.0,
        x_max: float = 105.0,
        y_min: float = 0.0,
        y_max: float = 68.0,
        normalize_to_unit: bool = True,
        max_velocity_threshold: float = 12.5,
        calculate_acceleration: bool = True,
        min_clip_frames: int = 10,
        max_delta_t_for_diff: float = 2.0
    ):
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.normalize_to_unit = normalize_to_unit
        self.max_velocity_threshold = max_velocity_threshold
        self.calculate_acceleration = calculate_acceleration
        self.min_clip_frames = min_clip_frames
        self.max_delta_t_for_diff = max_delta_t_for_diff

    def process(self, raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Executes the full preprocessing pipeline.

        Args:
            raw_df: Raw dataframe with standardized columns.

        Returns:
            Tuple of (cleaned_and_featured_df, preprocessing_report_dict)
        """
        logger.info("Starting tracking data preprocessing...")
        raw_count = len(raw_df)

        report = {
            "initial_raw_records": raw_count,
            "initial_matches": int(raw_df["match_id"].nunique()),
            "initial_clips": int(raw_df["clip_id"].nunique()),
            "initial_unique_players": int(raw_df["player_id"].nunique()),
            "missing_values_before_clean": raw_df.isnull().sum().to_dict(),
            "invalid_records_removed": 0,
            "clips_dropped_short_length": 0
        }

        # 1. Type validation and basic cleansing
        df = raw_df.copy()

        # Coerce numeric fields
        for num_col in ["timestamp", "x", "y"]:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

        if "ball_x" in df.columns:
            df["ball_x"] = pd.to_numeric(df["ball_x"], errors="coerce")
        if "ball_y" in df.columns:
            df["ball_y"] = pd.to_numeric(df["ball_y"], errors="coerce")

        # Drop records with null required values
        valid_mask = df["timestamp"].notnull() & df["x"].notnull() & df["y"].notnull() & df["player_id"].notnull()
        invalid_count = int((~valid_mask).sum())
        df = df[valid_mask].copy()
        report["invalid_records_removed"] += invalid_count

        # Ensure timestamps are non-negative
        time_mask = df["timestamp"] >= 0.0
        invalid_time = int((~time_mask).sum())
        df = df[time_mask].copy()
        report["invalid_records_removed"] += invalid_time

        # Ensure player_id and team_id are strings
        df["player_id"] = df["player_id"].astype(str)
        df["team_id"] = df["team_id"].astype(str)
        df["clip_id"] = df["clip_id"].astype(str)
        df["match_id"] = df["match_id"].astype(str)

        # 2. Sort chronologically: group by clip, player, and sort by timestamp
        df = df.sort_values(by=["match_id", "clip_id", "player_id", "timestamp"]).reset_index(drop=True)

        # 3. Coordinate Normalization
        if self.normalize_to_unit:
            x_range = max(self.x_max - self.x_min, 1e-5)
            y_range = max(self.y_max - self.y_min, 1e-5)
            df["norm_x"] = np.clip((df["x"] - self.x_min) / x_range, 0.0, 1.0)
            df["norm_y"] = np.clip((df["y"] - self.y_min) / y_range, 0.0, 1.0)
            if "ball_x" in df.columns and "ball_y" in df.columns:
                df["norm_ball_x"] = np.clip((df["ball_x"] - self.x_min) / x_range, 0.0, 1.0)
                df["norm_ball_y"] = np.clip((df["ball_y"] - self.y_min) / y_range, 0.0, 1.0)
        else:
            df["norm_x"] = df["x"]
            df["norm_y"] = df["y"]
            if "ball_x" in df.columns:
                df["norm_ball_x"] = df["ball_x"]
                df["norm_ball_y"] = df["ball_y"]

        # 4. Kinematics calculation: Velocity
        # Group by [clip_id, player_id] to calculate delta_t, vx, vy
        # We preserve player identities across consecutive frames
        grouped = df.groupby(["clip_id", "player_id"])
        dt = grouped["timestamp"].diff().fillna(0.0)
        dx = grouped["x"].diff().fillna(0.0)
        dy = grouped["y"].diff().fillna(0.0)

        # Valid transition condition: dt > 0 and dt <= max_delta_t_for_diff
        valid_dt = (dt > 1e-4) & (dt <= self.max_delta_t_for_diff)

        vx = np.where(valid_dt, dx / dt, 0.0)
        vy = np.where(valid_dt, dy / dt, 0.0)
        speed = np.sqrt(vx**2 + vy**2)

        # Cap unrealistic velocities (physical constraint filtering)
        high_speed_mask = speed > self.max_velocity_threshold
        report["excessive_speed_clipped_records"] = int(high_speed_mask.sum())
        if high_speed_mask.any():
            scale_factor = self.max_velocity_threshold / np.maximum(speed, 1e-5)
            vx = np.where(high_speed_mask, vx * scale_factor, vx)
            vy = np.where(high_speed_mask, vy * scale_factor, vy)
            speed = np.where(high_speed_mask, self.max_velocity_threshold, speed)

        df["velocity_x"] = vx
        df["velocity_y"] = vy
        df["speed"] = speed

        # 5. Kinematics calculation: Acceleration (optional)
        if self.calculate_acceleration:
            grouped = df.groupby(["clip_id", "player_id"])
            dvx = grouped["velocity_x"].diff().fillna(0.0)
            dvy = grouped["velocity_y"].diff().fillna(0.0)
            dt_acc = grouped["timestamp"].diff().fillna(0.0)
            valid_dt_acc = (dt_acc > 1e-4) & (dt_acc <= self.max_delta_t_for_diff)

            ax = np.where(valid_dt_acc, dvx / dt_acc, 0.0)
            ay = np.where(valid_dt_acc, dvy / dt_acc, 0.0)
            acc_mag = np.sqrt(ax**2 + ay**2)
            df["acceleration_x"] = ax
            df["acceleration_y"] = ay
            df["acceleration_mag"] = acc_mag

        # 6. Team identity encoding (0 or 1 binary representation within clip)
        # Sort team IDs to have consistent assignment
        teams = sorted(df["team_id"].unique())
        team_to_int = {t: idx for idx, t in enumerate(teams)}
        df["team_encoded"] = df["team_id"].map(team_to_int).fillna(0).astype(int)

        # 7. Ball relative distance if ball is tracked
        if "norm_ball_x" in df.columns and "norm_ball_y" in df.columns and df["norm_ball_x"].notnull().any():
            df["dist_to_ball"] = np.sqrt(
                (df["norm_x"] - df["norm_ball_x"])**2 + (df["norm_y"] - df["norm_ball_y"])**2
            ).fillna(0.0)
        else:
            df["dist_to_ball"] = 0.0

        # 8. Filter out clips with too few timestamps
        clip_lengths = df.groupby("clip_id")["timestamp"].nunique()
        valid_clips = clip_lengths[clip_lengths >= self.min_clip_frames].index
        dropped_clips = clip_lengths[clip_lengths < self.min_clip_frames].index
        report["clips_dropped_short_length"] = len(dropped_clips)

        df = df[df["clip_id"].isin(valid_clips)].copy()

        # Sort by clip_id, timestamp, player_id for graph sequence construction
        df = df.sort_values(by=["match_id", "clip_id", "timestamp", "player_id"]).reset_index(drop=True)

        # Compile final report statistics
        report["final_valid_records"] = len(df)
        report["final_matches"] = int(df["match_id"].nunique())
        report["final_clips"] = int(df["clip_id"].nunique())
        report["final_unique_players"] = int(df["player_id"].nunique())
        report["final_unique_timestamps"] = int(df["timestamp"].nunique())
        report["velocity_stats"] = {
            "mean_speed": float(df["speed"].mean()),
            "max_speed": float(df["speed"].max()),
            "std_speed": float(df["speed"].std())
        }
        report["coordinate_bounds"] = {
            "raw_x_min": float(df["x"].min()), "raw_x_max": float(df["x"].max()),
            "raw_y_min": float(df["y"].min()), "raw_y_max": float(df["y"].max()),
            "norm_x_min": float(df["norm_x"].min()), "norm_x_max": float(df["norm_x"].max()),
            "norm_y_min": float(df["norm_y"].min()), "norm_y_max": float(df["norm_y"].max())
        }

        logger.info(
            f"Preprocessing complete. Cleaned records: {len(df)}, "
            f"Clips: {report['final_clips']}, Matches: {report['final_matches']}"
        )
        return df, report


def save_preprocessing_report(report: Dict[str, Any], output_dir: str = "outputs/reports") -> Tuple[str, str]:
    """Saves preprocessing report as both JSON and readable TXT."""
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "preprocessing_report.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    txt_path = os.path.join(output_dir, "preprocessing_report.txt")
    with open(txt_path, "w") as f:
        f.write("=" * 80 + "\n")
        f.write("FOOTBALL TRACKING DATA PREPROCESSING REPORT\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Initial Raw Records:             {report['initial_raw_records']}\n")
        f.write(f"Initial Matches:                 {report['initial_matches']}\n")
        f.write(f"Initial Clips:                   {report['initial_clips']}\n")
        f.write(f"Initial Unique Players:          {report['initial_unique_players']}\n")
        f.write(f"Invalid Records Removed:         {report['invalid_records_removed']}\n")
        f.write(f"Clips Dropped (< min frames):    {report['clips_dropped_short_length']}\n\n")
        f.write(f"Final Valid Records:             {report['final_valid_records']}\n")
        f.write(f"Final Matches:                   {report['final_matches']}\n")
        f.write(f"Final Clips:                     {report['final_clips']}\n")
        f.write(f"Final Unique Players:            {report['final_unique_players']}\n")
        f.write(f"Total Unique Timestamps:         {report['final_unique_timestamps']}\n\n")
        f.write("Speed Statistics (m/s):\n")
        f.write(f"  Mean Speed:                    {report['velocity_stats']['mean_speed']:.3f}\n")
        f.write(f"  Max Speed:                     {report['velocity_stats']['max_speed']:.3f}\n")
        f.write(f"  Std Speed:                     {report['velocity_stats']['std_speed']:.3f}\n\n")
        f.write("Coordinate Bounds:\n")
        f.write(f"  Raw X: [{report['coordinate_bounds']['raw_x_min']:.2f}, {report['coordinate_bounds']['raw_x_max']:.2f}]\n")
        f.write(f"  Raw Y: [{report['coordinate_bounds']['raw_y_min']:.2f}, {report['coordinate_bounds']['raw_y_max']:.2f}]\n")
        f.write(f"  Norm X: [{report['coordinate_bounds']['norm_x_min']:.3f}, {report['coordinate_bounds']['norm_x_max']:.3f}]\n")
        f.write(f"  Norm Y: [{report['coordinate_bounds']['norm_y_min']:.3f}, {report['coordinate_bounds']['norm_y_max']:.3f}]\n")
        f.write("=" * 80 + "\n")

    logger.info(f"Saved preprocessing report to {json_path} and {txt_path}")
    return json_path, txt_path
