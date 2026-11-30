"""Unit tests for tracking data loader and preprocessor."""
import pytest
import numpy as np
import pandas as pd
from src.data.loader import TrackingDataLoader
from src.data.preprocessing import TrackingPreprocessor


def create_sample_raw_dataframe():
    """Helper creating minimal test dataframe."""
    records = []
    # 2 players across 3 timestamps
    for t in [0.0, 0.5, 1.0]:
        records.append({
            "match_id": "m1", "clip_id": "c1", "timestamp": t,
            "player_id": "p1", "team_id": "TeamA", "x": 10.0 + t * 2.0, "y": 20.0 + t * 1.0
        })
        records.append({
            "match_id": "m1", "clip_id": "c1", "timestamp": t,
            "player_id": "p2", "team_id": "TeamB", "x": 50.0 - t * 1.0, "y": 30.0
        })
    return pd.DataFrame(records)


def test_loader_standardization(tmp_path):
    df = create_sample_raw_dataframe()
    # Rename columns to test flexible mapping
    custom_df = df.rename(columns={"player_id": "track_id", "team_id": "side"})
    csv_path = tmp_path / "custom_tracking.csv"
    custom_df.to_csv(csv_path, index=False)

    col_map = {
        "match_id": "match_id",
        "clip_id": "clip_id",
        "timestamp": "timestamp",
        "player_id": "track_id",
        "team_id": "side",
        "x": "x",
        "y": "y"
    }
    loader = TrackingDataLoader(column_mapping=col_map)
    loaded_df = loader.load(str(csv_path))

    assert "player_id" in loaded_df.columns
    assert "team_id" in loaded_df.columns
    assert len(loaded_df) == 6


def test_preprocessing_kinematics():
    df = create_sample_raw_dataframe()
    preprocessor = TrackingPreprocessor(
        x_min=0.0, x_max=100.0,
        y_min=0.0, y_max=50.0,
        normalize_to_unit=True,
        min_clip_frames=2
    )

    cleaned_df, report = preprocessor.process(df)

    assert "norm_x" in cleaned_df.columns
    assert "norm_y" in cleaned_df.columns
    assert "velocity_x" in cleaned_df.columns
    assert "velocity_y" in cleaned_df.columns
    assert "speed" in cleaned_df.columns
    assert "team_encoded" in cleaned_df.columns

    # Check normalization within [0, 1]
    assert cleaned_df["norm_x"].between(0.0, 1.0).all()
    assert cleaned_df["norm_y"].between(0.0, 1.0).all()

    # Verify velocity calculation for p1: dx = (11.0 - 10.0) = 1.0 / 0.5s = 2.0 m/s
    p1_data = cleaned_df[cleaned_df["player_id"] == "p1"].sort_values("timestamp")
    assert pytest.approx(p1_data["velocity_x"].iloc[1], 0.01) == 2.0
    assert pytest.approx(p1_data["velocity_y"].iloc[1], 0.01) == 1.0


def test_invalid_records_handling():
    records = [
        {"match_id": "m1", "clip_id": "c1", "timestamp": 0.0, "player_id": "p1", "team_id": "A", "x": 10.0, "y": 20.0},
        {"match_id": "m1", "clip_id": "c1", "timestamp": 0.5, "player_id": "p1", "team_id": "A", "x": np.nan, "y": 20.0}, # invalid NaN
        {"match_id": "m1", "clip_id": "c1", "timestamp": -1.0, "player_id": "p1", "team_id": "A", "x": 10.0, "y": 20.0}, # invalid negative time
    ]
    df = pd.DataFrame(records)
    preprocessor = TrackingPreprocessor(min_clip_frames=1)
    cleaned_df, report = preprocessor.process(df)

    assert len(cleaned_df) == 1
    assert report["invalid_records_removed"] == 2
