"""Unit tests for the CV pipeline CSV exporter and Pass-2 analytics."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cv_pipeline.config import ClassIds, Config
from cv_pipeline.io import CSV_COLUMNS, CsvExporter
from cv_pipeline.pipeline import _build_arg_parser, apply_cli_args, run_pass2

SAMPLE_HEADER = (
    "match_id,clip_id,timestamp,player_id,team_id,x,y,player_role,jersey_number,"
    "ball_x,ball_y,possession_team,is_synthetic,norm_x,norm_y,norm_ball_x,norm_ball_y,"
    "velocity_x,velocity_y,speed,acceleration_x,acceleration_y,acceleration_mag,"
    "team_encoded,dist_to_ball"
).split(",")


def test_csv_matches_reference_sample_math(tmp_path: Path) -> None:
    """Verify exact column names, row ordering, and finite-diff kinematics against the sample."""
    assert list(CSV_COLUMNS) == SAMPLE_HEADER

    fps = 25.0
    pitch_length = 12000.0
    pitch_width = 7000.0

    players_stub = {
        "frame": np.array([0, 0, 0, 0, 12, 12, 12, 24, 24, 24], dtype=np.int32),
        "tracker_id": np.array([15, 1, 11, 99, 15, 1, 11, 15, 1, 11], dtype=np.int32),
        "class_id": np.array([2, 2, 1, 3, 2, 2, 1, 2, 2, 1], dtype=np.int32),
        "team_id": np.array([1, 0, 0, -1, 1, 0, 0, 1, 0, 0], dtype=np.int32),
    }

    players_norm = np.array(
        [
            [0.58393, 0.20794],
            [0.32648, 0.65322],
            [0.00082, 0.48238],
            [0.50000, 0.50000],
            [0.57760, 0.20929],
            [0.32544, 0.64232],
            [0.00063, 0.48054],
            [0.56708, 0.19903],
            [0.32403, 0.62373],
            [0.00065, 0.48132],
        ],
        dtype=np.float64,
    )
    players_pitch = np.column_stack(
        [players_norm[:, 0] * pitch_length, players_norm[:, 1] * pitch_width]
    )

    ball_pitch = np.full((25, 2), np.nan, dtype=np.float64)
    ball_pitch[0] = [0.45472 * pitch_length, 0.38709 * pitch_width]
    ball_pitch[12] = [0.56834 * pitch_length, 0.27283 * pitch_width]
    ball_pitch[24] = [0.56818 * pitch_length, 0.19965 * pitch_width]

    out_csv = tmp_path / "sample_out.csv"
    exporter = CsvExporter(
        match_id="metrica_game1",
        clip_id="metrica_game1_clip_001",
        fps=fps,
        pitch_length=pitch_length,
        pitch_width=pitch_width,
        sample_dt=0.48,
        home_team_id=0,
        classes=ClassIds(),
    )
    exporter.write(out_csv, players_stub, players_pitch, ball_pitch, possession=None)

    with open(out_csv, "r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    assert len(rows) == 9
    assert [r["player_id"] for r in rows[:3]] == ["Away_15", "Home_1", "Home_11"]

    r0 = rows[0]
    assert r0["match_id"] == "metrica_game1"
    assert r0["clip_id"] == "metrica_game1_clip_001"
    assert float(r0["timestamp"]) == 0.0
    assert r0["team_id"] == "Away"
    assert r0["player_role"] == "Player"
    assert r0["jersey_number"] == "15"
    assert r0["possession_team"] == "Unknown"
    assert r0["is_synthetic"] == "False"
    assert r0["team_encoded"] == "0"
    assert float(r0["velocity_x"]) == 0.0
    assert float(r0["speed"]) == 0.0
    assert float(r0["acceleration_mag"]) == 0.0
    assert float(r0["dist_to_ball"]) == pytest.approx(0.2208844643699506, rel=1e-9)

    r2 = rows[2]
    assert r2["player_role"] == "GK"
    assert r2["team_encoded"] == "1"
    assert float(r2["dist_to_ball"]) == pytest.approx(0.46379456023114374, rel=1e-9)

    r3 = rows[3]
    assert float(r3["timestamp"]) == 0.48
    assert r3["player_id"] == "Away_15"
    assert float(r3["velocity_x"]) == pytest.approx(-0.0131875, rel=1e-9)
    assert float(r3["velocity_y"]) == pytest.approx(0.0028125, rel=1e-9)
    assert float(r3["speed"]) == pytest.approx(0.013484076256829647, rel=1e-9)
    assert float(r3["acceleration_x"]) == pytest.approx(-0.027473958333333107, rel=1e-9)
    assert float(r3["acceleration_y"]) == pytest.approx(0.005859375, rel=1e-9)
    assert float(r3["acceleration_mag"]) == pytest.approx(0.028091825535061763, rel=1e-9)
    assert float(r3["dist_to_ball"]) == pytest.approx(0.06421120774444289, rel=1e-9)

    r6 = rows[6]
    assert float(r6["timestamp"]) == 0.96
    assert r6["player_id"] == "Away_15"
    assert float(r6["velocity_x"]) == pytest.approx(-0.021916666666666612, rel=1e-9)
    assert float(r6["velocity_y"]) == pytest.approx(-0.021374999999999984, rel=1e-9)
    assert float(r6["speed"]) == pytest.approx(0.030614227130172252, rel=1e-9)
    assert float(r6["acceleration_x"]) == pytest.approx(-0.018185763888889005, rel=1e-9)
    assert float(r6["acceleration_y"]) == pytest.approx(-0.050390624999999925, rel=1e-9)
    assert float(r6["acceleration_mag"]) == pytest.approx(0.05357179384819064, rel=1e-9)
    assert float(r6["dist_to_ball"]) == pytest.approx(0.00126269552941315, rel=1e-9)


def test_run_pass2_end_to_end_csv_and_possession(tmp_path: Path, monkeypatch) -> None:
    """Verify full Pass-2 execution (interpolation, cm->m possession, speed, CSV export)."""
    monkeypatch.setenv("ENABLE_CSV_EXPORT", "1")
    monkeypatch.setenv("ENABLE_RENDER_VIDEO", "0")
    monkeypatch.setenv("ENABLE_TEMPORAL_SMOOTHING", "0")
    monkeypatch.setenv("SOURCE_VIDEO", str(tmp_path / "tactical_clip.mp4"))
    monkeypatch.setenv("TARGET_VIDEO", str(tmp_path / "out.mp4"))
    monkeypatch.setenv("STUBS_DIR", str(tmp_path / "stubs"))
    monkeypatch.setenv("PITCH_LENGTH_CM", "12000")
    monkeypatch.setenv("PITCH_WIDTH_CM", "7000")

    out_csv = tmp_path / "clip.csv"
    args = _build_arg_parser().parse_args(
        [
            "--output-csv", str(out_csv),
            "--skip-video",
            "--match-id", "m1",
            "--clip-id", "c1",
            "--sample-dt", "0.48",
        ]
    )
    cfg = apply_cli_args(Config.from_env(), args)

    total_frames = 25
    fps = 25.0
    h_scale10 = np.diag([10.0, 10.0, 1.0])
    pitch = {
        "frame": np.arange(total_frames, dtype=np.int32),
        "H": np.repeat(h_scale10[None, :, :], total_frames, axis=0),
        "valid": np.ones(total_frames, dtype=bool),
    }

    frames, tids, x1, y1, x2, y2, cls_ids, teams = [], [], [], [], [], [], [], []
    for f in range(total_frames):
        px1 = 200.0 + f * 0.5
        frames.append(f); tids.append(1); x1.append(px1 - 5); y1.append(300); x2.append(px1 + 5); y2.append(350)
        cls_ids.append(2); teams.append(0)
        px2 = 900.0 - f * 0.5
        frames.append(f); tids.append(2); x1.append(px2 - 5); y1.append(300); x2.append(px2 + 5); y2.append(350)
        cls_ids.append(2); teams.append(1)

    players = {
        "frame": np.asarray(frames, dtype=np.int32),
        "tracker_id": np.asarray(tids, dtype=np.int32),
        "x1": np.asarray(x1, dtype=np.float32),
        "y1": np.asarray(y1, dtype=np.float32),
        "x2": np.asarray(x2, dtype=np.float32),
        "y2": np.asarray(y2, dtype=np.float32),
        "class_id": np.asarray(cls_ids, dtype=np.int32),
        "team_id": np.asarray(teams, dtype=np.int32),
        "confidence": np.ones(len(frames), dtype=np.float32),
    }

    ball = {
        "frame": np.array([0, 24], dtype=np.int32),
        "x1": np.array([200.0, 212.0], dtype=np.float32),
        "y1": np.array([345.0, 345.0], dtype=np.float32),
        "x2": np.array([210.0, 222.0], dtype=np.float32),
        "y2": np.array([350.0, 350.0], dtype=np.float32),
        "confidence": np.array([0.9, 0.9], dtype=np.float32),
    }

    res = run_pass2(cfg, players, ball, pitch, total_frames=total_frames, fps=fps)

    assert res["csv_path"] == out_csv
    assert out_csv.exists()
    assert res["possession"]["overall"][0] == pytest.approx(100.0)
    assert res["possession"]["overall"][1] == pytest.approx(0.0)

    with open(out_csv, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == SAMPLE_HEADER
        rows = list(reader)

    assert len(rows) == 6
    assert sorted({float(r["timestamp"]) for r in rows}) == [0.0, 0.48, 0.96]
    assert all(r["possession_team"] == "Home" for r in rows)
    home_rows = [r for r in rows if r["team_id"] == "Home"]
    assert all(r["player_id"] == "Home_1" and r["team_encoded"] == "1" for r in home_rows)
