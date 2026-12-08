# CV Pipeline — Broadcast & Tactical Video to Metrica-Style Tracking CSV

Two-pass computer vision pipeline that extracts player, goalkeeper, ball, and pitch homography tracks from match video and exports standardized 25-column tracking CSVs directly consumable by the ST-GNN tactical analysis pipeline (`../scripts/preprocess.py`).

## Package Structure

```text
cv_pipeline/
├── __init__.py              # Package exports (Config, build_pass1, run_pass2, main)
├── __main__.py              # Allows `python -m cv_pipeline`
├── main.py                  # Standalone CLI entrypoint
├── config.py                # Environment-configurable dataclasses & feature flags
├── pipeline.py              # Two-pass orchestration (Pass 1 stubs -> Pass 2 analytics/CSV)
├── tracking/                # Pass 1: Roboflow detection, ByteTrack, pitch keypoints, SigLIP teams
│   ├── base.py
│   ├── player_tracker.py
│   ├── ball_tracker.py
│   ├── combined_tracker.py
│   ├── pitch_tracker.py
│   └── team_assigner.py
├── geometry/                # Homography projection, optical-flow camera motion, ball interp & smoothing
│   ├── homography.py
│   ├── camera_motion.py
│   ├── ball_interpolator.py
│   └── smoothing.py
├── analytics/               # Pass 2: ball-player possession & speed/distance metrics
│   ├── possession.py
│   └── speed_distance.py
├── io/                      # Compressed .npz stub cache & 25-column Metrica-style CSV exporter
│   ├── stub_cache.py
│   └── csv_exporter.py
├── visualization/           # Annotated MP4 video renderer & pitch occupancy heatmaps
│   ├── renderer.py
│   └── heatmap.py
├── notebooks/               # Original reference Colab notebook
│   └── football_ai.ipynb
├── tests/                   # Pass-2 & CSV pipeline unit tests
│   └── test_csv_pipeline.py
└── requirements.txt
```

## Quick Usage

Run from the repository root:

```bash
export ROBOFLOW_API_KEY="your_api_key"

# Export Metrica-style tracking CSV from a match video (skip video rendering for speed)
python -m cv_pipeline \
  --source path/to/match_clip.mp4 \
  --output-csv data/raw/custom_tracking.csv \
  --skip-video \
  --fast-pass1 \
  --match-id custom_match_1
```

Or run via `cv_pipeline/main.py`:

```bash
python cv_pipeline/main.py --help
```

## Unit Tests

```bash
pytest cv_pipeline/tests/ -v
```
