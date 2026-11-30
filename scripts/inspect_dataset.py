"""Dataset Inspection Tool.

Inspects raw tracking files to report schema, missing columns,
sample rows, match/clip counts, and check compatibility with the pipeline.
"""
import os
import sys
import json
import argparse
import pandas as pd
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("dataset_inspector")


def inspect_dataset(file_path: str, config_path: str = "configs/config.yaml"):
    """Inspects a dataset file against expected column mappings."""
    config = load_config(config_path)
    col_map = config.dataset.column_mapping

    print("=" * 80)
    print("FOOTBALL TRACKING DATASET INSPECTION")
    print("=" * 80)
    print(f"Target File: {file_path}")

    if not os.path.exists(file_path):
        print(f"\n[ERROR] File not found at path: {file_path}")
        print("No tracking dataset was detected at this location.")
        print("To download real tracking data, run:")
        print("  python3 scripts/download_real_data.py")
        return False

    file_ext = Path(file_path).suffix.lower()
    if file_ext == ".csv":
        df = pd.read_csv(file_path, nrows=5000)
    elif file_ext == ".json":
        with open(file_path, "r") as f:
            data = json.load(f)
        if isinstance(data, list):
            df = pd.DataFrame(data[:5000])
        elif isinstance(data, dict) and "records" in data:
            df = pd.DataFrame(data["records"][:5000])
        else:
            df = pd.DataFrame([data])
    else:
        print(f"[ERROR] Unsupported file extension: {file_ext}. Supported: .csv, .json")
        return False

    print(f"\nSuccessfully loaded sample rows ({len(df)} rows).")
    print(f"Available Columns: {list(df.columns)}\n")

    print("-" * 50)
    print("Column Mapping Verification:")
    print("-" * 50)
    required_keys = ["match_id", "clip_id", "timestamp", "player_id", "team_id", "x", "y"]
    optional_keys = ["player_role", "jersey_number", "ball_x", "ball_y", "possession_team"]

    all_required_present = True
    for key in required_keys:
        mapped_col = col_map.get(key, key)
        present = mapped_col in df.columns
        status = "FOUND" if present else "MISSING"
        if not present:
            all_required_present = False
        print(f"  [Required] {key:<12} -> '{mapped_col}': {status}")

    for key in optional_keys:
        mapped_col = col_map.get(key, key)
        present = mapped_col in df.columns
        status = "FOUND" if present else "NOT PRESENT (Optional)"
        print(f"  [Optional] {key:<16} -> '{mapped_col}': {status}")

    print("\n" + "-" * 50)
    print("Sample Data Summary:")
    print("-" * 50)
    if "is_synthetic" in df.columns:
        df = df.drop(columns=["is_synthetic"], errors="ignore")

    mapped_match = col_map.get("match_id", "match_id")
    mapped_clip = col_map.get("clip_id", "clip_id")
    mapped_player = col_map.get("player_id", "player_id")

    if mapped_match in df.columns:
        print(f"  Matches in sample: {df[mapped_match].nunique()} (Unique IDs: {list(df[mapped_match].unique()[:5])})")
    if mapped_clip in df.columns:
        print(f"  Clips in sample: {df[mapped_clip].nunique()}")
    if mapped_player in df.columns:
        print(f"  Unique Players in sample: {df[mapped_player].nunique()}")

    print("\nFirst 3 Records Preview:")
    print(df.head(3).to_string())

    print("\nNull Value Counts:")
    print(df.isnull().sum())

    print("=" * 80)
    if all_required_present:
        print("[SUCCESS] Dataset matches all required schema fields!")
        return True
    else:
        print("[WARNING] Some required columns are missing based on configs/config.yaml mappings.")
        print("Please update configs/config.yaml column_mapping section.")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect football tracking dataset.")
    parser.add_argument("--file", type=str, default=None, help="Path to CSV/JSON dataset file.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    target = args.file or cfg.dataset.file_path
    inspect_dataset(target, args.config)
