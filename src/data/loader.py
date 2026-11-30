"""Data loader for football player-tracking data.

Supports CSV and JSON file formats with configurable column mapping.
Standardizes column names for downstream processing.
"""
import os
import json
from pathlib import Path
from typing import Dict, Any, Optional
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger("data_loader")


class TrackingDataLoader:
    """Configurable loader for raw football tracking datasets."""

    def __init__(self, column_mapping: Optional[Dict[str, str]] = None):
        """Initializes the loader with flexible column mappings.

        Args:
            column_mapping: Mapping from standardized internal names to dataset column names.
        """
        self.column_mapping = column_mapping or {
            "match_id": "match_id",
            "clip_id": "clip_id",
            "timestamp": "timestamp",
            "player_id": "player_id",
            "team_id": "team_id",
            "x": "x",
            "y": "y",
            "player_role": "player_role",
            "jersey_number": "jersey_number",
            "ball_x": "ball_x",
            "ball_y": "ball_y",
            "possession_team": "possession_team",
        }
        # Invert mapping to map from file column -> internal standard column
        self.inv_mapping = {v: k for k, v in self.column_mapping.items() if v}

    def load(self, file_path: str) -> pd.DataFrame:
        """Loads data from CSV or JSON and renames columns to standard names.

        Args:
            file_path: Path to dataset file.

        Returns:
            pd.DataFrame with standardized columns.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Tracking data file not found: {file_path}")

        path_obj = Path(file_path)
        ext = path_obj.suffix.lower()

        logger.info(f"Loading tracking data from: {file_path}")

        if ext == ".csv":
            df = pd.read_csv(file_path)
        elif ext == ".json":
            with open(file_path, "r") as f:
                content = json.load(f)
            if isinstance(content, list):
                df = pd.DataFrame(content)
            elif isinstance(content, dict) and "records" in content:
                df = pd.DataFrame(content["records"])
            else:
                df = pd.DataFrame([content])
        else:
            raise ValueError(f"Unsupported file format: {ext}. Expected .csv or .json")

        logger.info(f"Raw records loaded: {len(df)} rows, {len(df.columns)} columns")

        # Standardize column names
        rename_dict = {}
        for file_col in df.columns:
            if file_col in self.inv_mapping:
                rename_dict[file_col] = self.inv_mapping[file_col]

        df = df.rename(columns=rename_dict)

        # Validate minimum required columns
        required_cols = ["match_id", "clip_id", "timestamp", "player_id", "team_id", "x", "y"]
        missing_required = [c for c in required_cols if c not in df.columns]
        if missing_required:
            raise ValueError(
                f"Dataset missing required standardized columns: {missing_required}. "
                f"Check column_mapping configuration."
            )

        return df
