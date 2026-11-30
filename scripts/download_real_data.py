"""Real-World Football Tracking Data Downloader and Converter.

Fetches open-source tracking datasets (Metrica Sports Open Data),
parses multi-header wide tracking formats, aligns home/away teams and the ball,
filters out inactive/dead-ball sequences, segments matches into tactical clips,
and converts everything to the pipeline's standardized format.
"""
import os
import sys
import io
import argparse
import requests
import numpy as np
import pandas as pd
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils.logger import get_logger

logger = get_logger("data_downloader")

METRICA_GAMES = {
    "game1": {
        "home": "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/Sample_Game_1/Sample_Game_1_RawTrackingData_Home_Team.csv",
        "away": "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/Sample_Game_1/Sample_Game_1_RawTrackingData_Away_Team.csv",
    },
    "game2": {
        "home": "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/Sample_Game_2/Sample_Game_2_RawTrackingData_Home_Team.csv",
        "away": "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/Sample_Game_2/Sample_Game_2_RawTrackingData_Away_Team.csv",
    }
}


def parse_metrica_csv(csv_content: str, team_name: str) -> pd.DataFrame:
    """Parses Metrica wide CSV header structure.

    Rows 0, 1, 2 define: Team, Jersey Number, Player Name / Coordinate.
    """
    lines = csv_content.splitlines()
    if len(lines) < 4:
        raise ValueError("Invalid Metrica CSV: insufficient rows.")

    header_team = lines[0].split(",")
    header_jerseys = lines[1].split(",")
    header_cols = lines[2].split(",")

    new_cols = []
    current_player = None

    for i in range(len(header_cols)):
        col_type = header_cols[i].strip()
        team = header_team[i].strip() if i < len(header_team) else ""
        jersey = header_jerseys[i].strip() if i < len(header_jerseys) else ""

        if col_type in ["Period", "Frame", "Time [s]"]:
            new_cols.append(col_type)
        elif "Ball" in col_type or (team == "" and jersey == "" and "Ball" in header_cols[max(0, i-1)]):
            if "Ball" in col_type:
                new_cols.append("Ball_x")
            else:
                new_cols.append("Ball_y")
        elif col_type.startswith("Player"):
            current_player = f"{team}_{jersey}" if jersey else col_type
            new_cols.append(f"{current_player}_x")
        elif current_player is not None and not col_type:
            new_cols.append(f"{current_player}_y")
            current_player = None
        else:
            new_cols.append(f"col_{i}")

    data_str = "\n".join(lines[3:])
    df = pd.read_csv(io.StringIO(data_str), header=None, names=new_cols, low_memory=False)
    return df


def download_metrica_game(game_key: str = "game1", nrows: int = None) -> pd.DataFrame:
    """Downloads and merges Home and Away tracking data for a Metrica match."""
    urls = METRICA_GAMES.get(game_key)
    if not urls:
        raise ValueError(f"Unknown game key: {game_key}. Choose 'game1' or 'game2'")

    logger.info(f"Downloading Metrica Sports {game_key.upper()} Home tracking data...")
    res_home = requests.get(urls["home"], stream=True)
    res_home.raise_for_status()

    lines_home = []
    for line in res_home.iter_lines(decode_unicode=True):
        if line:
            lines_home.append(line)
        if nrows is not None and len(lines_home) >= nrows + 3:
            break
    df_home = parse_metrica_csv("\n".join(lines_home), "Home")

    logger.info(f"Downloading Metrica Sports {game_key.upper()} Away tracking data...")
    res_away = requests.get(urls["away"], stream=True)
    res_away.raise_for_status()

    lines_away = []
    for line in res_away.iter_lines(decode_unicode=True):
        if line:
            lines_away.append(line)
        if nrows is not None and len(lines_away) >= nrows + 3:
            break
    df_away = parse_metrica_csv("\n".join(lines_away), "Away")

    # Coerce merge keys
    for col in ["Period", "Frame"]:
        df_home[col] = pd.to_numeric(df_home[col], errors="coerce")
        df_away[col] = pd.to_numeric(df_away[col], errors="coerce")
    df_home["Time [s]"] = pd.to_numeric(df_home["Time [s]"], errors="coerce")
    df_away["Time [s]"] = pd.to_numeric(df_away["Time [s]"], errors="coerce")

    # Drop ball columns from away to avoid duplication
    ball_cols_away = [c for c in df_away.columns if "Ball" in c]
    df_away_players = df_away.drop(columns=ball_cols_away, errors="ignore")

    merged = pd.merge(df_home, df_away_players, on=["Period", "Frame", "Time [s]"], how="inner")
    logger.info(f"Merged tracking records for {game_key}: {len(merged)} frames")
    return merged


def convert_metrica_to_long_clips(
    wide_df: pd.DataFrame,
    match_id: str = "metrica_game1",
    clip_duration_sec: float = 10.0,
    sampling_fps: float = 2.0,  # 2.0 Hz sampling rate
    max_clips: int = 60
) -> pd.DataFrame:
    """Segments wide tracking dataframe into sequential tactical clips in standard format."""
    records = []
    native_fps = 25.0
    frame_step = int(round(native_fps / sampling_fps))
    frames_per_clip = int(round(clip_duration_sec * native_fps))

    x_cols = [c for c in wide_df.columns if c.endswith("_x") and not c.startswith("Ball")]
    total_frames = len(wide_df)

    # Stride across the full match timeline to get diverse phases of play
    stride = max(frames_per_clip, (total_frames - frames_per_clip) // max(1, max_clips))

    clip_count = 0
    curr_start = 0

    while curr_start + frames_per_clip <= total_frames and clip_count < max_clips:
        clip_frames = wide_df.iloc[curr_start : curr_start + frames_per_clip : frame_step]
        curr_start += stride

        # Quality check: ensure active play (at least 14 players detected with valid coordinates)
        valid_players = 0
        for x_c in x_cols:
            if clip_frames[x_c].notnull().mean() > 0.7:
                valid_players += 1

        if valid_players < 14:
            # Dead period / stoppage, skip
            continue

        clip_id = f"{match_id}_clip_{clip_count + 1:03d}"
        first_time = float(clip_frames["Time [s]"].iloc[0])

        for _, row in clip_frames.iterrows():
            rel_timestamp = round(float(row["Time [s]"] - first_time), 2)
            ball_x = float(row.get("Ball_x", np.nan))
            ball_y = float(row.get("Ball_y", np.nan))

            for x_col in x_cols:
                y_col = x_col[:-2] + "_y"
                if y_col not in row:
                    continue

                x_val = row[x_col]
                y_val = row[y_col]

                if pd.isna(x_val) or pd.isna(y_val):
                    continue

                prefix = x_col[:-2]
                parts = prefix.split("_")
                team_name = parts[0] if len(parts) > 0 else "Team"
                jersey = parts[1] if len(parts) > 1 else prefix

                records.append({
                    "match_id": match_id,
                    "clip_id": clip_id,
                    "timestamp": rel_timestamp,
                    "player_id": prefix,
                    "team_id": team_name,
                    "x": float(x_val),
                    "y": float(y_val),
                    "player_role": "GK" if jersey in ["11", "25"] else "Player",
                    "jersey_number": jersey,
                    "ball_x": None if pd.isna(ball_x) else ball_x,
                    "ball_y": None if pd.isna(ball_y) else ball_y,
                    "possession_team": "Unknown"
                })

        clip_count += 1

    df_out = pd.DataFrame(records)
    logger.info(f"Converted {match_id} into {clip_count} tactical clips ({len(df_out)} player observations).")
    return df_out


def download_and_prepare_real_dataset(
    output_path: str = "data/raw/real_metrica_tracking.csv",
    num_matches: int = 2,
    clips_per_match: int = 60,
    clip_duration_sec: float = 10.0,
    sampling_fps: float = 2.0,
    nrows_per_game: int = 50000
) -> str:
    """Downloads real Metrica tracking data across full matches, formats and saves to data/raw."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    all_dfs = []

    game_keys = ["game1", "game2"][:num_matches]
    for g_key in game_keys:
        match_id = f"metrica_{g_key}"
        try:
            wide_df = download_metrica_game(g_key, nrows=nrows_per_game)
            clip_df = convert_metrica_to_long_clips(
                wide_df=wide_df,
                match_id=match_id,
                clip_duration_sec=clip_duration_sec,
                sampling_fps=sampling_fps,
                max_clips=clips_per_match
            )
            all_dfs.append(clip_df)
        except Exception as e:
            logger.error(f"Failed to fetch {g_key}: {e}")

    if not all_dfs:
        raise RuntimeError("Could not download any real-world match tracking data.")

    combined_df = pd.concat(all_dfs, ignore_index=True)
    combined_df.to_csv(output_path, index=False)
    logger.info(f"Successfully saved expanded real-world tracking dataset to: {output_path}")

    print("\n" + "=" * 80)
    print("EXPANDED REAL-WORLD FOOTBALL TRACKING DATASET READY")
    print("=" * 80)
    print(f"Dataset Output:       {output_path}")
    print(f"Data Origin:          Metrica Sports Open Data (Real Professional Matches)")
    print(f"Total Matches:        {combined_df['match_id'].nunique()}")
    print(f"Total Tactical Clips: {combined_df['clip_id'].nunique()}")
    print(f"Total Observations:   {len(combined_df)}")
    print(f"Unique Players:       {combined_df['player_id'].nunique()}")
    print("=" * 80 + "\n")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download real-world football tracking data.")
    parser.add_argument("--output", type=str, default="data/raw/real_metrica_tracking.csv")
    parser.add_argument("--matches", type=int, default=2)
    parser.add_argument("--clips_per_match", type=int, default=60)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--nrows", type=int, default=60000)
    args = parser.parse_args()

    download_and_prepare_real_dataset(
        output_path=args.output,
        num_matches=args.matches,
        clips_per_match=args.clips_per_match,
        clip_duration_sec=args.duration,
        sampling_fps=args.fps,
        nrows_per_game=args.nrows
    )
