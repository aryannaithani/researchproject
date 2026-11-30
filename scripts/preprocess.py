"""Standalone Preprocessing Script.

Executes data loading, cleaning, coordinate normalization, velocity calculation,
and report generation from command line.
"""
import os
import sys
import argparse
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils.config import load_config
from src.utils.logger import get_logger
from src.data.loader import TrackingDataLoader
from src.data.preprocessing import TrackingPreprocessor, save_preprocessing_report

logger = get_logger("preprocess_script")


def run_preprocessing(config_path: str = "configs/config.yaml", input_file: str = None, output_file: str = None):
    config = load_config(config_path)

    target_input = input_file or config.dataset.file_path
    if not os.path.exists(target_input):
        logger.warning(f"Input tracking file not found at: {target_input}. Downloading real-world Metrica tracking data...")
        from scripts.download_real_data import download_and_prepare_real_dataset
        download_and_prepare_real_dataset(output_path=target_input)

    # Initialize loader
    col_map = config.dataset.column_mapping.to_dict() if hasattr(config.dataset.column_mapping, "to_dict") else dict(config.dataset.column_mapping)
    loader = TrackingDataLoader(column_mapping=col_map)
    raw_df = loader.load(target_input)

    # Initialize preprocessor
    pitch_cfg = config.dataset.pitch
    prep_cfg = config.dataset.preprocessing

    preprocessor = TrackingPreprocessor(
        x_min=float(pitch_cfg.x_min),
        x_max=float(pitch_cfg.x_max),
        y_min=float(pitch_cfg.y_min),
        y_max=float(pitch_cfg.y_max),
        normalize_to_unit=bool(pitch_cfg.normalize_to_unit),
        max_velocity_threshold=float(prep_cfg.max_velocity_threshold),
        calculate_acceleration=bool(prep_cfg.calculate_acceleration),
        min_clip_frames=int(prep_cfg.min_clip_frames)
    )

    cleaned_df, report = preprocessor.process(raw_df)

    # Save processed dataframe
    output_dir = prep_cfg.output_dir
    os.makedirs(output_dir, exist_ok=True)
    target_output = output_file or os.path.join(output_dir, "processed_tracking.csv")
    cleaned_df.to_csv(target_output, index=False)
    logger.info(f"Saved processed tracking data to: {target_output}")

    # Save reports
    reports_dir = config.evaluation.reports_dir
    save_preprocessing_report(report, output_dir=reports_dir)

    print("\n" + "=" * 80)
    print("PREPROCESSING PIPELINE COMPLETE")
    print("=" * 80)
    print(f"Processed output:  {target_output}")
    print(f"Total Matches:     {report['final_matches']}")
    print(f"Total Clips:       {report['final_clips']}")
    print(f"Total Records:     {report['final_valid_records']}")
    print(f"Report saved to:   {reports_dir}/preprocessing_report.txt")
    print("=" * 80 + "\n")
    return target_output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess football tracking data.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--input", type=str, default=None, help="Optional input CSV/JSON file path")
    parser.add_argument("--output", type=str, default=None, help="Optional output processed CSV path")
    args = parser.parse_args()

    run_preprocessing(config_path=args.config, input_file=args.input, output_file=args.output)
