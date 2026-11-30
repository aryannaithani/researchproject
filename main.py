"""End-to-End Master Pipeline Driver for Football Dynamic Graph Analysis.

Executes all experimental pipeline stages sequentially or individually:
1. Real Tracking Data Acquisition (download from Metrica Sports open repository)
2. Preprocessing & Kinematics Calculation
3. Dynamic Graph Snapshot Construction
4. Self-Supervised ST-GNN Contrastive Representation Training
5. Unsupervised Tactical Clustering (K-Means / DBSCAN)
6. Quantitative Evaluation & Tactical Explainability
"""
import sys
import argparse
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.utils.config import load_config
from src.utils.logger import get_logger
from scripts.inspect_dataset import inspect_dataset
from scripts.download_real_data import download_and_prepare_real_dataset
from scripts.preprocess import run_preprocessing
from scripts.build_graphs import run_graph_construction
from scripts.train import run_training
from scripts.cluster import run_clustering
from scripts.evaluate import run_evaluation

logger = get_logger("main_pipeline")


def main():
    parser = argparse.ArgumentParser(
        description="Automated Football Tactical Analysis Using Dynamic Graph Neural Networks"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML configuration file (default: configs/config.yaml)"
    )
    parser.add_argument(
        "--step",
        type=str,
        default="all",
        choices=["all", "inspect", "download", "preprocess", "build_graphs", "train", "cluster", "evaluate"],
        help="Pipeline stage to execute (default: all)"
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default=None,
        help="Optional override path to tracking dataset file (CSV/JSON)"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    print("\n" + "=" * 80)
    print("AUTOMATED FOOTBALL TACTICAL ANALYSIS: DYNAMIC GRAPH PIPELINE")
    print("=" * 80)
    print(f"Configuration File: {args.config}")
    print(f"Selected Step:      {args.step.upper()}")
    print("=" * 80 + "\n")

    if args.step in ["inspect"]:
        target_file = args.input_file or cfg.dataset.file_path
        inspect_dataset(target_file, config_path=args.config)
        return

    if args.step in ["download"]:
        logger.info(">>> DOWNLOADING REAL FOOTBALL TRACKING DATA")
        download_and_prepare_real_dataset(output_path=cfg.dataset.file_path)
        return

    if args.step in ["all", "preprocess"]:
        logger.info(">>> STEP 1: DATA PREPROCESSING & KINEMATICS EXTRACTION")
        run_preprocessing(config_path=args.config, input_file=args.input_file)

    if args.step in ["all", "build_graphs"]:
        logger.info(">>> STEP 2: DYNAMIC GRAPH SNAPSHOT CONVERSION")
        run_graph_construction(config_path=args.config)

    if args.step in ["all", "train"]:
        logger.info(">>> STEP 3: SELF-SUPERVISED ST-GNN CONTRASTIVE TRAINING")
        run_training(config_path=args.config)

    if args.step in ["all", "cluster"]:
        logger.info(">>> STEP 4: EMBEDDING EXTRACTION & TACTICAL CLUSTERING")
        run_clustering(config_path=args.config)

    if args.step in ["all", "evaluate"]:
        logger.info(">>> STEP 5: EVALUATION, EXPLAINABILITY & VISUALISATION")
        run_evaluation(config_path=args.config)

    print("\n" + "=" * 80)
    print("ALL REQUESTED PIPELINE STAGES COMPLETED SUCCESSFULLY!")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
