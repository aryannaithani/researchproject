"""Logging utility for tracking pipeline execution."""
import logging
import sys
from pathlib import Path
from typing import Optional


def get_logger(name: str = "tactical_gnn", log_file: Optional[str] = None, level: int = logging.INFO) -> logging.Logger:
    """Creates or retrieves a standardized logger.

    Args:
        name: Name of the logger.
        log_file: Optional path to output log file.
        level: Logging verbosity level.

    Returns:
        logging.Logger configured instance.
    """
    logger = logging.getLogger(name)
    if logger.hasHandlers():
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
