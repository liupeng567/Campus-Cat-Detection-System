"""
config.py - Application Configuration
======================================
Centralizes all path and model configuration for the web app.
Eliminates scattered PROJECT_ROOT constants across modules.
"""

import os
from pathlib import Path


class Config:
    """
    Configuration for the Cat Detection Web Application.

    All paths are resolved relative to the project root (parent of web/).
    """

    # Project root: web/ is a subpackage, so parent of web/ is project root
    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    # Model paths
    MODELS_DIR = PROJECT_ROOT / "models"
    DEFAULT_MODEL = MODELS_DIR / "best.pt"

    # Data paths
    TEST_DATASET_DIR = PROJECT_ROOT / "test_dataset"
    IMAGE_DIR = PROJECT_ROOT / "Image"
    DATASET_YAML = PROJECT_ROOT / "dataset.yaml"

    # Output paths
    TRAINING_RESULTS_DIR = PROJECT_ROOT / "training_results"
    LOGS_DIR = PROJECT_ROOT / "logs"

    # Server defaults
    DEFAULT_HOST = "0.0.0.0"
    DEFAULT_PORT = 5000

    # Detection defaults
    DEFAULT_CONF = 0.25
    DEFAULT_IOU = 0.45

    # Multi-color palette for detection boxes (BGR order for OpenCV)
    COLORS = [
        (0, 255, 0),      # Green
        (255, 0, 0),      # Blue
        (0, 0, 255),      # Red
        (255, 255, 0),    # Cyan
        (255, 0, 255),    # Magenta
        (0, 255, 255),    # Yellow
        (128, 0, 255),    # Orange
        (255, 128, 0),    # Sky Blue
        (128, 255, 0),    # Lime
        (0, 128, 255),    # Orange-Red
        (255, 128, 128),  # Pink
        (128, 255, 128),  # Mint
        (128, 128, 255),  # Salmon
        (255, 255, 128),  # Light Yellow
        (128, 255, 255),  # Light Cyan
        (255, 128, 255),  # Light Magenta
    ]

    @classmethod
    def ensure_dirs(cls):
        """Create output directories if they don't exist."""
        cls.IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        cls.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        cls.LOGS_DIR.mkdir(parents=True, exist_ok=True)
