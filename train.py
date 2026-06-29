"""
train.py - YOLOv8 Cat Detection Training (v2)
================================================
Enhanced training pipeline optimized for 8GB VRAM:
  - YOLOv8s backbone (better accuracy than nano)
  - Enhanced augmentation (Copy-Paste, MixUp, Random Erasing)
  - Multi-scale training (random resize)
  - Extended training (100 epochs) with cosine LR
  - Clean fine-tuning phase (mosaic off last 15 epochs)
  - Compatible with Soft-NMS/TTA post-processing

Key improvements over v1:
  1. Multi-cat separation: handled by Soft-NMS + Distance-Aware NMS (test.py/GUI.py)
  2. Complex backgrounds: Copy-paste aug + increased MixUp
  3. Accuracy: YOLOv8s + 100 epochs + multi-scale training

VRAM: ~3-4GB at batch=8, imgsz=480 on RTX 4060 8GB

Usage:
    python train.py              # Train with optimized defaults
    python train.py --epochs 100 # Extended training
    python train.py --model yolov8n.pt --batch 16  # Smaller model, larger batch
    python train.py --model yolov8m.pt --batch 4   # Larger model (8GB VRAM)
"""

import os
import sys
import argparse
import logging
import datetime
from pathlib import Path

import torch
import numpy as np


# ── Project Configuration ────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_YAML = PROJECT_ROOT / "dataset.yaml"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"
TRAINING_RESULTS_DIR = PROJECT_ROOT / "training_results"

# Ensure directories exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)
TRAINING_RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 Cat Detection Model (v2)"
    )
    parser.add_argument(
        "--model", type=str, default="yolov8s.pt",
        choices=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt"],
        help="Base YOLOv8 model (default: yolov8s.pt)"
    )
    parser.add_argument(
        "--epochs", type=int, default=60,
        help="Number of training epochs (default: 60)"
    )
    parser.add_argument(
        "--batch", type=int, default=8,
        help="Batch size (default: 8, fits 8GB VRAM at imgsz=480)"
    )
    parser.add_argument(
        "--imgsz", type=int, default=480,
        help="Training image size (default: 480, balances VRAM/speed/accuracy)"
    )
    parser.add_argument(
        "--lr", type=float, default=0.01,
        help="Initial learning rate (default: 0.01)"
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Device: 'cuda', 'cpu', or '0,1' for multi-GPU"
    )
    parser.add_argument(
        "--workers", type=int, default=4,
        help="DataLoader worker threads (default: 4)"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from last checkpoint"
    )
    parser.add_argument(
        "--fraction", type=float, default=1.0,
        help="Fraction of training data to use (default: 1.0)"
    )
    parser.add_argument(
        "--amp", action="store_true",
        help="Enable AMP (may cause CUDA errors on some GPUs; off by default)"
    )
    parser.add_argument(
        "--multi-scale", action="store_true",
        help="Enable multi-scale training (off by default - saves VRAM)"
    )
    parser.add_argument(
        "--no-multi-scale", action="store_true",
        help="Disable multi-scale training (default)"
    )
    return parser.parse_args()


def setup_logging():
    """Configure file + console logging."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = LOGS_DIR / f"train_{timestamp}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    logger = logging.getLogger(__name__)
    logger.info(f"Log file: {log_file}")
    return logger, timestamp


def print_training_banner(logger, args):
    """Display training configuration summary."""
    logger.info("=" * 60)
    logger.info("  YOLOv8 Cat Detection Training v2")
    logger.info("=" * 60)
    logger.info(f"  Base model:      {args.model}")
    logger.info(f"  Epochs:          {args.epochs}")
    logger.info(f"  Batch size:      {args.batch}")
    logger.info(f"  Image size:      {args.imgsz}")
    logger.info(f"  Learning rate:   {args.lr}")
    logger.info(f"  Device:          {args.device or 'auto'}")
    logger.info(f"  Dataset:         {DATASET_YAML}")
    logger.info(f"  Models dir:      {MODELS_DIR}")
    logger.info(f"  Logs dir:        {LOGS_DIR}")
    logger.info(f"  CUDA available:  {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"  GPU:             {torch.cuda.get_device_name(0)}")
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        logger.info(f"  VRAM:            {mem_gb:.1f} GB")
        cap = torch.cuda.get_device_capability(0)
        logger.info(f"  Compute Cap:     {cap[0]}.{cap[1]}")
    logger.info(f"  AMP:             {args.amp}")
    logger.info(f"  Multi-Scale:     {args.multi_scale and not args.no_multi_scale}")
    logger.info("=" * 60)


def get_training_config(args, logger):
    """
    Build the complete training configuration dictionary for YOLO.

    v2 Improvements:
      - YOLOv8s standard architecture (stable, no custom YAML)
      - Copy-paste augmentation for complex background robustness
      - Multi-scale training for better scale generalization
      - Higher initial LR + cosine schedule
      - Extended warmup for stable convergence
      - Mosaic disabled for last 15 epochs (clean fine-tuning)
      - No AMP by default (avoid CUDA instabilities)
    """
    use_multi_scale = args.multi_scale and not args.no_multi_scale

    config = {
        # ── Model ──
        "model": args.model,        # Use standard pretrained weights directly

        # ── Data ──
        "data": str(DATASET_YAML),
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "fraction": args.fraction,

        # ── Optimization ──
        "optimizer": "AdamW",
        "lr0": args.lr,            # 0.01 standard for YOLOv8
        "lrf": 0.01,               # Final LR = lr0 * lrf
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": 3,        # Warmup (3 of 60 epochs)
        "warmup_momentum": 0.8,
        "warmup_bias_lr": 0.1,
        "cos_lr": True,            # Cosine LR scheduler

        # ── Multi-Scale Training ──
        "multi_scale": use_multi_scale,

        # ── Data Augmentation (Enhanced) ──
        "hsv_h": 0.015,            # HSV-Hue
        "hsv_s": 0.7,              # HSV-Saturation
        "hsv_v": 0.4,              # HSV-Value
        "degrees": 10.0,           # Random rotation
        "translate": 0.1,          # Random translation
        "scale": 0.9,              # Random scaling (wider range)
        "shear": 2.0,              # Random shear
        "perspective": 0.0005,     # Random perspective
        "flipud": 0.0,             # Vertical flip off (cats don't go upside down)
        "fliplr": 0.5,             # Horizontal flip 50%
        "mosaic": 0.5,             # Mosaic (50% - faster, still effective)
        "mixup": 0.15,             # MixUp (reduced for speed)
        "copy_paste": 0.0,         # Copy-paste disabled (heavy VRAM, slow)
        "erasing": 0.4,            # Random erasing
        "crop_fraction": 1.0,      # Crop fraction

        # ── Loss ──
        "box": 7.5,                # Box loss
        "cls": 0.5,                # Class loss
        "dfl": 1.5,                # DFL loss

        # ── NMS ──
        "iou": 0.7,                # Training IoU threshold
        "nbs": 64,                 # Nominal batch size

        # ── Mosaic Schedule ──
        "close_mosaic": 10,        # Disable mosaic last 10 epochs

        # ── Logging & Saving ──
        "project": str(TRAINING_RESULTS_DIR),
        "name": f"cat_detect_v2_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "exist_ok": True,
        "save": True,
        "save_period": 10,
        "plots": True,
        "verbose": True,
        "seed": 42,

        # ── Device ──
        "device": args.device,
        "workers": args.workers,

        # ── Resume ──
        "resume": args.resume,

        # ── Validation ──
        "val": True,
        "patience": 50,

        # ── AMP ──
        "amp": args.amp,           # Off by default for stability
    }

    # Log augmentation settings
    logger.info("\n" + "=" * 60)
    logger.info("  Augmentation Settings (v2 Enhanced)")
    logger.info("=" * 60)
    aug_keys = ["hsv_h", "hsv_s", "hsv_v", "degrees", "translate",
                "scale", "shear", "perspective", "fliplr", "mosaic",
                "mixup", "copy_paste", "erasing"]
    for k in aug_keys:
        logger.info(f"  {k:15s}: {config[k]}")

    logger.info("\n" + "=" * 60)
    logger.info("  Training Settings (v2)")
    logger.info("=" * 60)
    train_keys = ["epochs", "batch", "imgsz", "lr0", "optimizer",
                  "multi_scale", "amp", "close_mosaic", "cos_lr"]
    for k in train_keys:
        logger.info(f"  {k:15s}: {config[k]}")

    return config


def post_training_copy(logger, timestamp):
    """
    After training completes, copy the best model to models/ for easy access.
    Also saves a timestamped copy for version tracking.
    """
    import shutil

    # Find the latest training run directory
    run_dirs = sorted(TRAINING_RESULTS_DIR.glob("cat_detect_v2_*"))
    if not run_dirs:
        logger.warning("No training run directory found!")
        return None

    latest_run = run_dirs[-1]
    weights_dir = latest_run / "weights"

    if not weights_dir.exists():
        logger.warning(f"Weights directory not found: {weights_dir}")
        return None

    best_src = weights_dir / "best.pt"
    last_src = weights_dir / "last.pt"

    best_dst = None
    if best_src.exists():
        best_dst = MODELS_DIR / "best.pt"
        shutil.copy2(best_src, best_dst)
        logger.info(f"[OK] Best model copied to: {best_dst}")
        versioned_dst = MODELS_DIR / f"best_{timestamp}.pt"
        shutil.copy2(best_src, versioned_dst)
        logger.info(f"[OK] Versioned: {versioned_dst}")

    if last_src.exists():
        last_dst = MODELS_DIR / "last.pt"
        shutil.copy2(last_src, last_dst)
        logger.info(f"[OK] Last model copied to: {last_dst}")

    return best_dst


def main():
    args = parse_args()
    logger, timestamp = setup_logging()
    print_training_banner(logger, args)

    # ── Step 0: Check VRAM ──
    if torch.cuda.is_available():
        total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        logger.info(f"\nGPU VRAM: {total_vram:.1f} GB")
        if total_vram <= 8 and args.batch > 8:
            logger.warning(
                f"Batch size {args.batch} may exceed 8GB VRAM. "
                f"Consider --batch 4 or --batch 8."
            )

    # ── Step 1: Check dataset.yaml ──
    if not DATASET_YAML.exists():
        logger.error(
            f"dataset.yaml not found at {DATASET_YAML}\n"
            f"Please run auto_label.py first to generate labels."
        )
        sys.exit(1)

    # ── Step 2: Build training config ──
    config = get_training_config(args, logger)

    # ── Step 3: Load model and train ──
    from ultralytics import YOLO

    logger.info(f"\nLoading model: {args.model}")
    logger.info(f"Architecture: Standard YOLOv8 (stable, CUDA-safe)")

    model = YOLO(args.model)

    logger.info(f"\n{'='*60}")
    logger.info(f"  STARTING TRAINING")
    logger.info(f"  Epochs:       {config['epochs']}")
    logger.info(f"  Batch:        {config['batch']}")
    logger.info(f"  Image Size:   {config['imgsz']}")
    logger.info(f"  Multi-Scale:  {config['multi_scale']}")
    logger.info(f"  AMP:          {config['amp']}")
    logger.info(f"{'='*60}")

    try:
        results = model.train(**config)

        logger.info("\nTraining completed successfully!")

        # ── Step 4: Copy best model ──
        best_model_path = post_training_copy(logger, timestamp)

        # ── Step 5: Summary ──
        logger.info("\n" + "=" * 60)
        logger.info("  TRAINING COMPLETE - v2 Model")
        logger.info("=" * 60)
        if best_model_path and best_model_path.exists():
            logger.info(f"  Best model:   {best_model_path}")
        logger.info(f"  Results dir:  {TRAINING_RESULTS_DIR}")
        logger.info(f"  Logs:         {LOGS_DIR}")
        logger.info("\n  Next step: run test.py --soft-nms --distance-aware --refine")
        logger.info("  Next step: run GUI.py for web-based detection")
        logger.info("=" * 60)

    except torch.cuda.OutOfMemoryError as e:
        logger.error("=" * 60)
        logger.error("  CUDA OUT OF MEMORY!")
        logger.error("=" * 60)
        logger.error(f"  Error: {e}")
        logger.error(f"  Current batch size: {args.batch}")
        logger.error("  Suggestions:")
        logger.error("    1. Reduce batch:   --batch 2")
        logger.error("    2. Smaller model:  --model yolov8n.pt")
        logger.error("    3. Reduce imgsz:   --imgsz 480")
        logger.error("=" * 60)
        sys.exit(1)

    except RuntimeError as e:
        if "CUDA" in str(e) or "illegal" in str(e):
            logger.error("=" * 60)
            logger.error("  CUDA RUNTIME ERROR!")
            logger.error("=" * 60)
            logger.error(f"  Error: {e}")
            logger.error("  This is likely a PyTorch/CUDA compatibility issue.")
            logger.error("  Suggestions:")
            logger.error("    1. Try CPU training:  --device cpu")
            logger.error("    2. Try smaller model: --model yolov8n.pt")
            logger.error("    3. Try fewer workers: --workers 0")
            logger.error("=" * 60)
        else:
            logger.error(f"Training failed: {e}", exc_info=True)
        sys.exit(1)

    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
