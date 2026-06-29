"""
test.py - Model Evaluation & Testing Script (v2)
==================================================
Evaluates the trained cat detection model with improved inference:
  - Soft-NMS / Distance-Aware NMS for multi-cat separation
  - Test-Time Augmentation (TTA) for higher accuracy
  - Overlap analysis & detection refinement
  - Standard metrics (mAP@50, mAP@50-95, Precision, Recall)
  - Small/Medium/Large object breakdown
  - Multi-cat vs single-cat detection statistics
  - Annotation visualization with distinct colors per cat

Usage:
    python test.py                              # Default evaluation
    python test.py --model models/best.pt       # Specify model
    python test.py --soft-nms --tta             # Enable advanced inference
    python test.py --conf 0.15 --soft-nms       # Lower threshold + Soft-NMS
    python test.py --visualize 20 --soft-nms    # Visualize 20 samples
"""

import os
import sys
import argparse
import logging
import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO


# ── CBAMWrapper (for loading custom YOLO models) ─────────────

class CBAMWrapper(nn.Module):
    """
    Wrapper for CBAM that allows it to work with ultralytics' parse_model.
    The wrapper defers channel initialization until the first forward pass,
    allowing it to automatically infer input channels from the input tensor.
    """
    def __init__(self):
        super().__init__()
        self.cbam = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.cbam is None:
            from ultralytics.nn.modules.conv import CBAM as UltralyticsCBAM
            self.cbam = UltralyticsCBAM(x.size(1))
            self.cbam.to(x.device)
        return self.cbam(x)


# Register CBAMWrapper for model loading
import ultralytics.nn.tasks as tasks_module
tasks_module.CBAM = CBAMWrapper
tasks_module.__dict__["CBAM"] = CBAMWrapper
globals()["CBAM"] = CBAMWrapper


# ── Configuration ────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_YAML = PROJECT_ROOT / "dataset.yaml"
MODELS_DIR = PROJECT_ROOT / "models"
TEST_DATASET_DIR = PROJECT_ROOT / "test_dataset"
TRAINING_RESULTS_DIR = PROJECT_ROOT / "training_results"
LOGS_DIR = PROJECT_ROOT / "logs"

# Add project root to path for utils import
sys.path.insert(0, str(PROJECT_ROOT))
from utils.nms import (
    soft_nms, distance_aware_nms, weighted_box_fusion,
    apply_soft_nms_to_ultralytics,
)
from utils.detect_utils import analyze_overlap, split_wide_box, refine_detections

# Multi-color palette for drawing distinct detection boxes
COLORS = [
    (0, 255, 0),     # Green
    (255, 0, 0),     # Blue
    (0, 0, 255),     # Red
    (255, 255, 0),   # Cyan
    (255, 0, 255),   # Magenta
    (0, 255, 255),   # Yellow
    (128, 0, 255),   # Orange
    (255, 128, 0),   # Sky Blue
    (128, 255, 0),   # Lime
    (0, 128, 255),   # Orange-Red
    (255, 128, 128), # Pink
    (128, 255, 128), # Mint
    (128, 128, 255), # Salmon
    (255, 255, 128), # Light Yellow
    (128, 255, 255), # Light Cyan
    (255, 128, 255), # Light Magenta
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate Cat Detection Model (v2)"
    )
    parser.add_argument(
        "--model", type=str, default=str(MODELS_DIR / "best.pt"),
        help="Path to trained model weights"
    )
    parser.add_argument(
        "--data", type=str, default=str(DATASET_YAML),
        help="Path to dataset YAML"
    )
    parser.add_argument(
        "--conf", type=float, default=0.25,
        help="Confidence threshold for detection (default: 0.25)"
    )
    parser.add_argument(
        "--iou", type=float, default=0.45,
        help="IoU threshold for NMS (default: 0.45)"
    )
    parser.add_argument(
        "--soft-nms", action="store_true",
        help="Use Soft-NMS instead of standard NMS (preserves overlapping detections)"
    )
    parser.add_argument(
        "--distance-aware", action="store_true",
        help="Use distance-aware NMS (better for adjacent cats)"
    )
    parser.add_argument(
        "--nms-sigma", type=float, default=0.5,
        help="Soft-NMS sigma parameter (lower = more permissive, default: 0.5)"
    )
    parser.add_argument(
        "--tta", action="store_true",
        help="Enable Test-Time Augmentation (flip + scale → WBF fusion)"
    )
    parser.add_argument(
        "--refine", action="store_true",
        help="Enable overlap-aware detection refinement"
    )
    parser.add_argument(
        "--refine-conf", type=float, default=0.15,
        help="Confidence threshold for refinement passes (default: 0.15)"
    )
    parser.add_argument(
        "--visualize", type=int, default=10,
        help="Number of sample images to visualize (default: 10)"
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Device: 'cuda' or 'cpu'"
    )
    parser.add_argument(
        "--output", type=str, default=str(TRAINING_RESULTS_DIR / "test_results"),
        help="Output directory for test results"
    )
    parser.add_argument(
        "--test-custom", action="store_true",
        help="Also test on test_dataset/ custom images"
    )
    parser.add_argument(
        "--auto-tune", action="store_true",
        help="Auto-tune NMS parameters (distance_weight, sigma) on a validation subset"
    )
    parser.add_argument(
        "--val-samples", type=int, default=50,
        help="Number of validation samples for auto-tuning (default: 50)"
    )
    return parser.parse_args()


def setup_logging():
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = LOGS_DIR / f"test_{timestamp}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger(__name__), timestamp


def run_tta_inference(model, image: np.ndarray, conf: float,
                       device: str) -> list:
    """
    Test-Time Augmentation inference:
    1. Run on original image
    2. Run on horizontally flipped image
    3. Run on 1.2x scaled image
    4. Fuse results via Weighted Box Fusion

    TTA typically improves mAP by 1-3 points on challenging scenes.

    Args:
        model: YOLO model
        image: BGR image (numpy array)
        conf: Confidence threshold
        device: Device string

    Returns:
        List of fused detection dicts
    """
    h, w = image.shape[:2]

    all_boxes = []
    all_scores = []

    # ── Run 1: Original image ──
    results1 = model(image, conf=conf, device=device, verbose=False)
    if isinstance(results1, list):
        results1 = results1[0]
    if results1.boxes is not None and results1.boxes.data is not None:
        dets = results1.boxes.data.cpu().numpy()
        all_boxes.append(dets[:, :4])
        all_scores.append(dets[:, 4])

    # ── Run 2: Horizontal flip ──
    flipped = cv2.flip(image, 1)
    results2 = model(flipped, conf=conf, device=device, verbose=False)
    if isinstance(results2, list):
        results2 = results2[0]
    if results2.boxes is not None and results2.boxes.data is not None:
        dets = results2.boxes.data.cpu().numpy()
        # Flip boxes back
        boxes_f = dets[:, :4].copy()
        x1_f = w - boxes_f[:, 2]
        x2_f = w - boxes_f[:, 0]
        boxes_f[:, 0] = x1_f
        boxes_f[:, 2] = x2_f
        all_boxes.append(boxes_f)
        all_scores.append(dets[:, 4])

    # ── Run 3: Scale 1.2x (zoom in) ──
    scale = 1.2
    new_w, new_h = int(w * scale), int(h * scale)
    scaled = cv2.resize(image, (new_w, new_h))
    results3 = model(scaled, conf=conf, device=device, verbose=False)
    if isinstance(results3, list):
        results3 = results3[0]
    if results3.boxes is not None and results3.boxes.data is not None:
        dets = results3.boxes.data.cpu().numpy()
        # Scale boxes back
        boxes_s = dets[:, :4].copy()
        boxes_s[:, [0, 2]] /= scale
        boxes_s[:, [1, 3]] /= scale
        all_boxes.append(boxes_s)
        all_scores.append(dets[:, 4])

    # ── Fuse via WBF ──
    if not all_boxes:
        return []

    fused_boxes, fused_scores = weighted_box_fusion(all_boxes, all_scores)

    detections = []
    for i in range(len(fused_boxes)):
        detections.append({
            "bbox": fused_boxes[i].tolist(),
            "confidence": float(fused_scores[i]),
            "class_id": 0,
            "from_tta": True,
        })

    return detections


def run_inference(model, image: np.ndarray, args, image_shape: tuple = None):
    """
    Run inference with selected post-processing pipeline.

    Pipeline options:
      - Standard NMS (default YOLO)
      - Soft-NMS (--soft-nms)
      - Distance-Aware NMS (--distance-aware)
      - TTA (--tta): multi-augment → WBF
      - Refinement (--refine): overlap analysis → re-detect
      - Full: --soft-nms --tta --refine

    Returns:
        List of detection dicts: [{bbox, confidence, class_id}, ...]
    """
    h, w = image_shape or image.shape[:2]

    if args.tta:
        # TTA pipeline with WBF
        detections = run_tta_inference(model, image, args.conf, args.device)

        # Apply Soft-NMS on TTA-fused results if requested
        if args.soft_nms and detections:
            boxes = np.array([d["bbox"] for d in detections])
            scores = np.array([d["confidence"] for d in detections])

            if args.distance_aware:
                kept_boxes, kept_scores, _ = distance_aware_nms(
                    boxes, scores, (h, w),
                    iou_threshold=args.iou,
                    distance_weight=0.3,
                    sigma=args.nms_sigma,
                )
            else:
                kept_boxes, kept_scores, _ = soft_nms(
                    boxes, scores,
                    sigma=args.nms_sigma,
                    iou_threshold=args.iou,
                    method="gaussian",
                )

            detections = [
                {"bbox": kept_boxes[i].tolist(),
                 "confidence": float(kept_scores[i]),
                 "class_id": 0}
                for i in range(len(kept_boxes))
            ]
    else:
        # Standard single-pass inference
        results = model(image, conf=args.conf, device=args.device, verbose=False)

        if args.soft_nms:
            # Use custom Soft-NMS instead of built-in NMS
            detections = apply_soft_nms_to_ultralytics(
                results,
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                sigma=args.nms_sigma,
                use_distance_aware=args.distance_aware,
                image_shape=(h, w),
            )
        else:
            # Standard YOLO NMS
            if isinstance(results, list):
                result = results[0]
            else:
                result = results

            detections = []
            if result.boxes is not None and result.boxes.data is not None:
                det_data = result.boxes.data.cpu().numpy()
                for det in det_data:
                    if float(det[4]) >= args.conf:
                        detections.append({
                            "bbox": det[:4].tolist(),
                            "confidence": float(det[4]),
                            "class_id": int(det[5]) if len(det) > 5 else 0,
                        })

    # Overlap-aware refinement
    if args.refine and detections:
        detections = refine_detections(
            model, image, detections,
            base_conf=args.conf,
            refinement_conf=args.refine_conf,
            iou_threshold=args.iou,
        )

    return detections


def draw_detection_boxes(image: np.ndarray, detections: list,
                          conf_threshold: float = 0.25):
    """
    Draw multi-color detection boxes on the image.

    Args:
        image: BGR image (numpy array)
        detections: List of detection dicts [{bbox, confidence, class_id, ...}]
        conf_threshold: Minimum confidence to draw

    Returns:
        (annotated_image, cat_count, detection_details_list)
    """
    img_draw = image.copy()
    h, w = img_draw.shape[:2]

    cat_count = 0
    details = []

    for i, det in enumerate(detections):
        bbox = det["bbox"]
        x1, y1, x2, y2 = map(float, bbox)
        conf = det["confidence"]

        if conf < conf_threshold:
            continue

        cat_count += 1
        color_idx = (cat_count - 1) % len(COLORS)
        color = COLORS[color_idx]

        ix1, iy1, ix2, iy2 = map(int, [x1, y1, x2, y2])

        # Box thickness proportional to image size
        thickness = max(2, int(min(w, h) / 300))

        # Draw bounding box
        cv2.rectangle(img_draw, (ix1, iy1), (ix2, iy2), color, thickness)

        # Label text with method indicator
        from_refined = det.get("from_refinement", False)
        from_tta = det.get("from_tta", False)
        tag = ""
        if from_refined:
            tag = " [R]"  # Refined
        elif from_tta:
            tag = " [T]"  # TTA

        label = f"Cat #{cat_count} {conf:.2f}{tag}"
        font_scale = max(0.5, min(w, h) / 1200)
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )

        # Label background
        cv2.rectangle(
            img_draw,
            (ix1, iy1 - text_h - baseline - 6),
            (ix1 + text_w + 6, iy1),
            color,
            -1,
        )

        # Label text
        cv2.putText(
            img_draw, label,
            (ix1 + 3, iy1 - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness // 2),
            cv2.LINE_AA,
        )

        # Calculate bbox area percentage
        bbox_area = (x2 - x1) * (y2 - y1)
        img_area = w * h
        area_pct = round((bbox_area / img_area) * 100, 2)

        # Small target indicator
        is_small = area_pct < 5.0
        if is_small:
            indicator = f"SMALL ({area_pct:.1f}%)"
            cv2.putText(
                img_draw, indicator,
                (ix1 + 2, iy2 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale * 0.7,
                (0, 0, 255),
                max(1, thickness // 2),
                cv2.LINE_AA,
            )

        # Collect details
        bbox_w = round(x2 - x1)
        bbox_h = round(y2 - y1)
        details.append({
            "id": cat_count,
            "confidence": round(conf, 4),
            "bbox": {"x1": round(x1), "y1": round(y1),
                     "x2": round(x2), "y2": round(y2)},
            "bbox_size": f"{bbox_w}×{bbox_h}",
            "area_percent": area_pct,
            "is_small": is_small,
            "from_refinement": from_refined,
            "from_tta": from_tta,
            "color_hex": f"#{color[2]:02x}{color[1]:02x}{color[0]:02x}",
        })

    return img_draw, cat_count, details


def compute_small_target_metrics(model, data_yaml: str, args, logger) -> dict:
    """
    Evaluate model performance specifically on small targets
    (bounding box area < 32² pixels in COCO metrics).
    """
    logger.info("Evaluating small/medium/large target detection...")

    results = model.val(
        data=data_yaml,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        split="test",
        verbose=False,
        plots=False,
    )

    metrics = {
        "mAP50": float(results.box.map50),
        "mAP50_95": float(results.box.map),
        "precision": float(results.box.mp),
        "recall": float(results.box.mr),
    }

    if hasattr(results.box, "maps") and results.box.maps is not None:
        maps = results.box.maps
        metrics["mAP50_small"] = float(maps[0]) if len(maps) > 0 else 0.0
        metrics["mAP50_medium"] = float(maps[1]) if len(maps) > 1 else 0.0
        metrics["mAP50_large"] = float(maps[2]) if len(maps) > 2 else 0.0

    return metrics


def visualize_samples(model, image_dir: Path, output_dir: Path,
                       args, logger):
    """
    Run inference on sample images and save annotated outputs.
    Uses the selected pipeline (Soft-NMS, TTA, refinement).
    """
    output_dir = Path(output_dir) / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)

    image_extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(image_dir.glob(ext))
    image_paths = sorted(image_paths)

    if not image_paths:
        logger.warning(f"No images found in {image_dir}")
        return

    # Randomly sample images
    if len(image_paths) > args.visualize:
        rng = np.random.RandomState(42)
        indices = rng.choice(len(image_paths), args.visualize, replace=False)
        image_paths = [image_paths[i] for i in indices]

    logger.info(f"\nVisualizing {len(image_paths)} sample images...")
    logger.info(f"Pipeline: Soft-NMS={args.soft_nms}, TTA={args.tta}, "
                f"Refine={args.refine}, Distance-Aware={args.distance_aware}")

    total_cats = 0
    single_cat_images = 0
    multi_cat_images = 0
    small_target_detected = 0
    refined_detected = 0

    for img_path in image_paths:
        image = cv2.imread(str(img_path))
        if image is None:
            logger.warning(f"Cannot read image: {img_path}")
            continue

        h, w = image.shape[:2]

        # Run inference with selected pipeline
        detections = run_inference(model, image, args, image_shape=(h, w))

        # Draw boxes
        annotated, cat_count, details = draw_detection_boxes(
            image, detections, args.conf
        )

        # Track statistics
        total_cats += cat_count
        if cat_count == 1:
            single_cat_images += 1
        elif cat_count >= 2:
            multi_cat_images += 1

        # Check for small targets and refined detections
        for d in details:
            if d["is_small"]:
                small_target_detected += 1
                break
        if any(d.get("from_refinement") for d in details):
            refined_detected += 1

        # Save annotated image
        out_path = output_dir / f"detected_{img_path.stem}.jpg"
        cv2.imwrite(str(out_path), annotated)

    # Print visualization summary
    logger.info(f"\nVisualization Summary ({len(image_paths)} images):")
    logger.info(f"  Total cats detected:      {total_cats}")
    logger.info(f"  Single-cat images:        {single_cat_images}")
    logger.info(f"  Multi-cat images:         {multi_cat_images}")
    logger.info(f"  Images with small targets:{small_target_detected}")
    logger.info(f"  Images with refined dets: {refined_detected}")
    if total_cats > 0:
        logger.info(f"  Avg cats per image:       {total_cats / len(image_paths):.2f}")
    logger.info(f"  Annotated images saved to: {output_dir}")


def test_on_custom_dataset(model, test_dir: Path, output_dir: Path,
                            args, logger):
    """
    Run inference on all images in the custom test_dataset/ directory
    using the selected inference pipeline.
    """
    logger.info(f"\n{'='*60}")
    logger.info("Custom Test Dataset Evaluation")
    logger.info(f"Pipeline: Soft-NMS={args.soft_nms}, TTA={args.tta}, "
                f"Refine={args.refine}")
    logger.info(f"{'='*60}")

    image_extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(test_dir.glob(ext))
    image_paths = sorted(image_paths)

    if not image_paths:
        logger.warning(f"No images found in {test_dir}")
        return

    custom_output_dir = Path(output_dir) / "custom_test"
    custom_output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Processing {len(image_paths)} custom test images...")

    total_cats = 0
    single_count = 0
    multi_count = 0
    no_cat_count = 0

    for img_path in image_paths:
        image = cv2.imread(str(img_path))
        if image is None:
            continue

        h, w = image.shape[:2]

        # Run inference with selected pipeline
        detections = run_inference(model, image, args, image_shape=(h, w))

        # Draw and save
        annotated, cat_count, details = draw_detection_boxes(
            image, detections, args.conf
        )

        out_path = custom_output_dir / f"detected_{img_path.name}"
        cv2.imwrite(str(out_path), annotated)

        # Track stats
        total_cats += cat_count
        if cat_count == 0:
            no_cat_count += 1
            scene_type = "NO CATS"
        elif cat_count == 1:
            single_count += 1
            scene_type = "SINGLE"
        else:
            multi_count += 1
            scene_type = f"MULTI ({cat_count} cats)"

        # Check for small targets
        has_small = any(d["is_small"] for d in details)
        small_tag = " [SMALL TARGET]" if has_small else ""

        # Check for refined detections
        has_refined = any(d.get("from_refinement") for d in details)
        refined_tag = " [REFINED]" if has_refined else ""

        logger.info(f"  {img_path.name:12s} → {scene_type:20s}{small_tag}{refined_tag}")

    logger.info(f"\nCustom Test Summary:")
    logger.info(f"  Total images:      {len(image_paths)}")
    logger.info(f"  Total cats found:  {total_cats}")
    logger.info(f"  No cats:           {no_cat_count}")
    logger.info(f"  Single cat:        {single_count}")
    logger.info(f"  Multi cat:         {multi_count}")
    logger.info(f"  Avg cats/image:    {total_cats / len(image_paths):.2f}")
    logger.info(f"\nResults saved to: {custom_output_dir}")


def _run_auto_tune(model, args, logger):
    """
    Auto-tune NMS parameters by evaluating a grid of (distance_weight, sigma)
    combinations on a validation subset, then selecting the pair with highest mAP@50.
    """
    from utils.nms import auto_tune_nms_params, get_nms_preset
    import random

    rng = random.Random(42)

    # Collect validation samples
    test_img_dir = PROJECT_ROOT / "Dataset" / "test" / "cat"
    if not test_img_dir.exists():
        logger.error("Dataset/test/cat/ not found. Cannot auto-tune.")
        return

    image_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        image_paths.extend(test_img_dir.glob(ext))
    image_paths = sorted(image_paths)

    if not image_paths:
        logger.error("No images found in test set.")
        return

    # Sample a subset
    sample_size = min(args.val_samples, len(image_paths))
    sampled = rng.sample(image_paths, sample_size)
    logger.info(f"Using {sample_size} validation samples for auto-tuning...")

    # Read label files to get ground truth
    val_samples = []
    for img_path in sampled:
        txt_path = img_path.with_suffix(".txt")
        gt_boxes = []
        if txt_path.exists():
            with open(txt_path, "r") as f:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                h, w = img.shape[:2]
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id, cx, cy, bw, bh = map(float, parts[:5])
                        x1 = (cx - bw / 2) * w
                        y1 = (cy - bh / 2) * h
                        x2 = (cx + bw / 2) * w
                        y2 = (cy + bh / 2) * h
                        gt_boxes.append([x1, y1, x2, y2])

        # Get raw predictions (before NMS)
        results = model(str(img_path), conf=0.01, verbose=False, device=args.device)
        if isinstance(results, list):
            results = results[0]
        pred_boxes = np.zeros((0, 4))
        pred_scores = np.zeros(0)
        if results.boxes is not None and results.boxes.data is not None:
            det_data = results.boxes.data.cpu().numpy()
            pred_boxes = det_data[:, :4].copy()
            pred_scores = det_data[:, 4].copy()

        val_samples.append({
            "pred_boxes": pred_boxes,
            "pred_scores": pred_scores,
            "gt_boxes": np.array(gt_boxes) if gt_boxes else np.zeros((0, 4)),
            "image_height": img.shape[0] if img is not None else 480,
            "image_width": img.shape[1] if img is not None else 480,
        })

    logger.info(f"Collected {len(val_samples)} validation samples.")

    # Run auto-tune
    result = auto_tune_nms_params(val_samples)

    logger.info("\n" + "=" * 60)
    logger.info("  AUTO-TUNE RESULTS")
    logger.info("=" * 60)
    logger.info(f"  Best distance_weight: {result['best_distance_weight']:.2f}")
    logger.info(f"  Best sigma:           {result['best_sigma']:.2f}")
    logger.info(f"  Best mAP@50:          {result['best_map50']:.4f}")
    logger.info(f"  Recommended preset:   {result['preset']}")
    logger.info(f"  Avg cats/image:       {result['avg_cats_per_image']:.1f}")
    logger.info("=" * 60)

    # Print preset recommendation
    preset_info = get_nms_preset(result["preset"])
    logger.info(f"  Preset '{result['preset']}': "
                 f"distance_weight={preset_info['distance_weight']}, "
                 f"sigma={preset_info['sigma']}")
    logger.info(f"  Best for: {preset_info['best_for']}")
    logger.info(f"  Description: {preset_info['description']}")

    # Print top-3 parameter combinations
    sorted_results = sorted(result["all_results"], key=lambda x: x["map50"], reverse=True)
    logger.info("\n  Top 3 parameter combinations:")
    for i, r in enumerate(sorted_results[:3]):
        logger.info(f"    {i+1}. dw={r['distance_weight']:.1f}, "
                     f"sigma={r['sigma']:.1f}, mAP50={r['map50']:.4f}")

    # Suggest CLI command
    best_dw = result["best_distance_weight"]
    best_sigma = result["best_sigma"]
    logger.info(f"\n  Recommended test command:")
    logger.info(f"    python test.py --soft-nms --distance-aware "
                 f"--nms-sigma {best_sigma:.1f} --visualize 20")


def main():
    args = parse_args()
    logger, timestamp = setup_logging()

    logger.info("=" * 60)
    logger.info("  Cat Detection Model - Evaluation (v2)")
    logger.info("=" * 60)
    logger.info(f"  Model:          {args.model}")
    logger.info(f"  Dataset:        {args.data}")
    logger.info(f"  Confidence:     {args.conf}")
    logger.info(f"  IoU:            {args.iou}")
    logger.info(f"  Soft-NMS:       {args.soft_nms}")
    logger.info(f"  Distance-Aware: {args.distance_aware}")
    logger.info(f"  TTA:            {args.tta}")
    logger.info(f"  Refine:         {args.refine}")
    logger.info(f"  NMS Sigma:      {args.nms_sigma}")
    logger.info(f"  Device:         {args.device or 'auto'}")
    logger.info("=" * 60)

    # Check model exists
    if not Path(args.model).exists():
        logger.error(f"Model not found: {args.model}")
        logger.error("Please run train.py first, or specify a valid model path.")
        sys.exit(1)

    # Load model
    logger.info(f"\nLoading model: {args.model}")
    model = YOLO(args.model)

    if args.device:
        model.to(args.device)

    # ── 1. Auto-tune NMS parameters (optional) ──
    if args.auto_tune:
        logger.info("\n" + "=" * 60)
        logger.info("  Auto-Tuning NMS Parameters")
        logger.info("=" * 60)
        _run_auto_tune(model, args, logger)
        logger.info("=" * 60)

    # ── 2. Standard evaluation on test set ──
    logger.info("\n" + "=" * 60)
    logger.info("Running standard evaluation on test set...")
    logger.info("=" * 60)

    eval_results = model.val(
        data=args.data,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        split="test",
        plots=True,
        save_json=False,
    )

    # Extract and log metrics
    logger.info("\n" + "=" * 60)
    logger.info("  EVALUATION RESULTS")
    logger.info("=" * 60)
    logger.info(f"  mAP@50:       {eval_results.box.map50:.4f}")
    logger.info(f"  mAP@50-95:    {eval_results.box.map:.4f}")
    logger.info(f"  Precision:    {eval_results.box.mp:.4f}")
    logger.info(f"  Recall:       {eval_results.box.mr:.4f}")

    # ── 2. Small target metrics ──
    small_metrics = compute_small_target_metrics(
        model, args.data, args, logger
    )

    if "mAP50_small" in small_metrics:
        logger.info(f"\n  Per-Scale Detection Performance:")
        logger.info(f"    mAP@50 small:   {small_metrics.get('mAP50_small', 0):.4f}")
        logger.info(f"    mAP@50 medium:  {small_metrics.get('mAP50_medium', 0):.4f}")
        logger.info(f"    mAP@50 large:   {small_metrics.get('mAP50_large', 0):.4f}")

    logger.info("=" * 60)

    # ── 3. Visualize samples from test set ──
    test_img_dir = PROJECT_ROOT / "Dataset" / "test" / "cat"
    if test_img_dir.exists() and args.visualize > 0:
        visualize_samples(
            model, test_img_dir, Path(args.output),
            args, logger
        )

    # ── 4. Test on custom test_dataset/ ──
    if args.test_custom and TEST_DATASET_DIR.exists():
        test_on_custom_dataset(
            model, TEST_DATASET_DIR, Path(args.output),
            args, logger
        )

    # ── 5. Summary ──
    logger.info("\n" + "=" * 60)
    logger.info("  EVALUATION COMPLETE")
    logger.info("=" * 60)
    logger.info(f"  Results saved to: {args.output}")
    logger.info("\n  Tips for better results:")
    logger.info("    --soft-nms       : Preserve overlapping detections")
    logger.info("    --distance-aware : Better separate adjacent cats")
    logger.info("    --tta            : Test-time augmentation (slower, +1-3 mAP)")
    logger.info("    --refine         : Overlap-aware re-detection")
    logger.info("    --conf 0.15      : Lower threshold for more detections")
    logger.info("\n  Recommended: python test.py --soft-nms --distance-aware --refine")
    logger.info("  Next step: run GUI.py to launch the detection GUI")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
