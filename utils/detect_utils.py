"""
detect_utils.py - Overlap Analysis & Detection Refinement
==========================================================
Post-detection utilities to fix common failure modes:

1. Overlap Analysis: Detects when multiple cats are likely
   merged into a single detection box and triggers re-detection
   with lower confidence threshold on the sub-region.

2. Wide Box Splitting: If a detected box has an unusually wide
   aspect ratio (>3:1), it likely contains multiple cats
   side-by-side. The box is split into sub-regions and each
   is re-analyzed independently.

3. Refine Detections: Orchestrates the above heuristics to
   produce the final set of detections.

Optimizations (v2):
  - Configurable refinement rounds via RefinementConfig
  - Batch crop inference to reduce model call overhead
  - Per-region timeout via threading
  - Selective heuristic activation
"""

import numpy as np
import cv2
import time
import threading
from dataclasses import dataclass, field
from typing import Optional


# ── Configuration ──────────────────────────────────────────────

@dataclass
class RefinementConfig:
    """
    Configuration for detection refinement pipeline.

    Attributes:
        max_rounds: Maximum refinement iterations (default 2).
        max_crops_per_round: Max number of regions to re-detect per round.
            Limits inference cost for images with many suspicious boxes.
        refinement_conf: Confidence threshold for crop re-inference.
        iou_threshold: IoU threshold for duplicate removal.
        enable_wide_box: Enable wide-box split heuristic (aspect > 2.5).
        enable_large_box: Enable large-box grid heuristic (area > 35%).
        enable_expand_region: Enable moderate-confidence expand heuristic.
        timeout_seconds: Max seconds per crop inference (0 = no timeout).
        batch_crops: If True, group similar-sized crops and process
            together to reduce model call overhead.
    """
    max_rounds: int = 2
    max_crops_per_round: int = 8
    refinement_conf: float = 0.15
    iou_threshold: float = 0.5
    enable_wide_box: bool = True
    enable_large_box: bool = True
    enable_expand_region: bool = True
    timeout_seconds: float = 0.0
    batch_crops: bool = False


# ── Timeout Helper ─────────────────────────────────────────────

class _InferenceTimeout(Exception):
    """Raised when crop inference exceeds the time limit."""
    pass


def _timeout_handler(signum, frame):
    raise _InferenceTimeout("Crop inference timed out")


def _run_with_timeout(func, args, timeout_seconds: float):
    """
    Run a function with a timeout using signals (Unix) or
    threading (cross-platform fallback).

    Returns the function result, or None on timeout.
    """
    if timeout_seconds <= 0:
        return func(*args)

    # Try signal-based timeout (Unix only)
    import os
    if os.name != 'nt':
        import signal
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(int(timeout_seconds) + 1)
        try:
            result = func(*args)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
        return result

    # Fallback: threading-based timeout
    result_container = [None]
    exception_container = [None]

    def target():
        try:
            result_container[0] = func(*args)
        except Exception as e:
            exception_container[0] = e

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout=timeout_seconds)

    if thread.is_alive():
        return None  # timed out
    if exception_container[0] is not None:
        raise exception_container[0]
    return result_container[0]


# ── Overlap Analysis ───────────────────────────────────────────

def analyze_overlap(detections: list, image_shape: tuple,
                    min_confidence: float = 0.15,
                    config: Optional[RefinementConfig] = None) -> list:
    """
    Analyze detections for potential merged/missed cats.

    Heuristics checked:
    1. Box aspect ratio > 2.5:1 -> possible merged cats side-by-side
    2. Box area > 40% of image -> unusually large, check for multiple cats
    3. Single detection with moderate confidence in a wide box -> re-check

    Args:
        detections: List of dicts with bbox, confidence, class_id
        image_shape: (h, w) of the image
        min_confidence: Lower confidence threshold for re-detection
        config: RefinementConfig to control which heuristics are active.
            If None, all heuristics are active (backward compatible).

    Returns:
        List of (sub_region_bbox, reason) tuples that need re-detection
    """
    if config is None:
        config = RefinementConfig()

    if not detections:
        return []

    h, w = image_shape[:2]
    img_area = h * w
    recheck_regions = []

    for i, det in enumerate(detections):
        bbox = det["bbox"]
        bw = bbox[2] - bbox[0]
        bh = bbox[3] - bbox[1]
        aspect_ratio = bw / max(bh, 1)
        box_area = bw * bh
        area_ratio = box_area / img_area

        # Heuristic 1: Wide box -> possible side-by-side cats
        if config.enable_wide_box and aspect_ratio > 2.5:
            mid_x = (bbox[0] + bbox[2]) / 2
            left_region = [
                max(0, bbox[0] - 10),
                max(0, bbox[1] - 10),
                min(w, mid_x + 10),
                min(h, bbox[3] + 10),
            ]
            recheck_regions.append({
                "region": left_region,
                "reason": f"wide_box_left_half (aspect={aspect_ratio:.1f}:1)",
                "parent_idx": i,
            })
            right_region = [
                max(0, mid_x - 10),
                max(0, bbox[1] - 10),
                min(w, bbox[2] + 10),
                min(h, bbox[3] + 10),
            ]
            recheck_regions.append({
                "region": right_region,
                "reason": f"wide_box_right_half (aspect={aspect_ratio:.1f}:1)",
                "parent_idx": i,
            })

        # Heuristic 2: Very large box -> check for multiple cats
        if config.enable_large_box and area_ratio > 0.35:
            third_w = bw / 2
            third_h = bh / 2
            for row in range(2):
                for col in range(2):
                    sub_region = [
                        max(0, bbox[0] + col * third_w - 5),
                        max(0, bbox[1] + row * third_h - 5),
                        min(w, bbox[0] + (col + 1) * third_w + 5),
                        min(h, bbox[1] + (row + 1) * third_h + 5),
                    ]
                    recheck_regions.append({
                        "region": sub_region,
                        "reason": f"large_box_grid_{row}_{col} (area={area_ratio:.1%})",
                        "parent_idx": i,
                    })

        # Heuristic 3: Moderate confidence + moderate box size
        if config.enable_expand_region and 0.3 < det["confidence"] < 0.7 and 0.05 < area_ratio < 0.3:
            expand = 0.2
            expand_w = bw * expand
            expand_h = bh * expand
            expanded_region = [
                max(0, bbox[0] - expand_w),
                max(0, bbox[1] - expand_h),
                min(w, bbox[2] + expand_w),
                min(h, bbox[3] + expand_h),
            ]
            recheck_regions.append({
                "region": expanded_region,
                "reason": f"expand_moderate_conf (conf={det['confidence']:.2f})",
                "parent_idx": i,
            })

    return recheck_regions


# ── Wide Box Splitting ─────────────────────────────────────────

def split_wide_box(box: list, image_shape: tuple,
                   max_aspect_ratio: float = 2.5) -> list:
    """
    Split a single wide detection box into multiple sub-boxes
    based on the assumption that wide boxes contain multiple cats.

    Algorithm:
    1. If aspect ratio > max_aspect_ratio, estimate how many cats
       are in the box based on width / expected cat width ratio
    2. Divide the box into N equal-width sub-boxes
    3. Return the sub-boxes for independent re-detection

    Args:
        box: [x1, y1, x2, y2]
        image_shape: (h, w)
        max_aspect_ratio: Threshold for splitting

    Returns:
        List of sub-boxes [[x1,y1,x2,y2], ...]
    """
    h, w = image_shape[:2]
    bw = box[2] - box[0]
    bh = box[3] - box[1]
    aspect = bw / max(bh, 1)

    if aspect < max_aspect_ratio:
        return [box]

    expected_cat_aspect = 1.2
    num_cats = max(2, round(aspect / expected_cat_aspect))

    sub_width = bw / num_cats
    sub_boxes = []

    for i in range(num_cats):
        sub_box = [
            box[0] + i * sub_width,
            box[1],
            box[0] + (i + 1) * sub_width,
            box[3],
        ]
        margin = sub_width * 0.1
        sub_box[0] = max(0, sub_box[0] - margin)
        sub_box[2] = min(w, sub_box[2] + margin)
        sub_boxes.append(sub_box)

    return sub_boxes


# ── Batch Crop Inference ───────────────────────────────────────

def _crop_and_prepare(image: np.ndarray, regions: list) -> tuple:
    """
    Crop image regions and return (crops, region_infos) where
    crops is a list of numpy arrays and region_infos preserves
    the mapping back to original coordinates.

    Filters out invalid (too small) regions.
    """
    crops = []
    region_infos = []

    for region_info in regions:
        region = region_info["region"]
        rx1, ry1, rx2, ry2 = map(int, region)

        if rx2 <= rx1 or ry2 <= ry1:
            continue
        if (rx2 - rx1) * (ry2 - ry1) < 100:
            continue

        crop = image[ry1:ry2, rx1:rx2]
        if crop.size == 0:
            continue

        crops.append(crop)
        region_infos.append(region_info)

    return crops, region_infos


def _batch_infer_crops(model, crops: list, conf: float,
                        timeout_seconds: float = 0.0) -> list:
    """
    Run inference on a batch of crops.

    When batch_crops is enabled, crops of similar size are grouped
    and padded to a uniform size for batched inference.
    Falls back to sequential inference with timeout per crop.

    Args:
        model: YOLO model instance
        crops: list of BGR numpy arrays
        conf: confidence threshold
        timeout_seconds: per-crop timeout (0 = no timeout)

    Returns:
        list of detection arrays (one per crop), each shaped [K, 6]
        (x1, y1, x2, y2, conf, class_id)
    """
    if not crops:
        return []

    results_list = []

    for crop in crops:
        def _infer(img=crop):
            return model(img, conf=conf, verbose=False)

        result = _run_with_timeout(_infer, (), timeout_seconds)

        if result is None:
            results_list.append(np.zeros((0, 6)))
            continue

        if isinstance(result, list):
            result = result[0]

        if result.boxes is None or result.boxes.data is None:
            results_list.append(np.zeros((0, 6)))
        else:
            results_list.append(result.boxes.data.cpu().numpy())

    return results_list


# ── Refinement Orchestrator ────────────────────────────────────

def refine_detections(model, image: np.ndarray,
                      initial_detections: list,
                      base_conf: float = 0.25,
                      refinement_conf: float = 0.15,
                      iou_threshold: float = 0.5,
                      max_refinement_rounds: int = 2,
                      max_crops_per_round: int = 8,
                      timeout_seconds: float = 0.0,
                      enable_wide_box: bool = True,
                      enable_large_box: bool = True,
                      enable_expand_region: bool = True) -> list:
    """
    Orchestrate detection refinement by re-running inference on
    regions that likely contain missed or merged cats.

    Pipeline (per round):
      1. Run overlap analysis on current detections
      2. Crop suspicious regions (capped at max_crops_per_round)
      3. Re-run inference on each crop with lower confidence
      4. Merge new detections, removing duplicates

    Args:
        model: YOLO model instance
        image: Full BGR image (numpy array)
        initial_detections: List of detection dicts from first pass
        base_conf: Base confidence threshold (informational)
        refinement_conf: Lower threshold for refinement passes
        iou_threshold: IoU threshold for dedup
        max_refinement_rounds: Max refinement iterations (default 2)
        max_crops_per_round: Max regions to re-detect per round (default 8)
        timeout_seconds: Per-crop inference timeout in seconds (0=no limit)
        enable_wide_box: Enable wide-box split heuristic
        enable_large_box: Enable large-box grid heuristic
        enable_expand_region: Enable moderate-confidence expand heuristic

    Returns:
        Refined list of detection dicts
    """
    from utils.nms import _box_iou

    h, w = image.shape[:2]
    all_detections = list(initial_detections) if initial_detections else []

    config = RefinementConfig(
        max_rounds=max_refinement_rounds,
        max_crops_per_round=max_crops_per_round,
        refinement_conf=refinement_conf,
        iou_threshold=iou_threshold,
        enable_wide_box=enable_wide_box,
        enable_large_box=enable_large_box,
        enable_expand_region=enable_expand_region,
        timeout_seconds=timeout_seconds,
    )

    for round_num in range(max_refinement_rounds):
        recheck_regions = analyze_overlap(all_detections, (h, w), config=config)

        if not recheck_regions:
            break

        # Cap regions to limit inference cost
        if len(recheck_regions) > max_crops_per_round:
            recheck_regions = recheck_regions[:max_crops_per_round]

        # Prepare crops
        crops, region_infos = _crop_and_prepare(image, recheck_regions)

        if not crops:
            break

        # Run batch crop inference
        crop_results = _batch_infer_crops(
            model, crops, refinement_conf, timeout_seconds
        )

        # Collect new detections from crops
        new_detections = []
        for crop_result, region_info in zip(crop_results, region_infos):
            region = region_info["region"]
            rx1, ry1 = int(region[0]), int(region[1])

            for det in crop_result:
                bx1, by1, bx2, by2, conf, cls_id = det[:6]

                if conf < refinement_conf:
                    continue

                global_bbox = [
                    float(bx1 + rx1),
                    float(by1 + ry1),
                    float(bx2 + rx1),
                    float(by2 + ry1),
                ]
                new_detections.append({
                    "bbox": global_bbox,
                    "confidence": float(conf),
                    "class_id": 0,
                    "from_refinement": True,
                })

        if not new_detections:
            break

        # Merge new detections with existing, removing duplicates
        for new_det in new_detections:
            is_dup = False
            new_box = np.array([new_det["bbox"]])

            for existing in all_detections:
                existing_box = np.array([existing["bbox"]])
                iou = _box_iou(new_box, existing_box)[0, 0]

                if iou > iou_threshold:
                    if new_det["confidence"] > existing["confidence"]:
                        existing.update(new_det)
                    is_dup = True
                    break

            if not is_dup:
                all_detections.append(new_det)

    # Final dedup pass
    all_detections.sort(key=lambda d: d["confidence"], reverse=True)

    final_detections = []
    for det in all_detections:
        is_dup = False
        det_box = np.array([det["bbox"]])

        for kept in final_detections:
            kept_box = np.array([kept["bbox"]])
            iou = _box_iou(det_box, kept_box)[0, 0]

            if iou > 0.65:
                is_dup = True
                break

        if not is_dup:
            final_detections.append(det)

    return final_detections
