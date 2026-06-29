"""
drawing.py - Detection Box Rendering
======================================
Handles all image annotation and comparison image generation.
Extracted from the original monolithic GUI.py for separation of concerns.
"""

import datetime
import cv2
import numpy as np
from pathlib import Path

from .config import Config


def draw_detection_boxes(image: np.ndarray, detections: list,
                          conf_threshold: float = 0.25) -> tuple:
    """
    Draw multi-color detection boxes on the image.

    Args:
        image: BGR numpy array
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
        color_idx = (cat_count - 1) % len(Config.COLORS)
        color = Config.COLORS[color_idx]

        ix1, iy1, ix2, iy2 = map(int, [x1, y1, x2, y2])

        thickness = max(2, int(min(w, h) / 300))
        cv2.rectangle(img_draw, (ix1, iy1), (ix2, iy2), color, thickness)

        from_refined = det.get("from_refinement", False)
        from_tta = det.get("from_tta", False)
        tag = ""
        if from_refined:
            tag = " [R]"
        elif from_tta:
            tag = " [T]"

        label = f"Cat #{cat_count} {conf:.2f}{tag}"
        font_scale = max(0.5, min(w, h) / 1200)
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )

        cv2.rectangle(
            img_draw,
            (ix1, iy1 - text_h - baseline - 6),
            (ix1 + text_w + 6, iy1),
            color,
            -1,
        )
        cv2.putText(
            img_draw, label,
            (ix1 + 3, iy1 - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness // 2),
            cv2.LINE_AA,
        )

        bbox_area = (x2 - x1) * (y2 - y1)
        img_area = w * h
        area_pct = round((bbox_area / img_area) * 100, 2)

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


def classify_detection_mode(cat_count: int, details: list) -> dict:
    """Classify the detection result into modes."""
    has_small = any(d["is_small"] for d in details)
    has_refined = any(d.get("from_refinement") for d in details)
    has_tta = any(d.get("from_tta") for d in details)

    if cat_count == 0:
        mode = "no_detection"
        mode_label = "No cats detected"
    elif cat_count == 1:
        mode = "single"
        if has_small:
            mode_label = "Single cat (small target)"
        else:
            mode_label = "Single cat detected"
    else:
        mode = "multi"
        if has_small:
            mode_label = f"Multiple cats ({cat_count}) + small target(s)"
        else:
            mode_label = f"Multiple cats ({cat_count})"

    if details:
        avg_conf = sum(d["confidence"] for d in details) / len(details)
        if avg_conf < 0.6:
            complexity = "complex"
        elif avg_conf < 0.85:
            complexity = "moderate"
        else:
            complexity = "simple"
    else:
        complexity = "unknown"

    return {
        "mode": mode,
        "mode_label": mode_label,
        "cat_count": cat_count,
        "has_small_target": has_small,
        "has_refined": has_refined,
        "has_tta": has_tta,
        "scene_complexity": complexity,
    }


def save_comparison_image(original: np.ndarray, annotated: np.ndarray,
                           image_name: str, cat_count: int) -> str:
    """
    Save a side-by-side comparison image to the Image/ directory.

    Left: original image, Right: detection result.
    Filename format: YYYYMMDD_HHMMSS_<cat_count>cats_<original_name>.jpg

    Returns:
        Relative path of the saved file (relative to PROJECT_ROOT).
    """
    h_orig, w_orig = original.shape[:2]
    h_anno, w_anno = annotated.shape[:2]
    target_h = min(h_orig, h_anno, 720)

    if h_orig != target_h:
        scale = target_h / h_orig
        original = cv2.resize(original, (int(w_orig * scale), target_h))
    if h_anno != target_h:
        scale = target_h / h_anno
        annotated = cv2.resize(annotated, (int(w_anno * scale), target_h))

    comparison = np.hstack([original, annotated])

    mid_x = original.shape[1]
    cv2.line(comparison, (mid_x, 0), (mid_x, target_h), (255, 255, 255), 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.6, target_h / 800)
    thickness = 2

    cv2.putText(comparison, "Original", (10, 30), font, font_scale,
                (255, 255, 255), thickness, cv2.LINE_AA)
    cv2.putText(comparison, f"Detected ({cat_count} cats)", (mid_x + 10, 30),
                font, font_scale, (0, 255, 0), thickness, cv2.LINE_AA)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = Path(image_name).stem
    save_name = f"{timestamp}_{cat_count}cats_{base_name}.jpg"
    save_path = Config.IMAGE_DIR / save_name

    cv2.imwrite(str(save_path), comparison, [cv2.IMWRITE_JPEG_QUALITY, 92])

    return str(save_path.relative_to(Config.PROJECT_ROOT))
