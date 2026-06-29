"""
detection.py - Detection Pipeline
===================================
Core detection logic: model inference, NMS post-processing,
TTA, and overlap-aware refinement.
Extracted from the original monolithic GUI.py.
"""

import cv2
import numpy as np
from ultralytics import YOLO

from .config import Config


def run_detection_pipeline(model, image: np.ndarray,
                            conf: float, iou: float,
                            use_soft_nms: bool = True,
                            use_distance_aware: bool = True,
                            use_tta: bool = False,
                            use_refine: bool = False,
                            nms_sigma: float = 0.5,
                            distance_weight: float = 0.3,
                            refinement_rounds: int = 2,
                            max_crops_per_round: int = 8) -> list:
    """
    Run the detection pipeline with selected options.

    Pipeline stages (each independently toggleable):
      1. Inference: YOLOv8 forward pass (standard or TTA)
      2. NMS: Standard / Soft-NMS / Distance-Aware NMS
      3. Refinement: Overlap-aware re-detection

    Args:
        model: YOLO model instance
        image: BGR numpy array
        conf: Confidence threshold
        iou: IoU threshold for NMS
        use_soft_nms: Enable Soft-NMS post-processing
        use_distance_aware: Enable distance-aware penalty
        use_tta: Enable Test-Time Augmentation (flip only in GUI mode)
        use_refine: Enable overlap-aware refinement
        nms_sigma: Soft-NMS sigma parameter
        distance_weight: Weight for center distance in combined penalty
        refinement_rounds: Max refinement iterations
        max_crops_per_round: Max crop regions per refinement round

    Returns:
        List of detection dicts: [{bbox, confidence, class_id, ...}, ...]
    """
    h, w = image.shape[:2]
    detections = []

    if use_tta:
        detections = _run_tta_pipeline(model, image, conf, iou,
                                        use_soft_nms, use_distance_aware,
                                        nms_sigma, distance_weight, (h, w))
    else:
        detections = _run_standard_pipeline(
            model, image, conf, iou,
            use_soft_nms, use_distance_aware,
            nms_sigma, distance_weight, (h, w)
        )

    # Overlap-aware refinement
    if use_refine and detections:
        detections = _run_refinement(
            model, image, detections, conf, iou,
            refinement_rounds, max_crops_per_round
        )

    return detections


def _run_standard_pipeline(model, image, conf, iou,
                            use_soft_nms, use_distance_aware,
                            sigma, distance_weight, image_shape):
    """Run single-pass inference with optional Soft-NMS."""
    from utils.nms import apply_soft_nms_to_ultralytics

    results = model(image, conf=conf, verbose=False)

    if use_soft_nms:
        return apply_soft_nms_to_ultralytics(
            results,
            conf_threshold=conf,
            iou_threshold=iou,
            sigma=sigma,
            use_distance_aware=use_distance_aware,
            image_shape=image_shape,
            distance_weight=distance_weight,
        )
    else:
        detections = []
        if isinstance(results, list):
            result = results[0]
        else:
            result = results

        if result.boxes is not None and result.boxes.data is not None:
            det_data = result.boxes.data.cpu().numpy()
            for det in det_data:
                if float(det[4]) >= conf:
                    detections.append({
                        "bbox": det[:4].tolist(),
                        "confidence": float(det[4]),
                        "class_id": int(det[5]) if len(det) > 5 else 0,
                    })
        return detections


def _run_tta_pipeline(model, image, conf, iou,
                      use_soft_nms, use_distance_aware,
                      sigma, distance_weight, image_shape):
    """Run TTA: original + horizontal flip, fuse via WBF."""
    from utils.nms import weighted_box_fusion, apply_soft_nms_to_ultralytics

    h, w = image_shape
    all_boxes = []
    all_scores = []

    # Run 1: Original image
    results1 = model(image, conf=conf, verbose=False)
    if isinstance(results1, list):
        results1 = results1[0]
    if results1.boxes is not None and results1.boxes.data is not None:
        dets = results1.boxes.data.cpu().numpy()
        all_boxes.append(dets[:, :4])
        all_scores.append(dets[:, 4])

    # Run 2: Horizontal flip
    flipped = cv2.flip(image, 1)
    results2 = model(flipped, conf=conf, verbose=False)
    if isinstance(results2, list):
        results2 = results2[0]
    if results2.boxes is not None and results2.boxes.data is not None:
        dets = results2.boxes.data.cpu().numpy()
        boxes_f = dets[:, :4].copy()
        x1_f = w - boxes_f[:, 2]
        x2_f = w - boxes_f[:, 0]
        boxes_f[:, 0] = x1_f
        boxes_f[:, 2] = x2_f
        all_boxes.append(boxes_f)
        all_scores.append(dets[:, 4])

    # Fuse via WBF
    detections = []
    if all_boxes:
        fused_boxes, fused_scores = weighted_box_fusion(all_boxes, all_scores, iou)
        for i in range(len(fused_boxes)):
            if fused_scores[i] >= conf:
                detections.append({
                    "bbox": fused_boxes[i].tolist(),
                    "confidence": float(fused_scores[i]),
                    "class_id": 0,
                    "from_tta": True,
                })

    # Apply Soft-NMS on TTA-fused results if requested
    if use_soft_nms and detections:
        boxes = np.array([d["bbox"] for d in detections])
        scores = np.array([d["confidence"] for d in detections])

        if use_distance_aware:
            from utils.nms import distance_aware_nms
            kept_boxes, kept_scores, _ = distance_aware_nms(
                boxes, scores, image_shape,
                iou_threshold=iou,
                distance_weight=distance_weight,
                sigma=sigma,
            )
        else:
            from utils.nms import soft_nms
            kept_boxes, kept_scores, _ = soft_nms(
                boxes, scores,
                sigma=sigma,
                iou_threshold=iou,
                method="gaussian",
            )

        detections = [
            {"bbox": kept_boxes[i].tolist(),
             "confidence": float(kept_scores[i]),
             "class_id": 0}
            for i in range(len(kept_boxes))
        ]

    return detections


def _run_refinement(model, image, detections, base_conf, iou,
                    max_rounds, max_crops):
    """Run overlap-aware refinement on initial detections."""
    from utils.detect_utils import refine_detections

    return refine_detections(
        model, image, detections,
        base_conf=base_conf,
        refinement_conf=max(0.10, base_conf * 0.6),
        iou_threshold=iou,
        max_refinement_rounds=max_rounds,
        max_crops_per_round=max_crops,
    )
