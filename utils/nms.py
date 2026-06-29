"""
nms.py - Soft-NMS, Distance-Aware NMS, Weighted Box Fusion, and Auto-Tune
============================================================================
Addresses the multi-cat merging problem by replacing aggressive
standard NMS with instance-preserving alternatives.

Soft-NMS: Instead of killing overlapping boxes, reduces their
confidence scores proportionally to IoU overlap. This preserves
nearby but distinct detections.

Distance-Aware NMS: Uses a combined penalty of IoU + center
distance to better separate touching/adjacent objects.

Weighted Box Fusion (WBF): Merges predictions from multiple
augmentations (TTA) by weighted averaging instead of hard NMS.

Auto-Tune: Grid-searches (distance_weight, sigma) on a small
validation set to find parameters that maximize mAP@50.

Reference:
  - Soft-NMS: Bodla et al., ICCV 2017
  - WBF: Solovyev et al., 2020
"""

import numpy as np
import torch


# ── Helpers ────────────────────────────────────────────────────

def _box_iou(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """
    Compute IoU between two sets of boxes.

    Args:
        boxes1: [N, 4] array of (x1, y1, x2, y2)
        boxes2: [M, 4] array of (x1, y1, x2, y2)

    Returns:
        [N, M] IoU matrix
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter
    return inter / (union + 1e-16)


def _box_center_distance(boxes1: np.ndarray, boxes2: np.ndarray,
                          image_diagonal: float = 1.0) -> np.ndarray:
    """
    Compute normalized center distance between two sets of boxes.

    Args:
        boxes1: [N, 4] array of (x1, y1, x2, y2)
        boxes2: [M, 4] array of (x1, y1, x2, y2)
        image_diagonal: Image diagonal length for normalization

    Returns:
        [N, M] matrix of normalized center distances [0, 1]
    """
    centers1 = np.stack([
        (boxes1[:, 0] + boxes1[:, 2]) / 2,
        (boxes1[:, 1] + boxes1[:, 3]) / 2,
    ], axis=1)

    centers2 = np.stack([
        (boxes2[:, 0] + boxes2[:, 2]) / 2,
        (boxes2[:, 1] + boxes2[:, 3]) / 2,
    ], axis=1)

    diff = centers1[:, None, :] - centers2[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=2))
    return dist / (image_diagonal + 1e-16)


def _compute_map50(pred_boxes: np.ndarray, pred_scores: np.ndarray,
                   gt_boxes: np.ndarray, iou_threshold: float = 0.5) -> float:
    """
    Compute mAP@50 for a single image.

    Matches predictions to ground truth boxes by IoU >= threshold,
    then computes the area under the precision-recall curve.

    Args:
        pred_boxes: [N, 4] predicted boxes
        pred_scores: [N] prediction confidence scores
        gt_boxes: [M, 4] ground truth boxes
        iou_threshold: IoU threshold for a true positive

    Returns:
        mAP@50 value (float in [0, 1])
    """
    if len(pred_boxes) == 0:
        return 1.0 if len(gt_boxes) == 0 else 0.0
    if len(gt_boxes) == 0:
        return 0.0

    # Sort predictions by score descending
    order = pred_scores.argsort()[::-1]
    pred_boxes = pred_boxes[order]
    pred_scores = pred_scores[order]

    # Match each prediction to a GT box (greedy, max-IoU)
    gt_matched = np.zeros(len(gt_boxes), dtype=bool)
    tp = np.zeros(len(pred_boxes), dtype=int)
    fp = np.zeros(len(pred_boxes), dtype=int)

    for i in range(len(pred_boxes)):
        if len(gt_boxes) == 0:
            fp[i] = 1
            continue

        ious = _box_iou(pred_boxes[i:i+1], gt_boxes)[0]
        best_iou = ious.max()
        best_idx = ious.argmax()

        if best_iou >= iou_threshold and not gt_matched[best_idx]:
            gt_matched[best_idx] = True
            tp[i] = 1
        else:
            fp[i] = 1

    # Precision-recall curve
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    precisions = cum_tp / (cum_tp + cum_fp + 1e-16)
    recalls = cum_tp / (len(gt_boxes) + 1e-16)

    # Add recall=0 point and recall=1 point
    precisions = np.concatenate([[1.0], precisions])
    recalls = np.concatenate([[0.0], recalls])

    # Enforce monotonically non-increasing precision
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])

    # Integrate
    ap = np.trapz(precisions, recalls)
    return max(0.0, ap)


# ── NMS Algorithms ─────────────────────────────────────────────

def soft_nms(boxes: np.ndarray, scores: np.ndarray,
             sigma: float = 0.5, iou_threshold: float = 0.5,
             method: str = "gaussian") -> tuple:
    """
    Soft-NMS: decay scores instead of removing boxes.

    For multi-cat detection, this preserves overlapping boxes by reducing
    their scores rather than eliminating them outright. Nearby cats that
    would be killed by standard NMS survive with slightly lower confidence.

    Args:
        boxes: [N, 4] array of (x1, y1, x2, y2)
        scores: [N] array of confidence scores
        sigma: Gaussian decay parameter (higher = more suppression)
        iou_threshold: Minimum IoU to apply penalty
        method: "gaussian" or "linear"

    Returns:
        (kept_boxes, kept_scores, kept_indices)
    """
    N = len(boxes)
    if N == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)

    order = scores.argsort()[::-1]
    boxes = boxes[order].copy()
    scores = scores[order].copy()

    kept_boxes = []
    kept_scores = []
    kept_indices = []

    while len(boxes) > 0:
        kept_boxes.append(boxes[0])
        kept_scores.append(scores[0])
        kept_indices.append(order[0])

        if len(boxes) == 1:
            break

        ious = _box_iou(boxes[0:1], boxes[1:])[0]

        if method == "gaussian":
            decay = np.exp(-(ious * ious) / sigma)
        else:
            decay = np.ones_like(ious)
            decay[ious > iou_threshold] = 1 - ious[ious > iou_threshold]

        scores[1:] = scores[1:] * decay

        near_dup = ious > 0.95
        keep = (scores[1:] > 0.001) & ~near_dup
        boxes = boxes[1:][keep]
        scores = scores[1:][keep]
        order = order[1:][keep]

    return np.array(kept_boxes), np.array(kept_scores), np.array(kept_indices)


def distance_aware_nms(boxes: np.ndarray, scores: np.ndarray,
                       image_shape: tuple,
                       iou_threshold: float = 0.5,
                       distance_weight: float = 0.3,
                       sigma: float = 0.5) -> tuple:
    """
    Distance-aware Soft-NMS: combines IoU and center distance
    to better separate adjacent/touching objects.

    This is the key solution to the multi-cat merging problem:
    - Two cats side-by-side have moderate IoU but DIFFERENT centers
    - The distance penalty REDUCES suppression when centers are far apart
    - Result: both boxes survive with high scores

    Args:
        boxes: [N, 4] array of (x1, y1, x2, y2)
        scores: [N] array of confidence scores
        image_shape: (height, width) of the image
        iou_threshold: Base IoU threshold
        distance_weight: How much center distance matters
            (0 = pure IoU, 1 = pure distance-based)
        sigma: Gaussian Soft-NMS decay parameter

    Returns:
        (kept_boxes, kept_scores, kept_indices)
    """
    N = len(boxes)
    if N == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)

    h, w = image_shape[:2]
    diag = np.sqrt(h**2 + w**2)

    order = scores.argsort()[::-1]
    boxes = boxes[order].copy()
    scores = scores[order].copy()

    kept_boxes = []
    kept_scores = []
    kept_indices = []

    while len(boxes) > 0:
        kept_boxes.append(boxes[0])
        kept_scores.append(scores[0])
        kept_indices.append(order[0])

        if len(boxes) == 1:
            break

        ious = _box_iou(boxes[0:1], boxes[1:])[0]
        center_dists = _box_center_distance(boxes[0:1], boxes[1:], diag)[0]

        # Combined penalty: high IoU + close centers = strong suppression
        #                    high IoU + far centers   = weak suppression
        combined = (1 - distance_weight) * ious + distance_weight * (1 - center_dists)

        near_dup = ious > 0.95
        decay = np.exp(-(combined * combined) / sigma)
        scores[1:] = scores[1:] * decay

        keep = (scores[1:] > 0.001) & ~near_dup
        boxes = boxes[1:][keep]
        scores = scores[1:][keep]
        order = order[1:][keep]

    return np.array(kept_boxes), np.array(kept_scores), np.array(kept_indices)


def auto_tune_nms_params(
    val_samples: list,
    distance_weights: list = None,
    sigmas: list = None,
    iou_threshold: float = 0.5,
) -> dict:
    """
    Grid-search optimal (distance_weight, sigma) for distance_aware_nms
    on a small validation set.

    The function runs distance_aware_nms with every (dw, sigma) combination
    on each validation sample and picks the pair that maximizes mAP@50.

    Args:
        val_samples: list of dicts, each with:
            - "pred_boxes": [N, 4] pre-NMS predicted boxes (from YOLO)
            - "pred_scores": [N] pre-NMS prediction scores
            - "gt_boxes": [M, 4] ground-truth boxes (can be empty)
        distance_weights: list of distance_weight values to try.
            Default: [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        sigmas: list of sigma values to try.
            Default: [0.3, 0.5, 0.7, 1.0]
        iou_threshold: IoU threshold for mAP@50 evaluation.

    Returns:
        dict with keys:
            - "best_distance_weight": float
            - "best_sigma": float
            - "best_map50": float
            - "all_results": list of dicts with (dw, sigma, map50) per combo
            - "preset": recommended preset name ("conservative" |
                "balanced" | "aggressive") based on avg cat count
    """
    if distance_weights is None:
        distance_weights = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    if sigmas is None:
        sigmas = [0.3, 0.5, 0.7, 1.0]

    # Compute average cats per image for preset recommendation
    avg_cats = np.mean([
        len(s.get("gt_boxes", [])) for s in val_samples
    ]) if val_samples else 1.0

    if avg_cats <= 1.2:
        recommended_preset = "conservative"
    elif avg_cats <= 3.0:
        recommended_preset = "balanced"
    else:
        recommended_preset = "aggressive"

    results = []
    best_map = -1.0
    best_dw = distance_weights[0]
    best_sigma = sigmas[0]

    for dw in distance_weights:
        for sigma in sigmas:
            map_scores = []

            for sample in val_samples:
                pred_boxes = sample.get("pred_boxes", np.zeros((0, 4)))
                pred_scores = sample.get("pred_scores", np.zeros(0))
                gt_boxes = sample.get("gt_boxes", np.zeros((0, 4)))

                if len(pred_boxes) == 0:
                    ap = 1.0 if len(gt_boxes) == 0 else 0.0
                    map_scores.append(ap)
                    continue

                img_h = sample.get("image_height", 480)
                img_w = sample.get("image_width", 480)

                kept_boxes, kept_scores, _ = distance_aware_nms(
                    pred_boxes, pred_scores,
                    image_shape=(img_h, img_w),
                    iou_threshold=iou_threshold,
                    distance_weight=dw,
                    sigma=sigma,
                )

                ap = _compute_map50(kept_boxes, kept_scores, gt_boxes, iou_threshold)
                map_scores.append(ap)

            mean_map = float(np.mean(map_scores)) if map_scores else 0.0
            results.append({
                "distance_weight": dw,
                "sigma": sigma,
                "map50": mean_map,
            })

            if mean_map > best_map:
                best_map = mean_map
                best_dw = dw
                best_sigma = sigma

    return {
        "best_distance_weight": best_dw,
        "best_sigma": best_sigma,
        "best_map50": best_map,
        "all_results": results,
        "preset": recommended_preset,
        "avg_cats_per_image": float(avg_cats),
        "val_sample_count": len(val_samples),
    }


def get_nms_preset(preset: str = "balanced") -> dict:
    """
    Return recommended (distance_weight, sigma) presets for common scenarios.

    Args:
        preset: one of "conservative", "balanced", "aggressive"

    Returns:
        dict with distance_weight, sigma, description, and best_for
    """
    presets = {
        "conservative": {
            "distance_weight": 0.1,
            "sigma": 0.3,
            "description": (
                "低 distance_weight + 低 sigma：保留更多框，"
                "适合单猫为主、多猫稀少的场景"
            ),
            "best_for": "单猫场景, 低误检容忍度",
        },
        "balanced": {
            "distance_weight": 0.3,
            "sigma": 0.5,
            "description": (
                "均衡组合：默认参数，适合大多数多猫场景"
            ),
            "best_for": "通用多猫检测, 室内外混合",
        },
        "aggressive": {
            "distance_weight": 0.5,
            "sigma": 0.7,
            "description": (
                "高 distance_weight + 高 sigma：强力分离并排猫，"
                "适合密集猫群场景"
            ),
            "best_for": "密集多猫场景, 流浪猫聚集",
        },
    }
    if preset not in presets:
        preset = "balanced"
    return {"preset": preset, **presets[preset]}


# ── WBF ────────────────────────────────────────────────────────

def weighted_box_fusion(boxes_list: list, scores_list: list,
                        iou_threshold: float = 0.45) -> tuple:
    """
    Weighted Box Fusion (WBF): merge predictions from multiple sources
    (e.g., TTA augmentations) by weighted averaging.

    Unlike NMS which picks one box per cluster, WBF averages all boxes
    in a cluster weighted by their confidence. This produces more
    accurate bounding boxes, especially for small/occluded cats.

    Args:
        boxes_list: List of [N_i, 4] box arrays from different sources
        scores_list: List of [N_i] score arrays from different sources
        iou_threshold: IoU threshold for box clustering

    Returns:
        (fused_boxes [M, 4], fused_scores [M])
    """
    all_boxes = []
    all_scores = []
    for boxes, scores in zip(boxes_list, scores_list):
        if len(boxes) > 0:
            all_boxes.append(boxes)
            all_scores.append(scores)

    if not all_boxes:
        return np.zeros((0, 4)), np.zeros(0)

    all_boxes = np.concatenate(all_boxes, axis=0)
    all_scores = np.concatenate(all_scores, axis=0)

    if len(all_boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0)

    order = all_scores.argsort()[::-1]
    all_boxes = all_boxes[order]
    all_scores = all_scores[order]

    clusters = []
    used = np.zeros(len(all_boxes), dtype=bool)

    for i in range(len(all_boxes)):
        if used[i]:
            continue
        cluster = [i]
        used[i] = True
        for j in range(i + 1, len(all_boxes)):
            if used[j]:
                continue
            iou = _box_iou(all_boxes[i:i+1], all_boxes[j:j+1])[0, 0]
            if iou > iou_threshold:
                cluster.append(j)
                used[j] = True
        clusters.append(cluster)

    fused_boxes = []
    fused_scores = []
    for cluster in clusters:
        cluster_boxes = all_boxes[cluster]
        cluster_scores = all_scores[cluster]
        weights = cluster_scores / (cluster_scores.sum() + 1e-16)
        fused_box = np.sum(cluster_boxes * weights[:, None], axis=0)
        fused_score = cluster_scores.mean()
        fused_boxes.append(fused_box)
        fused_scores.append(fused_score)

    return np.array(fused_boxes), np.array(fused_scores)


# ── Ultralytics Bridge ─────────────────────────────────────────

def apply_soft_nms_to_ultralytics(results, conf_threshold: float = 0.25,
                                   iou_threshold: float = 0.5,
                                   sigma: float = 0.5,
                                   use_distance_aware: bool = True,
                                   image_shape: tuple = None,
                                   distance_weight: float = 0.3) -> list:
    """
    Apply Soft-NMS / Distance-Aware NMS to ultralytics Results objects.

    This is the main entry point for test.py and GUI.py.
    Replaces the built-in NMS with our improved version.

    Args:
        results: Ultralytics Results object or list of results
        conf_threshold: Minimum confidence to keep
        iou_threshold: IoU threshold for suppression
        sigma: Soft-NMS sigma parameter
        use_distance_aware: Whether to use distance-aware NMS
        image_shape: (h, w) for distance normalization
        distance_weight: Weight for center distance penalty (0-1)

    Returns:
        List of dicts with filtered detections: [{bbox, confidence, class_id}, ...]
    """
    if isinstance(results, list):
        result = results[0]
    else:
        result = results

    if result.boxes is None or result.boxes.data is None or len(result.boxes.data) == 0:
        return []

    det_data = result.boxes.data.cpu().numpy()

    boxes = det_data[:, :4].astype(np.float64)
    scores = det_data[:, 4].astype(np.float64)

    if len(det_data[0]) > 5:
        class_ids = det_data[:, 5].astype(int)
    else:
        class_ids = np.zeros(len(det_data), dtype=int)

    conf_mask = scores >= conf_threshold
    boxes = boxes[conf_mask]
    scores = scores[conf_mask]
    class_ids = class_ids[conf_mask]

    if len(boxes) == 0:
        return []

    all_detections = []
    unique_classes = np.unique(class_ids)

    for cls_id in unique_classes:
        cls_mask = class_ids == cls_id
        cls_boxes = boxes[cls_mask]
        cls_scores = scores[cls_mask]

        if use_distance_aware and image_shape is not None:
            kept_boxes, kept_scores, kept_idx = distance_aware_nms(
                cls_boxes, cls_scores, image_shape,
                iou_threshold=iou_threshold,
                distance_weight=distance_weight,
                sigma=sigma,
            )
        else:
            kept_boxes, kept_scores, kept_idx = soft_nms(
                cls_boxes, cls_scores,
                sigma=sigma,
                iou_threshold=iou_threshold,
                method="gaussian",
            )

        for i in range(len(kept_boxes)):
            all_detections.append({
                "bbox": kept_boxes[i].tolist(),
                "confidence": float(kept_scores[i]),
                "class_id": int(cls_id),
            })

    all_detections.sort(key=lambda d: d["confidence"], reverse=True)
    return all_detections
