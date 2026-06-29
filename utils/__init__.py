"""
utils/ - Cat Detection Utility Package
=======================================
Soft-NMS, Distance-Aware NMS, Weighted Box Fusion, overlap analysis,
detection refinement, and parameter auto-tuning utilities.
"""

from .nms import (
    soft_nms,
    distance_aware_nms,
    weighted_box_fusion,
    apply_soft_nms_to_ultralytics,
    auto_tune_nms_params,
    get_nms_preset,
)
from .detect_utils import (
    analyze_overlap,
    split_wide_box,
    refine_detections,
    RefinementConfig,
)

from .cbam import CBAMWrapper

__all__ = [
    # NMS
    "soft_nms",
    "distance_aware_nms",
    "weighted_box_fusion",
    "apply_soft_nms_to_ultralytics",
    # Auto-tune
    "auto_tune_nms_params",
    "get_nms_preset",
    # Refinement
    "analyze_overlap",
    "split_wide_box",
    "refine_detections",
    "RefinementConfig",
    # CBAM
    "CBAMWrapper",
]
