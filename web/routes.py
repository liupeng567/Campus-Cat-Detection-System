"""
routes.py - Flask Route Handlers
=================================
All HTTP route handlers for the Cat Detection Web Application.
Each handler is a pure function that receives the Flask app context
and returns a response, making them independently testable.
"""

import logging
from pathlib import Path

import cv2
import numpy as np
from flask import request, jsonify

from .config import Config
from .detection import run_detection_pipeline
from .drawing import draw_detection_boxes, classify_detection_mode, save_comparison_image

logger = logging.getLogger(__name__)


def register_routes(app, get_model_func):
    """
    Register all routes on the Flask app.

    Args:
        app: Flask application instance
        get_model_func: Callable that returns the loaded YOLO model
    """

    @app.route("/")
    def index():
        """Main page with the detection interface."""
        test_images = []
        if Config.TEST_DATASET_DIR.exists():
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
                for p in sorted(Config.TEST_DATASET_DIR.glob(ext)):
                    test_images.append({
                        "name": p.name,
                        "path": str(p.relative_to(Config.PROJECT_ROOT)),
                    })
        from flask import render_template
        return render_template("index.html", test_images=test_images)

    @app.route("/detect", methods=["POST"])
    def detect():
        """Run detection on an uploaded image or test_dataset image."""
        try:
            model = get_model_func()

            # Parse parameters
            conf = float(request.form.get("confidence", Config.DEFAULT_CONF))
            conf = max(0.01, min(1.0, conf))

            iou = float(request.form.get("iou", Config.DEFAULT_IOU))
            iou = max(0.1, min(1.0, iou))

            use_soft_nms = request.form.get("soft_nms", "true").lower() == "true"
            use_distance_aware = request.form.get("distance_aware", "true").lower() == "true"
            use_tta = request.form.get("tta", "false").lower() == "true"
            use_refine = request.form.get("refine", "false").lower() == "true"

            # Read image
            if "image_file" in request.files and request.files["image_file"].filename:
                file = request.files["image_file"]
                image_bytes = file.read()
                image_np = cv2.imdecode(
                    np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR
                )
                image_name = file.filename
            elif "test_image" in request.form and request.form["test_image"]:
                image_path = Config.PROJECT_ROOT / request.form["test_image"]
                if not image_path.exists():
                    return jsonify({"error": f"Image not found: {image_path}"}), 404
                image_np = cv2.imread(str(image_path))
                image_name = image_path.name
            else:
                return jsonify({"error": "No image provided"}), 400

            if image_np is None:
                return jsonify({"error": "Failed to read image"}), 400

            # Run detection pipeline
            detections = run_detection_pipeline(
                model, image_np,
                conf=conf, iou=iou,
                use_soft_nms=use_soft_nms,
                use_distance_aware=use_distance_aware,
                use_tta=use_tta,
                use_refine=use_refine,
            )

            # Draw and analyze
            annotated, cat_count, details = draw_detection_boxes(
                image_np, detections, conf
            )
            mode_info = classify_detection_mode(cat_count, details)

            # Auto-save comparison image
            saved_path = save_comparison_image(image_np, annotated, image_name, cat_count)
            app.logger.info(f"Comparison saved: {saved_path}")

            # Convert to base64 for response
            original_b64 = _image_to_base64(image_np)
            annotated_b64 = _image_to_base64(annotated)

            return jsonify({
                "success": True,
                "image_name": image_name,
                "image_size": f"{image_np.shape[1]}×{image_np.shape[0]}",
                "original": original_b64,
                "annotated": annotated_b64,
                "cat_count": cat_count,
                "detection_mode": mode_info,
                "detections": details,
                "confidence_threshold": conf,
                "saved_path": saved_path,
                "pipeline": {
                    "soft_nms": use_soft_nms,
                    "distance_aware": use_distance_aware,
                    "tta": use_tta,
                    "refine": use_refine,
                },
            })

        except FileNotFoundError as e:
            return jsonify({"error": str(e)}), 404
        except Exception as e:
            app.logger.error(f"Detection error: {e}", exc_info=True)
            return jsonify({"error": f"Detection failed: {str(e)}"}), 500

    @app.route("/test_images")
    def list_test_images():
        """API endpoint to list available test images."""
        images = []
        if Config.TEST_DATASET_DIR.exists():
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
                for p in sorted(Config.TEST_DATASET_DIR.glob(ext)):
                    images.append({
                        "name": p.name,
                        "path": str(p.relative_to(Config.PROJECT_ROOT)),
                    })
        return jsonify({"images": images})

    @app.route("/model_info")
    def model_info():
        """API endpoint to get model status."""
        try:
            model = get_model_func()
            return jsonify({
                "model_loaded": True,
                "model_path": str(Config.DEFAULT_MODEL),
                "device": str(next(model.model.parameters()).device),
            })
        except FileNotFoundError:
            return jsonify({
                "model_loaded": False,
                "model_path": str(Config.DEFAULT_MODEL),
                "message": "No trained model found. Run train.py first.",
            })


def _image_to_base64(image, fmt: str = ".jpg") -> str:
    """Convert a BGR numpy image to base64-encoded string."""
    import io
    import base64
    from PIL import Image

    if image is None:
        return ""
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(image_rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")
