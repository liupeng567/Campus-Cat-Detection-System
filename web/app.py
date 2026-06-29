"""
app.py - Flask Application Factory
====================================
Creates and configures the Flask application, registers routes,
and manages model lifecycle.

Usage:
    from web import create_app
    app = create_app()
    app.run(port=5000)
"""

import logging
import sys
import argparse
from pathlib import Path

import torch
from flask import Flask
from ultralytics import YOLO

from .config import Config
from .routes import register_routes


def create_app(model_path: str = None):
    """
    Application factory: create and configure the Flask app.

    Args:
        model_path: Path to the trained model weights.
            Defaults to Config.DEFAULT_MODEL.

    Returns:
        Tuple of (app, get_model_func) where get_model_func is a
        callable that lazy-loads and returns the YOLO model.
    """
    # Ensure directories exist
    Config.ensure_dirs()

    # Create Flask app
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.from_object(Config)

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    app.logger.setLevel(logging.INFO)

    # Model state
    _model = [None]
    _model_path_used = [None]

    def get_model(path=None):
        """Lazy-load the detection model with caching."""
        p = path or model_path or str(Config.DEFAULT_MODEL)

        if _model[0] is None or _model_path_used[0] != p:
            if not Path(p).exists():
                raise FileNotFoundError(
                    f"Model not found: {p}\n"
                    f"Please run train.py first, or place a .pt file in models/"
                )
            app.logger.info(f"[Model] Loading: {p}")
            _model[0] = YOLO(p)
            _model_path_used[0] = p
            app.logger.info(f"[Model] Loaded successfully")

        return _model[0]

    # Register routes (pass get_model as dependency)
    register_routes(app, get_model)

    return app, get_model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Cat Detection Web GUI (v2 - modular)"
    )
    parser.add_argument(
        "--port", type=int, default=Config.DEFAULT_PORT,
        help=f"Server port (default: {Config.DEFAULT_PORT})"
    )
    parser.add_argument(
        "--host", type=str, default=Config.DEFAULT_HOST,
        help=f"Server host (default: {Config.DEFAULT_HOST})"
    )
    parser.add_argument(
        "--model", type=str, default=str(Config.DEFAULT_MODEL),
        help="Path to trained model"
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Enable Flask debug mode"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    app, get_model = create_app(model_path=args.model)

    # Pre-load model
    try:
        print(f"[App] Loading model: {args.model}")
        model = get_model(args.model)
        device = next(model.model.parameters()).device
        print(f"[App] Model loaded on: {device}")
    except Exception as e:
        print(f"[App] WARNING: {e}")
        print("[App] The app will start, but detection won't work until a model is available.")

    local_url = f"http://127.0.0.1:{args.port}"

    print("=" * 60)
    print("  Cat Detection Web GUI v2 (modular)")
    print("=" * 60)
    print(f"  Open in browser: {local_url}")
    print(f"  Features: Soft-NMS | Distance-Aware | TTA | Refinement")
    print(f"  Press Ctrl+C to stop the server")
    print("=" * 60)

    import webbrowser
    webbrowser.open(local_url)

    app.run(
        host=args.host,
        port=args.port,
        debug=args.debug,
    )


if __name__ == "__main__":
    # Add project root to path for utils imports
    sys.path.insert(0, str(Config.PROJECT_ROOT))
    main()
