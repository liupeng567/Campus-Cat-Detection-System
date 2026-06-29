"""
GUI.py - Cat Detection Web Interface (v2, modular entry point)
==============================================================
Thin entry point that delegates to the web/ package.

Previous version (v1): 1396-line monolithic file containing
backend logic, frontend HTML/CSS/JS, and CBAMWrapper inline.

Current version (v2): Delegates to modular web/ package:
  - web/app.py       : Flask app factory
  - web/config.py    : Centralized configuration
  - web/routes.py    : HTTP route handlers
  - web/detection.py : Detection pipeline
  - web/drawing.py   : Image annotation utilities
  - web/static/      : Frontend assets (gui.css, gui.js)
  - web/templates/   : HTML templates

Usage:
    python GUI.py                  # Start on port 5000
    python GUI.py --port 8080      # Custom port
    python GUI.py --model models/best.pt  # Custom model
    python GUI.py --debug          # Flask debug mode
"""

import sys
import logging
from pathlib import Path

# ── Step 1: Register CBAMWrapper BEFORE any model loading ──────
# This must happen at module level so ultralytics can deserialize
# models that reference the CBAM module.

import torch
import torch.nn as nn

class CBAMWrapper(nn.Module):
    """
    Explicit CBAM wrapper for YOLOv8 model loading.

    Provides clear diagnostics for CBAM initialization, replacing
    the opaque lazy-initialization pattern.

    Args:
        reduction: CBAM channel reduction ratio (default 16).
        use_cbam: If True, initialize CBAM on first forward.
    """
    def __init__(self, reduction: int = 16, use_cbam: bool = True):
        super().__init__()
        self.reduction = reduction
        self.use_cbam = use_cbam
        self.cbam = None
        self._initialized = False

        if use_cbam:
            self._ultralytics_cbam = self._try_import_cbam()
        else:
            self._ultralytics_cbam = None
            logging.info("[CBAMWrapper] Pass-through mode (use_cbam=False)")

    @staticmethod
    def _try_import_cbam():
        try:
            from ultralytics.nn.modules.conv import CBAM as UltralyticsCBAM
            logging.info("[CBAMWrapper] Found CBAM in ultralytics.nn.modules.conv")
            return UltralyticsCBAM
        except ImportError:
            logging.warning(
                "[CBAMWrapper] CBAM not found in ultralytics. "
                "Install ultralytics >= 8.0.0 for CBAM support."
            )
            return None

    def _initialize_cbam(self, in_channels: int, device):
        if self._initialized:
            return
        if not self.use_cbam:
            self._initialized = True
            return
        if self._ultralytics_cbam is None:
            raise ImportError(
                "CBAM not available. Install ultralytics >= 8.0.0."
            )
        logging.info(
            "[CBAMWrapper] Initializing: in_channels=%d, reduction=%d, device=%s",
            in_channels, self.reduction, device,
        )
        self.cbam = self._ultralytics_cbam(in_channels, self.reduction)
        self.cbam.to(device)
        self._initialized = True
        param_count = sum(p.numel() for p in self.cbam.parameters())
        logging.info("[CBAMWrapper] Initialized: %d parameters on %s",
                     param_count, device)

    def forward(self, x):
        if not self._initialized:
            self._initialize_cbam(x.size(1), x.device)
        if self.cbam is None:
            return x
        return self.cbam(x)


# Register with ultralytics so model loading can deserialize CBAM layers
import ultralytics.nn.tasks as tasks_module
tasks_module.CBAM = CBAMWrapper
tasks_module.__dict__["CBAM"] = CBAMWrapper
globals()["CBAM"] = CBAMWrapper

# ── Step 2: Delegate to web package ────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args():
    import argparse
    parser = argparse.ArgumentParser(
        description="Cat Detection Web GUI (v2 - modular)"
    )
    parser.add_argument(
        "--port", type=int, default=5000,
        help="Server port (default: 5000)"
    )
    parser.add_argument(
        "--host", type=str, default="0.0.0.0",
        help="Server host (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Path to trained model (default: models/best.pt)"
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Enable Flask debug mode"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Lazy import to avoid circular deps and allow CBAM registration to complete
    from web.app import create_app

    app, get_model = create_app(model_path=args.model)

    # Pre-load model
    try:
        logging.basicConfig(level=logging.INFO)
        model = get_model(args.model)
        device = next(model.model.parameters()).device
        logging.info(f"[GUI] Model loaded on: {device}")
    except Exception as e:
        logging.warning(f"[GUI] {e}")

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
    main()
