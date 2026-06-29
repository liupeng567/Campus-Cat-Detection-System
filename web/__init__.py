"""
web/ - Cat Detection Web Application (v2, modularized)
======================================================
Split from the original monolithic GUI.py for maintainability.

Modules:
  config.py    - Application configuration
  drawing.py   - Detection box rendering and comparison image saving
  detection.py - Detection pipeline (inference + NMS + refinement)
  routes.py    - Flask route handlers
  app.py       - Flask application factory
"""

from .app import create_app

__all__ = ["create_app"]
