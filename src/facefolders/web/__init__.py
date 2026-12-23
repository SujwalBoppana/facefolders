"""Browser front end and privacy-first API. Install with ``pip install "facefolders[web]"``."""

from .app import Limits, create_app

__all__ = ["Limits", "create_app"]
