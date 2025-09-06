"""Utility helpers for the COVID-19 Analysis project.

Centralizes common logic for:
- Figure saving and non-blocking behavior
- Path handling and directory creation
- Simple file caching checks
- Plotly HTML/PNG exports with graceful fallbacks
"""

from __future__ import annotations

import os
import time
import logging
from typing import Optional

import matplotlib.pyplot as plt

try:
    import plotly.graph_objects as go
except Exception:  # pragma: no cover - optional at import time
    go = None

logger = logging.getLogger(__name__)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def make_path(directory: str, filename: str) -> str:
    ensure_dir(directory)
    return os.path.join(directory, filename)


def save_matplotlib(fig: plt.Figure, path: str, show: bool = False) -> None:
    """Save a matplotlib figure and optionally display it.

    Always closes the figure to prevent blocking and free memory.
    """
    fig.savefig(path, dpi=300, bbox_inches="tight")
    logger.info(f"Saved figure: {path}")
    if show:
        # Non-blocking display attempt; most importantly we close afterwards
        try:
            plt.show(block=False)
        except TypeError:
            # Older matplotlib may not accept block kwarg; ignore
            plt.show()
    plt.close(fig)


def save_plotly(fig, html_path: str, png_path: Optional[str] = None, show: bool = False) -> None:
    """Save a plotly figure to HTML and optionally PNG, with safe fallbacks.

    If kaleido is installed, a PNG export will be attempted; otherwise, skip PNG.
    """
    # HTML is always supported
    fig.write_html(html_path, include_plotlyjs="cdn")
    logger.info(f"Saved interactive HTML: {html_path}")

    if png_path:
        try:
            fig.write_image(png_path, scale=2)
            logger.info(f"Saved PNG via kaleido: {png_path}")
        except Exception as e:  # kaleido not installed or other error
            logger.warning(f"PNG export failed (install 'kaleido' to enable): {e}")

    if show:
        try:
            fig.show()
        except Exception:
            logger.debug("Plotly show suppressed.")


def is_fresh_file(path: str, max_age_days: int) -> bool:
    """Return True if file exists and is newer than max_age_days."""
    if not os.path.exists(path):
        return False
    age_seconds = time.time() - os.path.getmtime(path)
    return age_seconds <= max_age_days * 86400
