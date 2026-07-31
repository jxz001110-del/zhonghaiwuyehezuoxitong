"""YOLO model loading with caching and resource management."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Module-level model reference (managed by Streamlit's @st.cache_resource in app.py)
_MODEL: Optional[object] = None


def load_model(model_path: str | Path, device: str = "cpu") -> Optional[object]:
    """Load a YOLO model from the given path.

    Args:
        model_path: Path to the .pt weights file.
        device: Device string ('cpu', 'cuda', or '0', '1', etc.).

    Returns:
        Loaded YOLO model instance, or None if the file does not exist.

    Raises:
        ImportError: If ultralytics is not installed.
    """
    from ultralytics import YOLO

    path = Path(model_path)
    if not path.exists():
        logger.warning("Model weights not found at %s. Running in demo mode.", path)
        return None

    model = YOLO(str(path))
    model.to(device)

    # Enable FP16 for CUDA (2x speed, 50% less VRAM)
    if device != "cpu":
        try:
            import torch
            if torch.cuda.is_available():
                model.model.half()
                logger.info("FP16 mode enabled for CUDA inference.")
        except Exception:
            logger.info("FP16 not supported on this device; using FP32.")

    # Warm-up inference to compile CUDA kernels
    try:
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        model(dummy, verbose=False)
        logger.info("Model warm-up complete.")
    except Exception:
        logger.warning("Model warm-up failed; first inference may be slower.")

    logger.info("Model loaded from %s on %s.", path, device)
    return model


def get_model() -> Optional[object]:
    """Return the globally loaded model, if any."""
    return _MODEL


def set_model(model: Optional[object]) -> None:
    """Set the global model reference."""
    global _MODEL
    _MODEL = model
