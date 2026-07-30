"""Image I/O utilities: decode, validate, resize, encode."""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

from building_inspector.core.constants import MAX_UPLOAD_SIZE_BYTES, MAX_IMAGE_DIMENSION

logger = logging.getLogger(__name__)

# Valid JPEG/PNG/BMP magic bytes
_VALID_MAGIC_BYTES = {
    b"\xff\xd8\xff": "JPEG",  # JPEG
    b"\x89PNG\r\n\x1a\n": "PNG",  # PNG
    b"BM": "BMP",  # BMP
}


def decode_image_bytes(data: bytes) -> Optional[np.ndarray]:
    """Decode raw image bytes into a BGR numpy array.

    Args:
        data: Raw image file bytes.

    Returns:
        BGR image as numpy array, or None if decoding fails.
    """
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        logger.warning("Failed to decode image: imdecode returned None.")
    return img


def validate_image_bytes(data: bytes, filename: str = "<unknown>") -> Optional[str]:
    """Validate uploaded image bytes.

    Checks file size and magic bytes.

    Args:
        data: Raw file bytes.
        filename: Display name for error messages.

    Returns:
        Error message string if validation fails, None if valid.
    """
    if len(data) > MAX_UPLOAD_SIZE_BYTES:
        return (
            f"File '{filename}' is too large "
            f"({len(data) / 1024 / 1024:.1f} MB). "
            f"Maximum: {MAX_UPLOAD_SIZE_BYTES / 1024 / 1024:.0f} MB."
        )

    if len(data) < 4:
        return f"File '{filename}' is too small to be a valid image."

    # Check magic bytes
    for magic, fmt_name in _VALID_MAGIC_BYTES.items():
        if data[: len(magic)] == magic:
            return None  # Valid format

    # Not a recognized format
    return f"File '{filename}' is not a recognized image format (JPEG/PNG/BMP)."


def resize_if_needed(
    image: np.ndarray, max_dim: int = MAX_IMAGE_DIMENSION
) -> tuple[np.ndarray, bool]:
    """Resize image if any dimension exceeds max_dim, preserving aspect ratio.

    Args:
        image: Input BGR image.
        max_dim: Maximum allowed dimension in pixels.

    Returns:
        Tuple of (resized_image, was_resized).
    """
    h, w = image.shape[:2]
    if max(h, w) <= max_dim:
        return image, False

    scale = max_dim / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    logger.info("Resized image from %dx%d to %dx%d.", w, h, new_w, new_h)
    return resized, True


def encode_image_bytes(image: np.ndarray, fmt: str = ".jpg") -> bytes:
    """Encode a numpy image to bytes (e.g., for download).

    Args:
        image: BGR numpy image.
        fmt: Image format extension ('.jpg', '.png').

    Returns:
        Encoded image bytes.
    """
    success, buf = cv2.imencode(fmt, image)
    if not success:
        raise ValueError(f"Failed to encode image as {fmt}")
    return buf.tobytes()
