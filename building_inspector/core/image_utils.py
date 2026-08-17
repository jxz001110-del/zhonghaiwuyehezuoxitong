"""图像 I/O 工具 —— 编解码、格式校验、缩放、编码。

核心函数:
  decode_image_bytes()  —— 将原始字节解码为 BGR numpy 数组
  validate_image_bytes() —— 校验上传图片：文件大小 + 魔数检验
  resize_if_needed()     —— 超限图片等比缩放（保持长宽比）
  encode_image_bytes()   —— 将 numpy 图片编码为 JPEG/PNG 字节流

安全设计:
  - 魔数检验: 检查 JPEG (FF D8)、PNG (89 50 4E 47)、BMP (42 4D)
  - 文件大小上限: MAX_UPLOAD_SIZE_BYTES (10 MB)
  - 尺寸上限:    MAX_IMAGE_DIMENSION (2048px)，超限自动缩放
"""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

from building_inspector.core.constants import MAX_UPLOAD_SIZE_BYTES, MAX_IMAGE_DIMENSION

logger = logging.getLogger(__name__)

# Valid JPEG/PNG/BMP magic bytes
_VALID_MAGIC_BYTES = {
    b"\xff\xd8": "JPEG",  # JPEG (2-byte SOI marker)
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
            f"文件'{filename}'过大"
            f"（{len(data) / 1024 / 1024:.1f} MB），"
            f"上限为 {MAX_UPLOAD_SIZE_BYTES / 1024 / 1024:.0f} MB。"
        )

    if len(data) < 4:
        return f"文件'{filename}'太小，不是有效图片。"

    # Check magic bytes
    for magic, fmt_name in _VALID_MAGIC_BYTES.items():
        if data[: len(magic)] == magic:
            return None  # Valid format

    # Not a recognized format
    return f"文件'{filename}'不是可识别的图片格式（仅支持 JPEG/PNG/BMP）。"


def resize_if_needed(
    image: np.ndarray, max_dim: int = MAX_IMAGE_DIMENSION
) -> tuple[np.ndarray, bool]:
    """Resize image if any dimension exceeds max_dim, preserving aspect ratio.

    Args:
        image: Input BGR image.
        max_dim: Maximum allowed dimension in pixels.

    Returns:
        Tuple of (image, was_resized). Returns a COPY when no resize is needed
        to prevent accidental mutation of the caller's original.

    Raises:
        Does not raise for zero-dimension images; returns unchanged.
    """
    h, w = image.shape[:2]
    if h == 0 or w == 0:
        logger.warning("Image has zero dimension (%dx%d); returning unchanged.", h, w)
        return image, False

    if max(h, w) <= max_dim:
        return image.copy(), False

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
