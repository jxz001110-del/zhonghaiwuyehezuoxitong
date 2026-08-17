"""Tests for image utility functions."""

import numpy as np
from building_inspector.core.image_utils import (
    validate_image_bytes,
    decode_image_bytes,
    resize_if_needed,
)


class TestValidateImageBytes:
    def test_valid_jpeg(self) -> None:
        data = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01"  # JPEG magic
        assert validate_image_bytes(data, "test.jpg") is None

    def test_valid_png(self) -> None:
        data = b"\x89PNG\r\n\x1a\n\x00\x00\x00"  # PNG magic
        assert validate_image_bytes(data, "test.png") is None

    def test_invalid_magic(self) -> None:
        data = b"\x00\x00\x00\x00\x00"
        err = validate_image_bytes(data, "bad.bin")
        assert err is not None
        assert "不是可识别的图片格式" in err

    def test_too_large(self) -> None:
        # Create data larger than 10MB
        data = b"\xff\xd8\xff" + b"\x00" * (11 * 1024 * 1024)
        err = validate_image_bytes(data, "huge.jpg")
        assert err is not None
        assert "过大" in err or "上限" in err

    def test_too_small(self) -> None:
        err = validate_image_bytes(b"\xff", "tiny.jpg")
        assert err is not None
        assert "太小" in err or "不是有效图片" in err


class TestDecodeImageBytes:
    def test_valid_image(self) -> None:
        """Create a valid image in memory via OpenCV encode."""
        import cv2
        # Create a small valid image
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        img[2:8, 2:8] = [0, 0, 255]  # Red square in BGR
        success, encoded = cv2.imencode(".png", img)
        assert success
        decoded = decode_image_bytes(encoded.tobytes())
        assert decoded is not None
        assert decoded.shape == (10, 10, 3)

    def test_garbage_data(self) -> None:
        img = decode_image_bytes(b"not an image at all")
        assert img is None


class TestResizeIfNeeded:
    def test_small_image_unchanged(self) -> None:
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        resized, changed = resize_if_needed(img, max_dim=2048)
        assert not changed
        assert resized.shape == (100, 100, 3)

    def test_large_image_resized(self) -> None:
        img = np.zeros((3000, 4000, 3), dtype=np.uint8)
        resized, changed = resize_if_needed(img, max_dim=2048)
        assert changed
        assert max(resized.shape[:2]) <= 2048
        # Aspect ratio preserved
        assert abs(resized.shape[1] / resized.shape[0] - 4000 / 3000) < 0.05
