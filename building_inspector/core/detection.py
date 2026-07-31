"""Detection: YOLO inference and bounding-box annotation with CJK text support."""

from __future__ import annotations

import logging
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from building_inspector.core.types import Detection
from building_inspector.core.constants import CLASS_ID_TO_NAME, CLASS_ID_TO_COLOR_BGR, CJK_FONT_CANDIDATES

logger = logging.getLogger(__name__)

# Default color for unknown class IDs
_DEFAULT_COLOR_BGR = (0, 255, 0)  # Green

# ── CJK Font loading ──────────────────────────────────────────────────────────
_CJK_FONT: ImageFont.FreeTypeFont | None = None
_FONT_SIZE = 18


def _get_cjk_font() -> ImageFont.FreeTypeFont:
    """Load a CJK-capable font, with caching. Falls back to default on failure."""
    global _CJK_FONT
    if _CJK_FONT is not None:
        return _CJK_FONT
    for path in CJK_FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                _CJK_FONT = ImageFont.truetype(path, _FONT_SIZE)
                logger.info("Loaded CJK font for annotation: %s", path)
                return _CJK_FONT
            except Exception:
                continue
    logger.warning("No CJK font found; Chinese labels will render as empty boxes.")
    _CJK_FONT = ImageFont.load_default()
    return _CJK_FONT


def run_inference(
    model: object,
    image: np.ndarray,
    confidence: float = 0.5,
    iou: float = 0.45,
) -> list[Detection]:
    """Run YOLO inference on a single image.

    Args:
        model: Loaded YOLO model instance.
        image: Input image as a BGR numpy array.
        confidence: Detection confidence threshold.
        iou: NMS IOU threshold.

    Returns:
        List of ``Detection`` objects (empty if model is None or nothing found).

    Raises:
        Does not raise — catches and logs all exceptions, returns empty list.
    """
    if model is None:
        return []

    try:
        results = model(image, conf=confidence, iou=iou, verbose=False)
    except Exception:
        logger.exception("YOLO inference failed.")
        return []

    detections: list[Detection] = []
    boxes = results[0].boxes
    if boxes is None:
        return detections

    for box in boxes:
        class_id = int(box.cls.item())
        class_name = CLASS_ID_TO_NAME.get(class_id, str(class_id))
        detections.append(
            Detection(
                class_name=class_name,
                class_id=class_id,
                confidence=float(box.conf.item()),
                bbox=tuple(int(v) for v in box.xyxy[0]),
            )
        )

    return detections


def annotate_image(
    image: np.ndarray,
    detections: list[Detection],
    thickness: int = 2,
) -> np.ndarray:
    """Draw bounding boxes and CJK labels on a copy of the image.

    Uses PIL/Pillow for CJK-capable text rendering.
    OpenCV Hershey fonts do not support Chinese characters.

    Args:
        image: Input BGR image (not modified).
        detections: List of detections to draw.
        thickness: Line thickness for bounding boxes.

    Returns:
        Annotated BGR image (new copy).
    """
    output = image.copy()
    if not detections:
        return output

    # Convert BGR → RGB for PIL
    rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)
    font = _get_cjk_font()

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        color_bgr = CLASS_ID_TO_COLOR_BGR.get(det.class_id, _DEFAULT_COLOR_BGR)
        # PIL uses RGB
        color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])

        # Draw bounding box with OpenCV (simpler for rectangles)
        cv2.rectangle(output, (x1, y1), (x2, y2), color_bgr, thickness)

        # Draw label with PIL for CJK support
        label = f"{det.class_name} {det.confidence:.2f}"
        bbox = draw.textbbox((0, 0), label, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

        label_y = max(0, y1 - text_h - 8)

        # Fill label background on PIL image
        draw.rectangle(
            [(x1, label_y), (x1 + text_w + 6, y1)],
            fill=color_rgb,
        )
        # Draw white text
        draw.text((x1 + 3, label_y), label, fill=(255, 255, 255), font=font)

    # Convert PIL RGB back to BGR numpy
    result_rgb = np.array(pil_img)
    result_bgr = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)

    # Copy OpenCV-drawn boxes (on `output`) onto the PIL-annotated result
    # Since boxes are drawn on `output` and labels on PIL, we merge:
    # Just use PIL result (boxes on output are already drawn before PIL conversion)
    # Actually we drew on output BEFORE converting to PIL, so we need to redraw
    # Simplest approach: draw everything with PIL
    output2 = image.copy()
    rgb2 = cv2.cvtColor(output2, cv2.COLOR_BGR2RGB)
    pil_img2 = Image.fromarray(rgb2)
    draw2 = ImageDraw.Draw(pil_img2)

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        color_bgr = CLASS_ID_TO_COLOR_BGR.get(det.class_id, _DEFAULT_COLOR_BGR)
        color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])

        # Box
        draw2.rectangle([(x1, y1), (x2, y2)], outline=color_rgb, width=thickness)

        # Label
        label = f"{det.class_name} {det.confidence:.2f}"
        bbox = draw2.textbbox((0, 0), label, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        label_y = max(0, y1 - text_h - 8)

        draw2.rectangle(
            [(x1, label_y), (x1 + text_w + 6, y1)],
            fill=color_rgb,
        )
        draw2.text((x1 + 3, label_y), label, fill=(255, 255, 255), font=font)

    result = cv2.cvtColor(np.array(pil_img2), cv2.COLOR_RGB2BGR)
    return result


# Legacy-compatible aliases (for gradual migration)
detect = run_inference
draw_boxes = annotate_image
