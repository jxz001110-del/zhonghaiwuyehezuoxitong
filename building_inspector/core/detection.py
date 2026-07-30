"""Detection: YOLO inference and bounding-box annotation."""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

from building_inspector.core.types import Detection
from building_inspector.core.constants import CLASS_ID_TO_NAME, CLASS_ID_TO_COLOR_BGR

logger = logging.getLogger(__name__)

# Default color for unknown class IDs
_DEFAULT_COLOR_BGR = (0, 255, 0)  # Green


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
    font_scale: float = 0.5,
    thickness: int = 2,
) -> np.ndarray:
    """Draw bounding boxes and labels on a copy of the image.

    Args:
        image: Input BGR image (not modified).
        detections: List of detections to draw.
        font_scale: OpenCV font scale for labels.
        thickness: Line thickness for boxes and text.

    Returns:
        Annotated BGR image (new copy).
    """
    output = image.copy()
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        color = CLASS_ID_TO_COLOR_BGR.get(det.class_id, _DEFAULT_COLOR_BGR)

        # Draw bounding box
        cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)

        # Draw label background + text
        label = f"{det.class_name} {det.confidence:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        label_y = max(0, y1 - text_h - 8)

        cv2.rectangle(
            output,
            (x1, label_y),
            (x1 + text_w + 6, y1),
            color,
            -1,  # filled
        )
        cv2.putText(
            output,
            label,
            (x1 + 3, max(text_h + 3, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
        )

    return output


# Legacy-compatible aliases (for gradual migration)
detect = run_inference
draw_boxes = annotate_image
