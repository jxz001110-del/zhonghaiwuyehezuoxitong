"""Core domain types for Building Inspector."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class DetectionClass:
    """Immutable definition of a single detection category.

    Attributes:
        id: Integer class ID matching YOLO model output.
        name: Chinese display name.
        icon: Emoji icon for UI rendering.
        color_bgr: OpenCV BGR color tuple for bounding boxes.
        color_css: CSS hex color string for charts and badges.
    """

    id: int
    name: str
    icon: str
    color_bgr: tuple[int, int, int]
    color_css: str


@dataclass(frozen=True)
class Detection:
    """A single detection result from the YOLO model.

    Attributes:
        class_name: Human-readable class name (e.g. '裂缝').
        class_id: Integer class ID.
        confidence: Confidence score in [0, 1].
        bbox: Bounding box as (x1, y1, x2, y2) in pixel coordinates.
    """

    class_name: str
    class_id: int
    confidence: float
    bbox: tuple[int, int, int, int]


@dataclass
class DetectionResult:
    """Aggregate result of a detection run on one or more images.

    Attributes:
        detections: List of all individual detections.
        source: Identifying name (filename, camera ID, batch label).
        image_count: Number of source images processed.
        processing_time_ms: Total processing time in milliseconds.
    """

    detections: list[Detection] = field(default_factory=list)
    source: str = ""
    image_count: int = 0
    processing_time_ms: float = 0.0

    @property
    def total_count(self) -> int:
        return len(self.detections)

    @property
    def class_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for d in self.detections:
            counts[d.class_name] = counts.get(d.class_name, 0) + 1
        return counts


@dataclass(frozen=True)
class SeverityThresholds:
    """Thresholds for classifying inspection severity."""

    severe: int = 20
    moderate: int = 5
    # Above severe → '严重', above moderate → '一般', else → '良好'


@dataclass(frozen=True)
class ReportMetadata:
    """Metadata for a generated inspection report."""

    id: str
    filename: str
    date: str  # ISO-format datetime string
    location: str
    image_count: int
    damage_count: int
    severity: str  # '严重' | '一般' | '良好'
    size_kb: int
    inspector: str
