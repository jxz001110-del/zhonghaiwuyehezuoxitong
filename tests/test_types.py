"""Tests for core domain types."""

import pytest
from building_inspector.core.types import (
    Detection,
    DetectionClass,
    DetectionResult,
    SeverityThresholds,
)


class TestDetectionClass:
    def test_creation(self) -> None:
        dc = DetectionClass(
            id=0, name="裂缝", icon="🔴",
            color_bgr=(246, 130, 59), color_css="#3b82f6",
        )
        assert dc.id == 0
        assert dc.name == "裂缝"
        assert dc.icon == "🔴"
        assert dc.color_bgr == (246, 130, 59)
        assert dc.color_css == "#3b82f6"

    def test_immutable(self) -> None:
        dc = DetectionClass(0, "裂缝", "🔴", (0, 0, 0), "#000")
        with pytest.raises(Exception):
            dc.name = "other"  # type: ignore[misc]


class TestDetection:
    def test_creation(self) -> None:
        det = Detection(
            class_name="裂缝", class_id=0, confidence=0.95,
            bbox=(10, 20, 100, 200),
        )
        assert det.class_name == "裂缝"
        assert det.confidence == 0.95
        assert det.bbox == (10, 20, 100, 200)

    def test_immutable(self) -> None:
        det = Detection("裂缝", 0, 0.5, (0, 0, 0, 0))
        with pytest.raises(Exception):
            det.confidence = 0.9  # type: ignore[misc]


class TestDetectionResult:
    def test_empty(self) -> None:
        result = DetectionResult()
        assert result.total_count == 0
        assert result.class_counts == {}

    def test_with_detections(self) -> None:
        dets = [
            Detection("裂缝", 0, 0.9, (0, 0, 10, 10)),
            Detection("裂缝", 0, 0.8, (5, 5, 15, 15)),
            Detection("脱皮", 1, 0.7, (0, 0, 20, 20)),
        ]
        result = DetectionResult(detections=dets, source="test.jpg", image_count=1)
        assert result.total_count == 3
        assert result.class_counts == {"裂缝": 2, "脱皮": 1}


class TestSeverityThresholds:
    def test_defaults(self) -> None:
        s = SeverityThresholds()
        assert s.severe == 20
        assert s.moderate == 5
