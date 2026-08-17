"""Tests for analytics computation functions (pure functions, no Streamlit)."""

import pytest
from building_inspector.core.types import Detection
from building_inspector.services.analytics import (
    compute_class_counts,
    compute_avg_confidence,
    compute_confidence_stats,
    filter_detections_by_confidence,
    filter_intruder_detections,
)


def _make_det(cls_name: str, cls_id: int, conf: float) -> Detection:
    return Detection(class_name=cls_name, class_id=cls_id, confidence=conf, bbox=(0, 0, 10, 10))


class TestClassCounts:
    def test_empty(self) -> None:
        assert compute_class_counts([]) == {}

    def test_single_class(self) -> None:
        dets = [_make_det("裂缝", 0, 0.9), _make_det("裂缝", 0, 0.8)]
        assert compute_class_counts(dets) == {"裂缝": 2}

    def test_multiple_classes(self) -> None:
        dets = [
            _make_det("裂缝", 0, 0.9),
            _make_det("脱皮", 1, 0.7),
            _make_det("裂缝", 0, 0.5),
            _make_det("入侵人员", 3, 0.6),
        ]
        counts = compute_class_counts(dets)
        assert counts == {"裂缝": 2, "脱皮": 1, "入侵人员": 1}


class TestAvgConfidence:
    def test_empty(self) -> None:
        assert compute_avg_confidence([]) == 0.0

    def test_single(self) -> None:
        dets = [_make_det("裂缝", 0, 0.75)]
        assert compute_avg_confidence(dets) == pytest.approx(0.75)

    def test_multiple(self) -> None:
        dets = [_make_det("裂缝", 0, 0.5), _make_det("脱皮", 1, 0.9)]
        assert compute_avg_confidence(dets) == pytest.approx(0.7)


class TestConfidenceStats:
    def test_empty(self) -> None:
        stats = compute_confidence_stats([])
        assert stats == {"min": 0.0, "max": 0.0, "mean": 0.0, "median": 0.0}

    def test_nonempty(self) -> None:
        dets = [_make_det("a", 0, 0.3), _make_det("b", 1, 0.7), _make_det("c", 2, 0.9)]
        stats = compute_confidence_stats(dets)
        assert stats["min"] == pytest.approx(0.3)
        assert stats["max"] == pytest.approx(0.9)
        assert stats["mean"] == pytest.approx(0.63333, rel=1e-3)
        assert stats["median"] == pytest.approx(0.7)


class TestFilterDetections:
    def test_confidence_filter(self) -> None:
        dets = [
            _make_det("a", 0, 0.3),
            _make_det("b", 1, 0.7),
            _make_det("c", 2, 0.9),
        ]
        filtered = filter_detections_by_confidence(dets, 0.6)
        assert len(filtered) == 2
        assert all(d.confidence >= 0.6 for d in filtered)

    def test_intruder_filter(self) -> None:
        dets = [
            _make_det("裂缝", 0, 0.9),
            _make_det("醉酒行人", 2, 0.5),
            _make_det("入侵人员", 3, 0.3),
            _make_det("入侵人员", 3, 0.8),
        ]
        filtered = filter_intruder_detections(dets, min_confidence=0.4)
        assert len(filtered) == 2  # 醉酒行人(0.5) + 入侵人员(0.8)
        names = {d.class_name for d in filtered}
        assert names == {"醉酒行人", "入侵人员"}
