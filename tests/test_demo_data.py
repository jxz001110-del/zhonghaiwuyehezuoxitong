"""Tests for demo data generators (deterministic output)."""

from building_inspector.services.demo_data import (
    DemoDataProvider,
    generate_trend_data,
    generate_class_distribution,
    generate_confidence_samples,
    generate_location_data,
    generate_recent_inspections,
    generate_activity_feed,
    generate_report_entries,
)


class TestTrendData:
    def test_default_length(self) -> None:
        df = generate_trend_data()
        assert len(df) == 30
        assert list(df.columns) == ["date", "detections"]
        assert df["detections"].min() >= 0

    def test_custom_length(self) -> None:
        df = generate_trend_data(days=7)
        assert len(df) == 7

    def test_deterministic(self) -> None:
        df1 = generate_trend_data()
        df2 = generate_trend_data()
        assert df1["detections"].tolist() == df2["detections"].tolist()


class TestClassDistribution:
    def test_keys(self) -> None:
        dist = generate_class_distribution()
        assert set(dist.keys()) == {"裂缝", "脱皮", "醉酒行人", "入侵人员"}

    def test_all_positive(self) -> None:
        dist = generate_class_distribution()
        assert all(v > 0 for v in dist.values())


class TestConfidenceSamples:
    def test_default_length(self) -> None:
        df = generate_confidence_samples()
        assert len(df) == 200
        assert set(df.columns) == {"class", "confidence"}
        assert all(0 <= c <= 1 for c in df["confidence"])


class TestLocationData:
    def test_structure(self) -> None:
        df = generate_location_data()
        assert len(df) == 10
        assert "location" in df.columns


class TestRecentInspections:
    def test_length(self) -> None:
        entries = generate_recent_inspections()
        assert len(entries) == 8
        for e in entries:
            assert "time" in e
            assert "location" in e
            assert "severity" in e


class TestActivityFeed:
    def test_structure(self) -> None:
        feed = generate_activity_feed()
        assert len(feed) == 6
        for item in feed:
            assert len(item) == 3  # (action, target, ago)


class TestReportEntries:
    def test_length(self) -> None:
        entries = generate_report_entries()
        assert len(entries) == 25
        # Should be sorted newest first
        assert entries[0]["date"] >= entries[-1]["date"]


class TestDemoDataProvider:
    def test_lazy_singleton(self) -> None:
        p = DemoDataProvider()
        # All properties should work
        assert len(p.trend_data) == 30
        assert sum(p.class_distribution.values()) > 0
        assert len(p.confidence_samples) == 200
        assert len(p.location_data) == 10
        assert len(p.recent_inspections) == 8
        assert len(p.activity_feed) == 6
        assert len(p.report_entries) == 25
