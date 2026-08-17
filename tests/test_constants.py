"""Tests for constants and severity classification."""

import pytest
from building_inspector.core.constants import (
    CLASS_DEFINITIONS,
    CLASS_ID_TO_NAME,
    CLASS_NAME_TO_ICON,
    classify_severity,
    severity_icon,
)


class TestClassDefinitions:
    def test_all_ids_have_names(self) -> None:
        for cid, dc in CLASS_DEFINITIONS.items():
            assert cid in CLASS_ID_TO_NAME
            assert CLASS_ID_TO_NAME[cid] == dc.name

    def test_all_names_have_icons(self) -> None:
        for dc in CLASS_DEFINITIONS.values():
            assert dc.name in CLASS_NAME_TO_ICON
            assert isinstance(CLASS_NAME_TO_ICON[dc.name], str)

    def test_no_duplicate_ids(self) -> None:
        ids = [dc.id for dc in CLASS_DEFINITIONS.values()]
        assert len(ids) == len(set(ids))

    def test_no_duplicate_names(self) -> None:
        names = [dc.name for dc in CLASS_DEFINITIONS.values()]
        assert len(names) == len(set(names))


class TestSeverityClassification:
    def test_severe(self) -> None:
        assert classify_severity(100) == "严重"
        assert classify_severity(21) == "严重"

    def test_moderate(self) -> None:
        assert classify_severity(20) == "一般"
        assert classify_severity(6) == "一般"

    def test_good(self) -> None:
        assert classify_severity(5) == "良好"
        assert classify_severity(0) == "良好"

    def test_negative(self) -> None:
        # Negative damage counts shouldn't happen but shouldn't crash
        assert classify_severity(-1) == "良好"


class TestSeverityIcon:
    def test_icons(self) -> None:
        assert severity_icon("严重") == "🔴"
        assert severity_icon("一般") == "🟡"
        assert severity_icon("良好") == "🟢"

    def test_unknown(self) -> None:
        assert severity_icon("bogus") == "⚪"
