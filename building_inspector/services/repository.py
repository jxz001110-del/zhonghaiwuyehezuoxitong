"""Repository abstractions for data access.

Defines Protocol classes for dependency injection.
Current implementation: DemoDataRepository (in-memory fake data).
Future: DatabaseRepository (SQLite/PostgreSQL), APIRepository, etc.
"""

from __future__ import annotations

from typing import Protocol

import pandas as pd


class AnalyticsRepository(Protocol):
    """Interface for querying analytics data (trends, distributions, etc.)."""

    def get_trend_data(self, days: int = 30) -> pd.DataFrame:
        """Return daily detection counts for the past N days."""
        ...

    def get_class_distribution(self) -> dict[str, int]:
        """Return total counts per detection class."""
        ...

    def get_confidence_samples(self) -> pd.DataFrame:
        """Return confidence score data for histogram plotting."""
        ...

    def get_location_data(self) -> pd.DataFrame:
        """Return per-location damage counts for bar chart."""
        ...


class InspectionRepository(Protocol):
    """Interface for querying inspection records."""

    def get_recent_inspections(self, n: int = 8) -> list[dict]:
        """Return the N most recent inspection entries."""
        ...

    def get_activity_feed(self, n: int = 6) -> list[tuple[str, str, str]]:
        """Return recent activity items as (action, target, ago) tuples."""
        ...


class ReportRepository(Protocol):
    """Interface for querying and managing reports."""

    def get_report_entries(self, n: int = 25) -> list[dict]:
        """Return report metadata entries, newest first."""
        ...

    def search(self, query: str) -> list[dict]:
        """Search reports by location or ID."""
        ...

    def delete(self, report_id: str) -> bool:
        """Delete a report by ID. Returns True if successful."""
        ...
