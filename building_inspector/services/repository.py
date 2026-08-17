"""数据仓库抽象层 —— 定义数据访问接口（Protocol 类）。

使用 Python Protocol 实现依赖注入，页面依赖接口而非具体实现。
当前实现: DemoDataRepository（内存假数据）
未来扩展: DatabaseRepository (SQLite/PostgreSQL)、APIRepository 等

接口定义:
  AnalyticsRepository    —— 分析数据查询（趋势、分布、置信度、位置）
  InspectionRepository   —— 巡检记录查询（最近巡检、动态信息流）
  ReportRepository       —— 报告存档查询（搜索、删除）

注意: 当前阶段这些 Protocol 仅定义契约，实际页面直接使用 DemoDataProvider。
     未来接入真实数据库时，只需提供符合 Protocol 的实现即可无缝切换。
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
