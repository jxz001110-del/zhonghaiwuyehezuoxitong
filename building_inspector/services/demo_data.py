"""演示数据生成器 —— 在无训练模型时用于展示系统功能。

设计要点:
  - 所有生成器使用固定随机种子，保证输出确定性（可重现）
  - 懒加载 + 缓存：DemoDataProvider 的属性首次访问时生成，后续返回缓存
  - 仅在模型文件缺失时使用（app.py 中通过 demo 变量注入各页面）

生成器函数:
  generate_trend_data()        —— 30天正弦波趋势数据
  generate_class_distribution() —— 4类损伤计数分布
  generate_confidence_samples() —— 基于正态分布的置信度样本（每类不同均值）
  generate_location_data()     —— 10个楼栋位置的分类型损伤计数
  generate_recent_inspections() —— 最近8条巡检日志
  generate_activity_feed()     —— 6条近期动态
  generate_report_entries()    —— 25条报告存档记录
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd


# ── 随机种子（固定值，保证演示数据每次相同）──
SEED_TREND = 42
SEED_CONFIDENCE = 42
SEED_LOCATION = 42
SEED_RECENT = 7
SEED_REPORTS = 99


def generate_trend_data(days: int = 30, seed_offset: int = 0) -> pd.DataFrame:
    """Generate daily detection counts with a sinusoidal trend."""
    rng = np.random.default_rng(SEED_TREND + seed_offset)
    dates = pd.date_range(end=datetime.now(), periods=days, freq="D")
    trend = 12 + 5 * np.sin(np.linspace(0, 3 * np.pi, days))
    counts = np.maximum(0, trend + rng.integers(-4, 7, size=days)).astype(int)
    return pd.DataFrame({"date": dates, "detections": counts})


def generate_class_distribution(seed_offset: int = 0) -> dict[str, int]:
    """Generate demo class distribution counts (optionally perturbed per project)."""
    base = {"钢筋外露": 96, "锈迹": 72, "裂缝": 147, "脱落": 83, "泛碱": 41, "层离": 28}
    if seed_offset == 0:
        return dict(base)
    # 按 seed_offset 确定性扰动，使不同项目显示不同分布（保持各值仍为正）
    offsets = {
        "钢筋外露": (seed_offset * 9) % 18,
        "锈迹": (seed_offset * 5) % 15,
        "裂缝": (seed_offset * 7) % 40,
        "脱落": (seed_offset * 11) % 25,
        "泛碱": (seed_offset * 3) % 12,
        "层离": (seed_offset * 2) % 8,
    }
    return {k: v + offsets[k] for k, v in base.items()}


def generate_confidence_samples(n: int = 200, seed_offset: int = 0) -> pd.DataFrame:
    """Generate demo confidence score samples for histogram."""
    rng = np.random.default_rng(SEED_CONFIDENCE + seed_offset)
    data: list[dict] = []
    class_configs = [
        ("钢筋外露", 0.80),
        ("锈迹", 0.66),
        ("裂缝", 0.78),
        ("脱落", 0.74),
        ("泛碱", 0.64),
        ("层离", 0.70),
    ]
    per_class = max(1, n // len(class_configs))
    for cls_name, base_conf in class_configs:
        confs = np.clip(rng.normal(base_conf, 0.12, per_class), 0.25, 0.99)
        for c in confs:
            data.append({"class": cls_name, "confidence": round(float(c), 3)})
    return pd.DataFrame(data)


def generate_location_data(seed_offset: int = 0) -> pd.DataFrame:
    """Generate demo top-10 building locations with damage counts."""
    locations = [
        "A栋-3层-走廊", "B栋-1层-大堂", "C栋-5层-外墙", "A栋-7层-天台",
        "D栋-2层-停车场", "B栋-4层-楼梯间", "E栋-1层-商铺", "C栋-2层-电梯间",
        "F栋-6层-设备层", "A栋-1层-入口",
    ]
    rng = np.random.default_rng(SEED_LOCATION + seed_offset)
    return pd.DataFrame({
        "location": locations,
        "钢筋外露": rng.integers(3, 22, 10),
        "锈迹": rng.integers(2, 18, 10),
        "裂缝": rng.integers(5, 30, 10),
        "脱落": rng.integers(3, 20, 10),
        "泛碱": rng.integers(1, 12, 10),
        "层离": rng.integers(0, 8, 10),
    })


def generate_recent_inspections(n: int = 8, seed_offset: int = 0) -> list[dict]:
    """Generate demo recent inspection log entries."""
    locs = ["A栋-3层-走廊", "B栋-1层-大堂", "C栋-5层-外墙", "D栋-停车场", "E栋-商铺", "F栋-设备层"]
    inspectors = ["张工", "李工", "王工", "赵工"]
    severities = ["良好", "一般", "严重", "一般", "良好", "严重", "一般", "良好"]
    rng = np.random.default_rng(SEED_RECENT + seed_offset)
    entries = []
    for i in range(n):
        ts = datetime.now() - timedelta(
            hours=int(rng.integers(1, 72)), minutes=int(rng.integers(0, 59))
        )
        entries.append({
            "time": ts.strftime("%m/%d %H:%M"),
            "location": locs[i % len(locs)],
            "inspector": inspectors[i % len(inspectors)],
            "total_damages": int(rng.integers(3, 45)),
            "severity": severities[i],
            "images": int(rng.integers(1, 8)),
        })
    return sorted(entries, key=lambda x: x["time"], reverse=True)


def generate_activity_feed(n: int = 6, seed_offset: int = 0) -> list[tuple[str, str, str]]:
    """Generate demo recent activity items. Returns [(action, target, ago), ...].

    可选 ``seed_offset`` 用于按项目播种，使不同项目显示不同的「X分钟前」时间。
    """
    actions = [
        ("完成巡检:", "A栋-3层-走廊"),
        ("生成报告:", "B栋-1层-大堂"),
        ("启动批量巡检:", "C栋外墙区域"),
        ("检测到入侵告警:", "D栋-停车场"),
        ("归档12份报告:", "上周巡检记录"),
        ("更新模型权重:", "裂缝检测v2.3"),
    ]
    base_minutes = [2, 15, 60, 120, 180, 300]
    result = []
    for i in range(min(n, len(actions))):
        action, target = actions[i]
        minutes = base_minutes[i] + (seed_offset * (i + 1)) % 50
        ago = f"{minutes // 60}小时前" if minutes >= 60 else f"{minutes}分钟前"
        result.append((action, target, ago))
    return result


def generate_report_entries(n: int = 25, seed_offset: int = 0) -> list[dict]:
    """Generate demo report archive entries."""
    locs = [
        "A栋-3层-走廊", "B栋-1层-大堂", "C栋-5层-外墙", "D栋-2层-停车场",
        "E栋-1层-商铺", "F栋-6层-设备层", "A栋-7层-天台", "B栋-4层-楼梯间",
    ]
    rng = np.random.default_rng(SEED_REPORTS + seed_offset)
    entries = []
    for i in range(n):
        days_ago = int(rng.integers(0, 60))
        ts = datetime.now() - timedelta(
            days=days_ago, hours=int(rng.integers(0, 23)), minutes=int(rng.integers(0, 59))
        )
        total_damages = int(rng.integers(2, 50))
        severity = "严重" if total_damages > 20 else "一般" if total_damages > 8 else "良好"
        entries.append({
            "id": f"RPT-{20260000 + i + 1}",
            "filename": f"report_{ts.strftime('%Y%m%d_%H%M%S')}.pdf",
            "date": ts.strftime("%Y-%m-%d %H:%M"),
            "location": locs[i % len(locs)],
            "images": int(rng.integers(1, 10)),
            "damages": total_damages,
            "severity": severity,
            "size_kb": int(rng.integers(120, 4500)),
            "inspector": "张工" if i % 3 == 0 else "李工" if i % 3 == 1 else "王工",
        })
    return sorted(entries, key=lambda x: x["date"], reverse=True)


class DemoDataProvider:
    """演示数据提供器 —— 懒加载 + 缓存。

    所有属性首次访问时计算，后续返回缓存值。
    单例由 Streamlit 的 @st.cache_resource 在 app.py 中管理。

    可选 ``seed`` 参数用于按项目播种：不同 seed 生成不同（但确定）的演示数据，
    使每个项目显示各自的演示数据。seed 会被转换为 int 偏移量叠加到各固定随机种子。

    Usage::

        provider = DemoDataProvider(seed="proj_12345678")
        trend = provider.trend_data          # pd.DataFrame
        class_dist = provider.class_distribution  # dict
        ...
    """

    def __init__(self, seed: str | None = None) -> None:
        self._seed = seed
        self._seed_offset = self._compute_seed_offset(seed)
        self._trend: pd.DataFrame | None = None
        self._class_dist: dict[str, int] | None = None
        self._confidence: pd.DataFrame | None = None
        self._locations: pd.DataFrame | None = None
        self._recent: list[dict] | None = None
        self._activity: list[tuple[str, str, str]] | None = None
        self._reports: list[dict] | None = None

    @staticmethod
    def _compute_seed_offset(seed: str | None) -> int:
        """将 seed 字符串转换为确定性 int 偏移量（0~999）。

        使用字符码求和而非 ``hash()``，避免 PYTHONHASHSEED 导致的跨进程不确定性。
        """
        if not seed:
            return 0
        return sum(ord(c) for c in seed) % 1000

    @property
    def trend_data(self) -> pd.DataFrame:
        if self._trend is None:
            self._trend = generate_trend_data(30, self._seed_offset)
        return self._trend

    @property
    def class_distribution(self) -> dict[str, int]:
        if self._class_dist is None:
            self._class_dist = generate_class_distribution(self._seed_offset)
        return self._class_dist

    @property
    def confidence_samples(self) -> pd.DataFrame:
        if self._confidence is None:
            self._confidence = generate_confidence_samples(200, self._seed_offset)
        return self._confidence

    @property
    def location_data(self) -> pd.DataFrame:
        if self._locations is None:
            self._locations = generate_location_data(self._seed_offset)
        return self._locations

    @property
    def recent_inspections(self) -> list[dict]:
        if self._recent is None:
            self._recent = generate_recent_inspections(8, self._seed_offset)
        return self._recent

    @property
    def activity_feed(self) -> list[tuple[str, str, str]]:
        if self._activity is None:
            self._activity = generate_activity_feed(6, self._seed_offset)
        return self._activity

    @property
    def report_entries(self) -> list[dict]:
        if self._reports is None:
            self._reports = generate_report_entries(25, self._seed_offset)
        return self._reports
