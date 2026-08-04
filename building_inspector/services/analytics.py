"""纯函数分析计算模块。

所有函数均为纯函数（无副作用），接收数据输入 → 返回计算结果。
无需 Streamlit 或模型依赖，可直接单元测试。

核心函数:
  compute_class_counts()        —— 按类别统计检测数量
  compute_avg_confidence()      —— 计算平均置信度
  compute_confidence_stats()    —— 置信度四指标统计（min/max/mean/median）
  build_detection_dataframe()   —— 将 Detection 列表转为展示用 DataFrame
  filter_detections_by_confidence() —— 按置信度阈值过滤
  filter_intruder_detections()  —— 过滤入侵相关检测（醉酒行人+入侵人员）
  add_polynomial_trendline()    —— 多项式趋势线拟合
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from building_inspector.core.types import Detection


def compute_class_counts(detections: list[Detection]) -> dict[str, int]:
    """Count detections per class.

    Args:
        detections: List of detection results.

    Returns:
        Dict mapping class_name → count.
    """
    return dict(Counter(d.class_name for d in detections))


def compute_avg_confidence(detections: list[Detection]) -> float:
    """Compute the mean confidence score across all detections.

    Args:
        detections: List of detections.

    Returns:
        Mean confidence in [0, 1], or 0.0 if the list is empty.
    """
    if not detections:
        return 0.0
    return sum(d.confidence for d in detections) / len(detections)


def compute_confidence_stats(
    detections: list[Detection],
) -> dict[str, float]:
    """Compute confidence statistics (min, max, mean, median).

    Args:
        detections: List of detections.

    Returns:
        Dict with keys 'min', 'max', 'mean', 'median'.
    """
    if not detections:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "median": 0.0}
    confs = sorted(d.confidence for d in detections)
    n = len(confs)
    median = confs[n // 2] if n % 2 == 1 else (confs[n // 2 - 1] + confs[n // 2]) / 2
    return {
        "min": confs[0],
        "max": confs[-1],
        "mean": sum(confs) / n,
        "median": median,
    }


def build_detection_dataframe(
    detections: list[Detection],
) -> pd.DataFrame:
    """Convert a list of Detection objects into a display-friendly DataFrame.

    Args:
        detections: List of detections.

    Returns:
        DataFrame with columns: #, Class, Confidence, BBox.
    """
    rows = []
    for i, d in enumerate(detections):
        rows.append({
            "#": i + 1,
            "Class": d.class_name,
            "Confidence": f"{d.confidence:.2%}",
            "BBox": f"({d.bbox[0]},{d.bbox[1]},{d.bbox[2]},{d.bbox[3]})",
        })
    return pd.DataFrame(rows)


def filter_detections_by_confidence(
    detections: list[Detection], threshold: float
) -> list[Detection]:
    """Filter detections to only those above a confidence threshold."""
    return [d for d in detections if d.confidence >= threshold]


def filter_intruder_detections(
    detections: list[Detection],
    min_confidence: float = 0.4,
    intruder_classes: tuple[str, ...] = ("醉酒行人", "入侵人员"),
) -> list[Detection]:
    """Filter detections to only intrusion-relevant classes above confidence threshold."""
    return [
        d
        for d in detections
        if d.class_name in intruder_classes and d.confidence >= min_confidence
    ]


def add_polynomial_trendline(
    df: pd.DataFrame, x_col: str = "detections", degree: int = 2
) -> pd.Series:
    """Add a polynomial trendline to a numeric column.

    Args:
        df: DataFrame with the data.
        x_col: Column name for the y-values.
        degree: Polynomial degree for the fit.

    Returns:
        Series of trendline values with the same index as df.
    """
    if len(df) < 2:
        return pd.Series([0.0] * len(df), index=df.index)
    z = np.polyfit(range(len(df)), df[x_col].values, degree)
    p = np.poly1d(z)
    return pd.Series(p(range(len(df))), index=df.index, name="trend")
