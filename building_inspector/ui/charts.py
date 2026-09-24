"""Plotly 图表工厂函数。

所有图表遵循统一的深色主题（暗色背景，适配 Streamlit dark 主题），
通过参数化设计让各页面直接调用，无需重复编写图表配置样板代码。

基础配置:
  PLOTLY_BASE_LAYOUT  —— 全局布局模板（暗色主题、网格线、字体等）
  CHART_DISPLAY_CONFIG —— 显示配置（隐藏 Plotly 工具栏）
  make_layout()        —— 创建定制布局的辅助函数

图表类型:
  area_chart()             —— 面积图（检测趋势）
  line_chart()             —— 折线图（带多项式趋势线）
  donut_chart()            —— 环形图（类别分布）
  confidence_histogram()   —— 直方图（置信度分布）
  horizontal_bar_chart()   —— 水平堆叠条形图（位置排行）
  confidence_bar_chart()   —— 信心度条形图（单次检测明细）
  render_chart()           —— 统一的图表渲染入口
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from building_inspector.core.constants import CLASS_NAME_TO_CSS_COLOR, CHART_HEIGHTS

# ── Shared Layout Template ─────────────────────────────────────────────────────
PLOTLY_BASE_LAYOUT: dict = dict(
    template="plotly_white",
    paper_bgcolor="rgba(255,255,255,0)",
    plot_bgcolor="rgba(255,255,255,0)",
    font=dict(color="#4b5563", size=12),
    margin=dict(l=10, r=10, t=40, b=10),
    hovermode="x unified",
    legend=dict(orientation="h", y=1.15, x=0, font=dict(size=11)),
    xaxis=dict(showgrid=True, gridcolor="#e5e7eb", zeroline=False),
    yaxis=dict(showgrid=True, gridcolor="#e5e7eb", zeroline=False),
)

CHART_DISPLAY_CONFIG: dict = {"displayModeBar": False}


def make_layout(
    height: int = 380,
    **overrides,
) -> dict:
    """Create a Plotly layout dict with default dark theme + chart height.

    Args:
        height: Chart height in pixels.
        **overrides: Additional layout keys to override defaults.

    Returns:
        Merged layout dict.
    """
    layout = {**PLOTLY_BASE_LAYOUT, "height": height}
    layout.update(overrides)
    return layout


def area_chart(
    df: pd.DataFrame,
    x: str = "date",
    y: str = "detections",
    height: int | None = None,
) -> go.Figure:
    """Area chart for detection trend over time.

    Args:
        df: DataFrame with date and detection count columns.
        x: Column name for x-axis (dates).
        y: Column name for y-axis (counts).
        height: Chart height (defaults to CHART_HEIGHTS['trend']).

    Returns:
        Plotly Figure.
    """
    if height is None:
        height = CHART_HEIGHTS["trend"]
    fig = px.area(
        df, x=x, y=y,
        labels={x: "日期", y: "检测数"},
        color_discrete_sequence=["#3b82f6"],
    )
    fig.update_traces(fill="tozeroy", line=dict(width=2.5), fillcolor="rgba(59,130,246,0.15)")
    fig.update_layout(**make_layout(height=height))
    fig.update_xaxes(title=None)
    fig.update_yaxes(title="检测数")
    return fig


def line_chart(
    df: pd.DataFrame,
    x: str = "date",
    y: str = "detections",
    height: int | None = None,
) -> go.Figure:
    """Line chart with markers and polynomial trendline.

    Args:
        df: DataFrame with date and detection count columns.
        x: Column name for x-axis.
        y: Column name for y-axis.
        height: Chart height (defaults to CHART_HEIGHTS['line']).

    Returns:
        Plotly Figure.
    """
    if height is None:
        height = CHART_HEIGHTS["line"]

    fig = px.line(
        df, x=x, y=y,
        labels={x: "日期", y: "检测数"},
        color_discrete_sequence=["#3b82f6"],
    )
    fig.update_traces(
        line=dict(width=3),
        mode="lines+markers",
        marker=dict(size=5, color="#3b82f6"),
        hovertemplate="%{y} detections<extra></extra>",
    )

    # Polynomial trendline
    import numpy as np
    z = np.polyfit(range(len(df)), df[y].values, 2)
    p = np.poly1d(z)
    trend_vals = p(range(len(df)))
    fig.add_scatter(
        x=df[x], y=trend_vals, mode="lines",
        line=dict(dash="dash", width=2, color="#f59e0b"),
        name="趋势",
        hovertemplate="趋势<extra></extra>",
    )

    fig.update_layout(**make_layout(height=height))
    fig.update_xaxes(title=None)
    fig.update_yaxes(title="检测数")
    return fig


def donut_chart(
    class_counts: dict[str, int],
    height: int | None = None,
    hole: float = 0.55,
) -> go.Figure:
    """Donut chart for class distribution.

    Args:
        class_counts: Dict mapping class_name → count.
        height: Chart height (defaults to CHART_HEIGHTS['donut']).
        hole: Inner hole size ratio (0-1).

    Returns:
        Plotly Figure.
    """
    if height is None:
        height = CHART_HEIGHTS["donut"]

    names = list(class_counts.keys())
    values = list(class_counts.values())
    colors = [CLASS_NAME_TO_CSS_COLOR.get(n, "#6b7280") for n in names]
    total = sum(values)

    fig = go.Figure(go.Pie(
        labels=names, values=values,
        hole=hole,
        marker=dict(colors=colors, line=dict(color="#ffffff", width=2)),
        textinfo="label+percent", textfont=dict(size=12),
        sort=False,
    ))
    layout = make_layout(height=height)
    layout["showlegend"] = True
    layout["legend"] = dict(y=0.5)
    fig.update_layout(**layout)
    fig.add_annotation(
        text=f"<b>{total}</b><br><span style='font-size:11px;color:#94a3b8'>合计</span>",
        x=0.5, y=0.5, showarrow=False, font=dict(size=22, color="#1f2937"),
    )
    return fig


def confidence_histogram(
    df: pd.DataFrame,
    class_filter: Optional[list[str]] = None,
    height: int | None = None,
) -> go.Figure:
    """Confidence score distribution histogram, colored by class.

    Args:
        df: DataFrame with 'confidence' and 'class' columns.
        class_filter: Optional list of class names to include.
        height: Chart height.

    Returns:
        Plotly Figure.
    """
    if height is None:
        height = CHART_HEIGHTS["histogram"]

    data = df[df["class"].isin(class_filter)] if class_filter else df
    fig = px.histogram(
        data, x="confidence", color="class", nbins=30,
        color_discrete_map=CLASS_NAME_TO_CSS_COLOR,
        labels={"confidence": "置信度", "class": "类别"},
        opacity=0.75, barmode="overlay",
    )
    fig.update_traces(marker=dict(line=dict(width=0)))
    fig.update_layout(**make_layout(height=height), bargap=0.02)
    fig.update_xaxes(title="Confidence", tickformat=".0%")
    fig.update_yaxes(title="数量")
    return fig


def horizontal_bar_chart(
    df: pd.DataFrame,
    x: str = "Count",
    y: str = "location",
    color: str = "Class",
    height: int | None = None,
) -> go.Figure:
    """Horizontal stacked bar chart (e.g., per-location damage counts).

    Args:
        df: Long-format DataFrame.
        x: Column for bar length.
        y: Column for bar labels.
        color: Column for color grouping.
        height: Chart height.

    Returns:
        Plotly Figure.
    """
    if height is None:
        height = CHART_HEIGHTS["bar"]

    fig = px.bar(
        df, x=x, y=y, color=color,
        orientation="h",
        color_discrete_map=CLASS_NAME_TO_CSS_COLOR,
        labels={y: "", x: "损伤数"},
    )
    fig.update_layout(
        **make_layout(
            height=height,
            yaxis=dict(categoryorder="total ascending", showgrid=False),
        ),
        bargap=0.3,
    )
    fig.update_xaxes(title="损伤数量")
    return fig


def confidence_bar_chart(
    detections_df: pd.DataFrame,
    height: int | None = None,
) -> go.Figure:
    """Per-detection confidence bar chart (green-yellow-orange color scale).

    Args:
        detections_df: DataFrame with 'Detection' and 'Confidence' columns.
        height: Chart height.

    Returns:
        Plotly Figure.
    """
    if height is None:
        height = CHART_HEIGHTS["confidence"]

    # Detect column names: caller may use "Detection"/"Confidence" (English)
    # or "检测项"/"置信度" (Chinese).  Normalise to the Chinese convention
    # that plotly labels expect.
    x_col = "检测项" if "检测项" in detections_df.columns else "Detection"
    y_col = "置信度" if "置信度" in detections_df.columns else "Confidence"
    fig = px.bar(
        detections_df, x=x_col, y=y_col, color=y_col,
        color_continuous_scale=["#f97316", "#eab308", "#22c55e"],
        range_color=[0, 1],
    )
    fig.update_layout(
        **make_layout(height=height),
        showlegend=False,
        coloraxis_showscale=False,
    )
    fig.update_xaxes(title=None)
    fig.update_yaxes(title="Confidence", range=[0, 1], tickformat=".0%")
    return fig


def render_chart(
    fig: go.Figure,
    use_container_width: bool = True,
    static: bool = False,
) -> None:
    """Render a Plotly chart with consistent styling and display mode.

    Args:
        fig: Plotly Figure to render.
        use_container_width: Whether to expand to container width.
        static: If True, disables interactive zoom/pan (reduces payload size).
    """
    import streamlit as st

    config = dict(CHART_DISPLAY_CONFIG)
    if static:
        config["staticPlot"] = True

    st.plotly_chart(fig, use_container_width=use_container_width, config=config)
