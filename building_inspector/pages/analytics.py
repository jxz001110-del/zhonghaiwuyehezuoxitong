"""Detection Analytics — comprehensive insights into trends and distributions."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st

from building_inspector.config.settings import AppConfig
from building_inspector.services.demo_data import DemoDataProvider
from building_inspector.ui.charts import (
    line_chart,
    donut_chart,
    confidence_histogram,
    horizontal_bar_chart,
    render_chart,
)
from building_inspector.ui.components import page_header


def render_analytics(
    config: AppConfig,
    model_loaded: bool,
    demo: DemoDataProvider,
) -> None:
    """Render the Analytics page with interactive charts.

    Args:
        config: Validated application configuration.
        model_loaded: Whether the YOLO model is active.
        demo: Demo data provider.
    """
    page_header("📊", "Detection Analytics",
                "Comprehensive insights into detection trends, distributions, and building health")

    # ── Filters ──
    ac1, ac2, _ = st.columns([2, 2, 3])
    with ac1:
        date_range = st.selectbox(
            "Period", ["Last 7 Days", "Last 30 Days", "Last 90 Days", "All Time"], index=1,
        )
    with ac2:
        class_filter = st.multiselect(
            "Class Filter", ["裂缝", "脱皮", "醉酒行人", "入侵人员"],
            default=["裂缝", "脱皮", "醉酒行人", "入侵人员"],
        )

    days_map = {"Last 7 Days": 7, "Last 30 Days": 30, "Last 90 Days": 90, "All Time": 365}
    n_days = days_map[date_range]

    # Regenerate trend data for the selected range
    from building_inspector.services.demo_data import generate_trend_data
    trend_df = generate_trend_data(n_days).tail(n_days)

    st.markdown("---")

    # ── Row 1: Line chart + Donut ──
    r1c1, r1c2 = st.columns([3, 2])
    with r1c1:
        st.markdown('<h3 style="margin-bottom:0.25rem;">📈 Detection Trends Over Time</h3>', unsafe_allow_html=True)
        fig_line = line_chart(trend_df)
        render_chart(fig_line)

    with r1c2:
        st.markdown('<h3 style="margin-bottom:0.25rem;">🍩 Class Distribution</h3>', unsafe_allow_html=True)
        class_dist = demo.class_distribution
        filtered_dist = {k: v for k, v in class_dist.items() if k in class_filter} or class_dist
        fig_donut = donut_chart(filtered_dist)
        render_chart(fig_donut)

    st.markdown("---")

    # ── Row 2: Confidence histogram + Top locations ──
    r2c1, r2c2 = st.columns([1, 1])
    with r2c1:
        st.markdown('<h3 style="margin-bottom:0.25rem;">📊 Confidence Score Distribution</h3>', unsafe_allow_html=True)
        fig_hist = confidence_histogram(demo.confidence_samples, class_filter=class_filter)
        render_chart(fig_hist)

    with r2c2:
        st.markdown('<h3 style="margin-bottom:0.25rem;">🏢 Top Locations — Damage Counts</h3>', unsafe_allow_html=True)
        loc_df = demo.location_data
        loc_melted = loc_df.melt(id_vars="location", var_name="Class", value_name="Count")
        if class_filter:
            loc_melted = loc_melted[loc_melted["Class"].isin(class_filter)]
        fig_bar = horizontal_bar_chart(loc_melted)
        render_chart(fig_bar)

    st.markdown("---")

    # ── Summary Stats ──
    st.markdown('<h3 style="margin-bottom:0.5rem;">📋 Summary Statistics</h3>', unsafe_allow_html=True)
    total_demo = sum(class_dist.values())
    avg_conf = demo.confidence_samples["confidence"].mean()
    high_conf_count = int((demo.confidence_samples["confidence"] > 0.8).sum())

    sc = st.columns(4)
    sc[0].metric("Total Detections (All Time)", str(total_demo), delta="+8% vs prev period")
    sc[1].metric("Mean Confidence", f"{avg_conf:.1%}", delta="+1.5%")
    sc[2].metric("Buildings Affected", "6/6", delta="100% coverage")
    sc[3].metric("High-Confidence (>80%)", str(high_conf_count),
                 delta=f"{high_conf_count / total_demo:.0%} of total")
