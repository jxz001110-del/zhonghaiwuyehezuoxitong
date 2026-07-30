"""Executive Dashboard — overview of system health and recent activity."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from building_inspector.config.settings import AppConfig
from building_inspector.core.constants import CLASS_NAME_TO_CSS_COLOR
from building_inspector.services.analytics import compute_class_counts
from building_inspector.services.demo_data import DemoDataProvider
from building_inspector.ui.charts import (
    area_chart,
    donut_chart,
    render_chart,
)
from building_inspector.ui.components import (
    empty_state,
    page_header,
    severity_badge,
)


def render_dashboard(
    config: AppConfig,
    model_loaded: bool,
    demo: DemoDataProvider,
) -> None:
    """Render the Executive Dashboard page.

    Args:
        config: Validated application configuration.
        model_loaded: Whether the YOLO model is active.
        demo: Demo data provider for synthetic content.
    """
    page_header("🏠", "Executive Dashboard", "Real-time property inspection overview and system health")

    # ── Row 1: System Status Cards ──
    class_dist = demo.class_distribution
    total_detections = sum(class_dist.values())
    avg_conf = demo.confidence_samples["confidence"].mean()
    recent = demo.recent_inspections
    high_severity = sum(1 for r in recent if r["severity"] == "严重")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("🔍 Total Detections", str(total_detections), delta="+12 this week")
    c2.metric("📊 Avg Confidence", f"{avg_conf:.1%}", delta="+2.3%")
    c3.metric("📋 Recent Inspections", str(len(recent)), delta="Last 72h")
    c4.metric("⚠️ High Severity", str(high_severity),
              delta="-1 vs last week" if high_severity > 0 else "All clear")
    c5.metric("🤖 Model Status", "Active" if model_loaded else "Demo",
              delta="YOLO Ready" if model_loaded else "No weights")
    st.markdown("---")

    # ── Row 2: Charts ──
    chart_col1, chart_col2 = st.columns([3, 2])
    with chart_col1:
        st.markdown('<h3 style="margin-bottom:0.5rem;">📈 Detection Trend (Last 30 Days)</h3>', unsafe_allow_html=True)
        fig_trend = area_chart(demo.trend_data)
        render_chart(fig_trend, static=True)

    with chart_col2:
        st.markdown('<h3 style="margin-bottom:0.5rem;">🥧 Class Distribution</h3>', unsafe_allow_html=True)
        fig_donut = donut_chart(class_dist)
        render_chart(fig_donut, static=True)
    st.markdown("---")

    # ── Row 3: Quick Actions + Recent Table ──
    action_col, table_col = st.columns([1, 3])
    with action_col:
        st.markdown('<h3 style="margin-bottom:0.75rem;">⚡ Quick Actions</h3>', unsafe_allow_html=True)
        # Quick-action buttons redirect via session state key
        for label, target in [
            ("📷 New Single Inspection", "📷 Single Image"),
            ("📚 Start Batch Patrol", "📚 Batch Patrol"),
            ("🎥 Open Live Monitor", "🎥 Live Monitor"),
            ("📊 View Analytics", "📊 Analytics"),
            ("📁 Browse Report Archive", "📁 Report Archive"),
        ]:
            if st.button(label, use_container_width=True, key=f"qa_{target}"):
                st.session_state["_page"] = target
                st.rerun()

    with table_col:
        st.markdown('<h3 style="margin-bottom:0.5rem;">📋 Recent Inspections</h3>', unsafe_allow_html=True)
        df = pd.DataFrame(recent)
        df.columns = ["Time", "Location", "Inspector", "Damages", "Severity", "Images"]
        df["Severity"] = df["Severity"].apply(severity_badge)
        st.dataframe(df, use_container_width=True, hide_index=True, height=280)

    # ── Row 4: Bottom Stats ──
    st.markdown("---")
    fc = st.columns(4)
    fc[0].markdown('<p style="color:#64748b;font-size:0.75rem;">🏢 Buildings Monitored</p><p style="font-weight:700;font-size:1.2rem;">6</p>', unsafe_allow_html=True)
    fc[1].markdown('<p style="color:#64748b;font-size:0.75rem;">📸 Images Processed</p><p style="font-weight:700;font-size:1.2rem;">1,247</p>', unsafe_allow_html=True)
    fc[2].markdown('<p style="color:#64748b;font-size:0.75rem;">📄 Reports Generated</p><p style="font-weight:700;font-size:1.2rem;">25</p>', unsafe_allow_html=True)
    fc[3].markdown(f'<p style="color:#64748b;font-size:0.75rem;">⏱ System Uptime</p><p style="font-weight:700;font-size:1.2rem;">47 days</p>', unsafe_allow_html=True)
