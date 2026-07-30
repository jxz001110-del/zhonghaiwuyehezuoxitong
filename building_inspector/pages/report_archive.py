"""Report Archive — search, filter, and manage historical inspection reports."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import streamlit as st

from building_inspector.config.settings import AppConfig
from building_inspector.services.demo_data import DemoDataProvider
from building_inspector.ui.components import (
    empty_state,
    page_header,
    severity_badge,
    severity_display_color,
)


def render_report_archive(
    config: AppConfig,
    model_loaded: bool,
    demo: DemoDataProvider,
) -> None:
    """Render the Report Archive page with search, filter, and sort.

    Args:
        config: Validated application configuration.
        model_loaded: Whether the YOLO model is active.
        demo: Demo data provider.
    """
    page_header("📁", "Report Archive",
                "Search, filter, preview, and download all historical inspection reports")

    reports = demo.report_entries

    # ── Filters ──
    fc1, fc2, fc3, fc4 = st.columns([2, 2, 1.5, 2])
    with fc1:
        search_query = st.text_input("🔍 Search by location or ID", placeholder="e.g., A栋 or RPT-...")
    with fc2:
        severity_filter = st.multiselect("Severity", ["严重", "一般", "良好"],
                                         default=["严重", "一般", "良好"])
    with fc3:
        sort_by = st.selectbox("Sort by", [
            "Date (Newest)", "Date (Oldest)", "Damages (High)", "Damages (Low)",
            "Size (Large)", "Size (Small)",
        ])
    with fc4:
        date_range_filter = st.selectbox("Date Range", [
            "All Time", "Last 7 Days", "Last 30 Days", "This Month", "Last Month",
        ])

    # ── Apply filters ──
    filtered = list(reports)
    if search_query:
        q = search_query.lower()
        filtered = [e for e in filtered
                    if q in e["location"].lower() or q in e["id"].lower() or q in e["filename"].lower()]
    if severity_filter:
        filtered = [e for e in filtered if e["severity"] in severity_filter]

    # Date range
    now = datetime.now()
    if date_range_filter == "Last 7 Days":
        cutoff = now - timedelta(days=7)
        filtered = [e for e in filtered if datetime.strptime(e["date"], "%Y-%m-%d %H:%M") >= cutoff]
    elif date_range_filter == "Last 30 Days":
        cutoff = now - timedelta(days=30)
        filtered = [e for e in filtered if datetime.strptime(e["date"], "%Y-%m-%d %H:%M") >= cutoff]
    elif date_range_filter == "This Month":
        filtered = [e for e in filtered
                    if datetime.strptime(e["date"], "%Y-%m-%d %H:%M").month == now.month]
    elif date_range_filter == "Last Month":
        lm = now.replace(day=1) - timedelta(days=1)
        filtered = [e for e in filtered
                    if datetime.strptime(e["date"], "%Y-%m-%d %H:%M").month == lm.month]

    # Sort
    sort_key_map = {
        "Date (Newest)": ("date", True),
        "Date (Oldest)": ("date", False),
        "Damages (High)": ("damages", True),
        "Damages (Low)": ("damages", False),
        "Size (Large)": ("size_kb", True),
        "Size (Small)": ("size_kb", False),
    }
    key, reverse = sort_key_map.get(sort_by, ("date", True))
    filtered = sorted(filtered, key=lambda x: x[key], reverse=reverse)

    # ── Stats Bar ──
    st.markdown("---")
    sc = st.columns(3)
    sc[0].metric("Reports Found", str(len(filtered)), delta=f"{len(reports)} total archived")
    sc[1].metric("Total Size",
                 f"{sum(e['size_kb'] for e in filtered) / 1024:.1f} MB"
                 if sum(e['size_kb'] for e in filtered) > 1024
                 else f"{sum(e['size_kb'] for e in filtered):.0f} KB")
    sc[2].metric("Cumulative Damages", str(sum(e["damages"] for e in filtered)))

    # ── Batch Actions ──
    if filtered:
        bc1, bc2, _ = st.columns([2, 1, 4])
        with bc1:
            if st.button("📥 Download All Filtered (Simulated)", use_container_width=True):
                st.info(f"Would download {len(filtered)} reports as a ZIP archive.")
        with bc2:
            st.button("🔄 Refresh", use_container_width=True)

    st.markdown("---")

    # ── Report Table ──
    if not filtered:
        empty_state("📭", "No reports match your filters. Try adjusting the search criteria.")
        return

    st.markdown(f'<p style="color:#94a3b8;font-size:0.85rem;margin-bottom:8px;">Showing {len(filtered)} report(s)</p>',
                unsafe_allow_html=True)

    table_df = pd.DataFrame(filtered)
    table_display = table_df[["id", "date", "location", "images", "damages", "severity", "size_kb", "inspector"]].copy()
    table_display.columns = ["ID", "Date", "Location", "Images", "Damages", "Severity", "Size (KB)", "Inspector"]
    table_display["Severity"] = table_display["Severity"].apply(severity_badge)

    st.dataframe(
        table_display, use_container_width=True, hide_index=True,
        height=min(500, 38 * len(filtered) + 38),
        column_config={
            "ID": st.column_config.TextColumn(width="small"),
            "Date": st.column_config.TextColumn(width="medium"),
            "Location": st.column_config.TextColumn(width="medium"),
            "Damages": st.column_config.ProgressColumn(min_value=0, max_value=50, format="%d", width="small"),
        },
    )

    # ── Per-report details ──
    with st.expander("📄 Report Details & Actions", expanded=False):
        for entry in filtered[:10]:
            dc1, dc2, dc3 = st.columns([4, 1, 1])
            with dc1:
                sev_color = severity_display_color(entry["severity"])
                st.markdown(f"""
                <div style="background:rgba(17,24,39,0.6);border:1px solid #1e293b;border-radius:10px;
                padding:10px 16px;margin-bottom:4px;">
                <strong style="color:#f1f5f9;">{entry['id']}</strong>
                <span style="margin-left:8px;background:{sev_color}20;color:{sev_color};padding:2px 10px;
                border-radius:12px;font-size:0.75rem;font-weight:600;">{entry['severity']}</span>
                <br><span style="color:#94a3b8;font-size:0.8rem;">{entry['date']} · {entry['location']}
                · {entry['images']} images · {entry['damages']} damages · {entry['size_kb']} KB · {entry['inspector']}</span>
                </div>""", unsafe_allow_html=True)
            with dc2:
                st.button(f"⬇ PDF", key=f"dl_{entry['id']}", use_container_width=True)
            with dc3:
                st.button(f"👁 Preview", key=f"pv_{entry['id']}", use_container_width=True)
