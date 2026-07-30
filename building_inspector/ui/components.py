"""UI components: page headers, metric cards, sidebar, empty states.

Reusable building blocks for all pages. No business logic here.
"""

from __future__ import annotations

from typing import Optional

import streamlit as st

from building_inspector.core.constants import (
    CLASS_NAME_TO_ICON,
    CLASS_NAME_TO_CSS_COLOR,
    classify_severity,
    severity_icon,
)


def page_header(icon: str, title: str, subtitle: str) -> None:
    """Render a consistent page header with gradient divider.

    Args:
        icon: Emoji icon for the page.
        title: Page heading.
        subtitle: Descriptive subtitle shown below the title.
    """
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:12px;margin-bottom:0.25rem;">'
        f'<div style="font-size:2rem;">{icon}</div>'
        f'<div><h1 style="margin:0;">{title}</h1>'
        f'<p style="margin:0;color:#94a3b8;font-size:0.85rem;">{subtitle}</p></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="gradient-line"></div>', unsafe_allow_html=True)


def render_metric_cards(
    counts: dict[str, int],
    total: int,
    damage_types: Optional[list[str]] = None,
) -> None:
    """Render a row of metric cards showing per-class detection counts.

    Args:
        counts: Dict mapping class_name → count.
        total: Total detections across all classes.
        damage_types: Ordered list of class names to display. Defaults to the 4 built-in types.
    """
    if damage_types is None:
        damage_types = ["裂缝", "脱皮", "醉酒行人", "入侵人员"]

    cols = st.columns(len(damage_types))
    for col, dt in zip(cols, damage_types):
        cnt = counts.get(dt, 0)
        pct = f"{cnt / total * 100:.1f}%" if total else "0%"
        icon = CLASS_NAME_TO_ICON.get(dt, "📌")
        with col:
            st.metric(label=f"{icon} {dt}", value=str(cnt), delta=f"{pct} of total")


def severity_badge(severity: str) -> str:
    """Return a color-coded severity badge string for display.

    Args:
        severity: One of '严重', '一般', '良好'.

    Returns:
        Formatted badge string with emoji icon.
    """
    icon = severity_icon(severity)
    return f"{icon} {severity}"


def severity_display_color(severity: str) -> str:
    """Return CSS color for a severity level.

    Args:
        severity: One of '严重', '一般', '良好'.

    Returns:
        Hex color string.
    """
    return {"严重": "#ef4444", "一般": "#f59e0b", "良好": "#10b981"}.get(
        severity, "#6b7280"
    )


def empty_state(icon: str, message: str) -> None:
    """Render a centered empty-state placeholder.

    Args:
        icon: Large emoji icon.
        message: Descriptive message shown below the icon.
    """
    st.markdown(
        f"""
        <div style="text-align:center;padding:3rem 1rem;background:rgba(17,24,39,0.5);
        border:1px dashed #1e293b;border-radius:16px;">
        <div style="font-size:3rem;margin-bottom:0.5rem;">{icon}</div>
        <p style="color:#64748b;">{message}</p>
        </div>""",
        unsafe_allow_html=True,
    )


def render_model_status_badge(model_loaded: bool) -> None:
    """Show a model status indicator in the sidebar.

    Args:
        model_loaded: Whether the YOLO model is loaded and ready.
    """
    if model_loaded:
        st.markdown(
            """
            <div style="display:flex;align-items:center;gap:10px;background:rgba(16,185,129,0.08);
            border:1px solid rgba(16,185,129,0.25);border-radius:10px;padding:10px 14px;margin:8px 0;">
            <div style="width:8px;height:8px;border-radius:50%;background:#10b981;
            animation:pulse-glow 2s ease-in-out infinite;"></div>
            <span style="color:#6ee7b7;font-weight:600;font-size:0.78rem;">AI Model Active</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div style="display:flex;align-items:center;gap:10px;background:rgba(239,68,68,0.08);
            border:1px solid rgba(239,68,68,0.25);border-radius:10px;padding:10px 14px;margin:8px 0;">
            <div style="width:8px;height:8px;border-radius:50%;background:#ef4444;
            animation:pulse-glow 2s ease-in-out infinite;"></div>
            <span style="color:#fca5a5;font-weight:600;font-size:0.78rem;">Demo Mode</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
