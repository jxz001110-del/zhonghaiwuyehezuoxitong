"""
Building Inspector Pro v5.0 — AI-Powered Building Inspection System
Production-grade modular architecture · Commercial deployment ready

Entry point: loads config, model, theme, and routes to 6 pages.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on the Python path
_PROJECT_ROOT = Path(__file__).parent.resolve()
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

# ── Application bootstrap ─────────────────────────────────────────────────────
st.set_page_config(page_title="Building Inspector Pro", page_icon="🏗️", layout="wide")

from building_inspector.config.settings import AppConfig
from building_inspector.core.model import load_model as _load_model
from building_inspector.services.demo_data import DemoDataProvider
from building_inspector.ui.theme import inject_theme
from building_inspector.ui.components import render_model_status_badge

# ── Load configuration ────────────────────────────────────────────────────────
@st.cache_resource
def _get_config() -> AppConfig:
    config_path = _PROJECT_ROOT / "config.yaml"
    if not config_path.exists():
        st.error(f"Configuration file not found: {config_path}")
        st.stop()
    try:
        return AppConfig.from_yaml(str(config_path))
    except Exception as e:
        st.error(f"Failed to load configuration: {e}")
        st.stop()

config = _get_config()

# ── Load model (cached at Streamlit level) ────────────────────────────────────
@st.cache_resource
def _get_model(_config: AppConfig):
    return _load_model(_config.model_abs_path, _config.device)

model = _get_model(config)
model_loaded = model is not None

# ── Demo data provider (lazy, shared across pages) ────────────────────────────
@st.cache_resource
def _get_demo_provider() -> DemoDataProvider:
    return DemoDataProvider()

demo = _get_demo_provider()

# ── Inject theme CSS ──────────────────────────────────────────────────────────
inject_theme()

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — Logo, status, navigation, quick stats
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    # Logo
    st.markdown("""
    <div style="display:flex;align-items:center;gap:10px;padding:0 0.75rem 0.5rem 0.75rem;
    position:relative;z-index:2;margin-top:-0.25rem;">
        <div style="width:42px;height:42px;border-radius:12px;
        background:linear-gradient(135deg,#3b82f6,#6366f1);
        display:flex;align-items:center;justify-content:center;font-size:1.4rem;
        box-shadow:0 4px 16px rgba(59,130,246,0.35);">🏗️</div>
        <div>
            <div style="font-weight:700;font-size:0.95rem;color:#f1f5f9;line-height:1.2;">
            Building Inspector</div>
            <div style="font-size:0.68rem;color:#60a5fa;letter-spacing:0.04em;font-weight:500;">
            PRO v5.0 · Production</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Model status
    render_model_status_badge(model_loaded)

    st.markdown("---")

    # Navigation — session-state-aware radio
    if "_page" not in st.session_state:
        st.session_state["_page"] = "🏠 Dashboard"

    PAGE_OPTIONS = [
        "🏠 Dashboard", "📷 Single Image", "📚 Batch Patrol",
        "🎥 Live Monitor", "📊 Analytics", "📁 Report Archive",
    ]
    # Ensure current page is a valid option
    if st.session_state["_page"] not in PAGE_OPTIONS:
        st.session_state["_page"] = PAGE_OPTIONS[0]

    page = st.radio(
        "NAVIGATION",
        PAGE_OPTIONS,
        index=PAGE_OPTIONS.index(st.session_state["_page"]),
        label_visibility="collapsed",
        key="_nav_radio",
    )
    st.session_state["_page"] = page

    st.markdown("---")

    # Quick status overview
    class_dist = demo.class_distribution
    total_demo = sum(class_dist.values())
    st.markdown("""
    <p style="font-size:0.7rem;color:#64748b;text-transform:uppercase;letter-spacing:0.05em;
    font-weight:600;margin-bottom:4px;">Quick Status</p>""", unsafe_allow_html=True)
    st.markdown(f"""
    <div style="background:rgba(17,24,39,0.6);border:1px solid #1e293b;border-radius:10px;
    padding:10px 14px;font-size:0.75rem;">
        <div class="sidebar-stat-row"><span style="color:#94a3b8;">📋 Total Detections</span>
        <span style="color:#f1f5f9;font-weight:600;">{total_demo}</span></div>
        <div class="sidebar-stat-row"><span style="color:#94a3b8;">🔴 Cracks</span>
        <span style="color:#60a5fa;font-weight:600;">{class_dist['裂缝']}</span></div>
        <div class="sidebar-stat-row"><span style="color:#94a3b8;">🟠 Peeling</span>
        <span style="color:#fb923c;font-weight:600;">{class_dist['脱皮']}</span></div>
        <div class="sidebar-stat-row"><span style="color:#94a3b8;">🟣 Drunk</span>
        <span style="color:#c084fc;font-weight:600;">{class_dist['醉酒行人']}</span></div>
        <div class="sidebar-stat-row"><span style="color:#94a3b8;">🚨 Intruder</span>
        <span style="color:#f87171;font-weight:600;">{class_dist['入侵人员']}</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Activity feed
    st.markdown("""
    <p style="font-size:0.7rem;color:#64748b;text-transform:uppercase;letter-spacing:0.05em;
    font-weight:600;margin-bottom:4px;">Recent Activity</p>""", unsafe_allow_html=True)
    activity_html = (
        '<div style="background:rgba(17,24,39,0.6);border:1px solid #1e293b;'
        'border-radius:10px;padding:8px 12px;font-size:0.72rem;">'
    )
    for action, target, ago in demo.activity_feed:
        activity_html += (
            f'<div style="padding:4px 0;border-bottom:1px solid #1e293b;line-height:1.4;">'
            f'<span style="color:#94a3b8;">{action}</span><br>'
            f'<span style="color:#f1f5f9;">{target}</span>'
            f'<span style="color:#64748b;float:right;">{ago}</span></div>'
        )
    activity_html += "</div>"
    st.markdown(activity_html, unsafe_allow_html=True)

    # Footer
    st.markdown("""
    <div style="font-size:0.65rem;color:#475569;text-align:center;padding-top:0.8rem;margin-top:0.8rem;
    border-top:1px solid #1e293b;">
    Powered by YOLO · Ultralytics<br>© 2026 Building Inspector Pro
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE REGISTRY — Open/Closed Principle: add a page without editing router
# ═══════════════════════════════════════════════════════════════════════════════
from building_inspector.pages.dashboard import render_dashboard
from building_inspector.pages.single_image import render_single_image
from building_inspector.pages.batch_patrol import render_batch_patrol
from building_inspector.pages.live_monitor import render_live_monitor
from building_inspector.pages.analytics import render_analytics
from building_inspector.pages.report_archive import render_report_archive

PAGE_REGISTRY = {
    "🏠 Dashboard": lambda: render_dashboard(config, model_loaded, demo),
    "📷 Single Image": lambda: render_single_image(config, model, model_loaded),
    "📚 Batch Patrol": lambda: render_batch_patrol(config, model, model_loaded),
    "🎥 Live Monitor": lambda: render_live_monitor(config, model, model_loaded),
    "📊 Analytics": lambda: render_analytics(config, model_loaded, demo),
    "📁 Report Archive": lambda: render_report_archive(config, model_loaded, demo),
}

# Route to the selected page
render_fn = PAGE_REGISTRY.get(page)
if render_fn:
    render_fn()
else:
    st.error(f"Unknown page: {page}")
