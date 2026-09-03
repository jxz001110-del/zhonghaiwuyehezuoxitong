"""
Building Inspector Pro v5.0 — AI-Powered Building Inspection System
建筑巡检系统 Pro v5.0 · AI 驱动的建筑智能检测系统

生产级模块化架构，支持商业部署。
入口模块：负责加载配置、AI模型、UI主题，并路由到9个功能页面。

主要功能:
  - 配置加载: 从 config.yaml 读取并校验所有运行参数
  - 模型加载: 加载 YOLO 权重文件，支持 CUDA/CPU 推理
  - 模型切换: 侧边栏切换模型文件，自动更新配置
  - 页面路由: 基于 PAGE_REGISTRY 的声明式路由系统
  - 侧边栏: 模型状态、快捷统计、近期动态

页面清单:
  仪表盘 / 单张检测 / 批量巡检 / 巡检工作流 / 实时监控
  / 数据分析 / 报告存档 / 3D模型 / 设置
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# 确保项目根目录在 Python 路径中，使得 `from building_inspector.xxx import yyy` 可用
_PROJECT_ROOT = Path(__file__).parent.resolve()
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

# ── Application bootstrap ─────────────────────────────────────────────────────
st.set_page_config(page_title="Building Inspector Pro", page_icon="🏗️", layout="wide")

from building_inspector.config.settings import AppConfig
from building_inspector.core.model import (
    load_model as _load_model,
    get_model_metadata,
    scan_models_dir,
)
from building_inspector.services.demo_data import DemoDataProvider
from building_inspector.services.project_repository import ProjectRepository
from building_inspector.ui.theme import inject_theme
from building_inspector.ui.components import render_model_status_badge
from building_inspector.ui.project_selector import (
    get_current_project,
    render_project_selector,
)


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _update_config_model_path(new_relative_path: str) -> None:
    """将当前使用的模型路径写回 config.yaml。

    使用正则替换而非 YAML 序列化，以保留配置文件中的注释和格式。
    如果 config.yaml 不存在或匹配不到 model_path 行，则静默跳过。

    Args:
        new_relative_path: 相对于项目根目录的模型路径（如 ``"models/best.pt"``）。
    """
    config_path = _PROJECT_ROOT / "config.yaml"
    if not config_path.exists():
        return

    content = config_path.read_text(encoding="utf-8")
    # 匹配带引号和不带引号的 model_path 值——
    # 兼容手写 YAML（带引号）和 yaml.safe_dump 输出（不带引号）两种格式
    new_content = re.sub(
        r'^(model_path:\s*"?)([^"\n]*?)("?\s*)$',
        rf'\g<1>{new_relative_path}\g<3>',
        content,
        count=1,
        flags=re.MULTILINE,
    )
    if new_content != content:
        config_path.write_text(new_content, encoding="utf-8")


# ═══════════════════════════════════════════════════════════════════════════════
# 加载配置（带 Streamlit 缓存，只加载一次）
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_resource
def _get_config() -> AppConfig:
    """加载并缓存应用配置。config.yaml 缺失时友好报错并停止。"""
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

# ═══════════════════════════════════════════════════════════════════════════════
# 项目仓库（纯 Python，轻量，无需 Streamlit 缓存）
# ═══════════════════════════════════════════════════════════════════════════════

repo = ProjectRepository(config.projects_abs_dir)

# ═══════════════════════════════════════════════════════════════════════════════
# 模型路径跟踪（基于 session_state，保持跨页面的模型选择）
# ═══════════════════════════════════════════════════════════════════════════════

if "_model_path" not in st.session_state:
    st.session_state["_model_path"] = str(config.model_abs_path)

# ═══════════════════════════════════════════════════════════════════════════════
# 加载模型（以 model_path + device 为缓存键）
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_resource
def _get_model(model_path: str, device: str):
    """加载并缓存 YOLO 模型，缓存键包含 model_path 和 device。

    切换模型时会自动生成新的缓存条目。
    调用 ``_get_model.clear()`` 可清空所有缓存（如上传新模型后强制重载）。
    """
    return _load_model(model_path, device)


model = _get_model(st.session_state["_model_path"], config.device)
model_loaded = model is not None

# ═══════════════════════════════════════════════════════════════════════════════
# 扫描可用模型（每次脚本执行时重新扫描 models/ 目录）
# ═══════════════════════════════════════════════════════════════════════════════

_MODELS_DIR = _PROJECT_ROOT / "models"
_MODELS_DIR.mkdir(exist_ok=True)

_available_pt_files = scan_models_dir(_PROJECT_ROOT)
_available_models = [get_model_metadata(p) for p in _available_pt_files]

# ═══════════════════════════════════════════════════════════════════════════════
# 演示数据提供器（按项目播种，跨页面共享）
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_resource
def _get_demo_provider(project_id: str) -> DemoDataProvider:
    """按项目播种的演示数据提供器，缓存键为 project_id。

    不同项目传入不同 project_id，生成不同（但确定）的演示数据。
    """
    return DemoDataProvider(seed=project_id)

# ── Inject theme CSS ──────────────────────────────────────────────────────────
inject_theme()

# ═══════════════════════════════════════════════════════════════════════════════
# 侧边栏 —— Logo、模型状态、模型选择器、导航、快速状态
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    # ── Logo ─────────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="display:flex;align-items:center;gap:10px;padding:0 0.75rem 0.5rem 0.75rem;
    position:relative;z-index:2;margin-top:-0.25rem;">
        <div style="width:42px;height:42px;border-radius:12px;
        background:linear-gradient(135deg,#3b82f6,#6366f1);
        display:flex;align-items:center;justify-content:center;font-size:1.4rem;
        box-shadow:0 4px 16px rgba(59,130,246,0.35);">🏗️</div>
        <div>
            <div style="font-weight:700;font-size:0.95rem;color:#f1f5f9;line-height:1.2;">
            建筑巡检系统</div>
            <div style="font-size:0.68rem;color:#60a5fa;letter-spacing:0.04em;font-weight:500;">
            PRO v5.0 · 生产版</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Model status badge ───────────────────────────────────────────────────
    render_model_status_badge(model_loaded)

    st.markdown("---")

    # ── Model selector dropdown ──────────────────────────────────────────────
    from building_inspector.ui.components import render_model_selector

    selected_model_path: str | None = render_model_selector(
        _available_models,
        st.session_state["_model_path"],
        _MODELS_DIR,
    )

    # ── Handle model switch ──────────────────────────────────────────────────
    if selected_model_path and selected_model_path != st.session_state["_model_path"]:
        st.session_state["_model_path"] = selected_model_path

        # Persist relative path into config.yaml
        try:
            rel_path = str(
                Path(selected_model_path).resolve().relative_to(_PROJECT_ROOT)
            ).replace("\\", "/")
        except ValueError:
            # Fallback: model is outside the project tree; store absolute
            rel_path = selected_model_path

        _update_config_model_path(rel_path)

        # Evict the cached model so the new path is loaded on rerun
        _get_model.clear()

        st.rerun()

    st.markdown("---")

    # ── 项目选择器（项目中心架构入口）──
    current_project = render_project_selector(repo)
    current_project = current_project or get_current_project(repo)

    # 按当前项目播种演示数据
    demo = _get_demo_provider(current_project.id if current_project else "")

    st.markdown("---")

    # ── 导航（基于 session_state 的 radio，切换页面时保持选中状态）──
    if "_page" not in st.session_state:
        st.session_state["_page"] = "🏠 仪表盘"

    PAGE_OPTIONS = [
        "🏠 仪表盘", "📷 单张检测", "📚 批量巡检",
        "🔄 巡检工作流", "🎥 实时监控", "📊 数据分析",
        "📁 报告存档", "🏢 3D模型", "⚙️ 设置",
    ]
    # 确保当前页面是有效选项（防御性编程）
    if st.session_state["_page"] not in PAGE_OPTIONS:
        st.session_state["_page"] = PAGE_OPTIONS[0]

    page = st.radio(
        "导航",
        PAGE_OPTIONS,
        index=PAGE_OPTIONS.index(st.session_state["_page"]),
        label_visibility="collapsed",
        key="_nav_radio",
    )
    st.session_state["_page"] = page

    st.markdown("---")

    # ── 快速状态概览（基于演示数据的静态统计）──
    class_dist = demo.class_distribution
    total_demo = sum(class_dist.values())
    st.markdown("""
    <p style="font-size:0.7rem;color:#64748b;text-transform:uppercase;letter-spacing:0.05em;
    font-weight:600;margin-bottom:4px;">快速状态</p>""", unsafe_allow_html=True)
    st.markdown(f"""
    <div style="background:rgba(17,24,39,0.6);border:1px solid #1e293b;border-radius:10px;
    padding:10px 14px;font-size:0.75rem;">
        <div class="sidebar-stat-row"><span style="color:#94a3b8;">📋 检测总数</span>
        <span style="color:#f1f5f9;font-weight:600;">{total_demo}</span></div>
        <div class="sidebar-stat-row"><span style="color:#94a3b8;">🔴 裂缝</span>
        <span style="color:#60a5fa;font-weight:600;">{class_dist['裂缝']}</span></div>
        <div class="sidebar-stat-row"><span style="color:#94a3b8;">🟠 脱皮</span>
        <span style="color:#fb923c;font-weight:600;">{class_dist['脱皮']}</span></div>
        <div class="sidebar-stat-row"><span style="color:#94a3b8;">🟣 醉酒行人</span>
        <span style="color:#c084fc;font-weight:600;">{class_dist['醉酒行人']}</span></div>
        <div class="sidebar-stat-row"><span style="color:#94a3b8;">🚨 入侵人员</span>
        <span style="color:#f87171;font-weight:600;">{class_dist['入侵人员']}</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 近期动态信息流 ──
    st.markdown("""
    <p style="font-size:0.7rem;color:#64748b;text-transform:uppercase;letter-spacing:0.05em;
    font-weight:600;margin-bottom:4px;">近期动态</p>""", unsafe_allow_html=True)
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

    # ── Footer ───────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="font-size:0.65rem;color:#475569;text-align:center;padding-top:0.8rem;margin-top:0.8rem;
    border-top:1px solid #1e293b;">
    YOLO · Ultralytics 驱动<br>© 2026 建筑巡检系统 Pro
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# 页面注册表 —— 遵循开闭原则：新增页面只需在此注册，无需修改路由逻辑
# ═══════════════════════════════════════════════════════════════════════════════

from building_inspector.pages.dashboard import render_dashboard
from building_inspector.pages.single_image import render_single_image
from building_inspector.pages.batch_patrol import render_batch_patrol
from building_inspector.pages.inspection_workflow import render_inspection_workflow
from building_inspector.pages.live_monitor import render_live_monitor
from building_inspector.pages.analytics import render_analytics
from building_inspector.pages.report_archive import render_report_archive
from building_inspector.pages.model_viewer import render_model_viewer
from building_inspector.pages.settings import render_settings

PAGE_REGISTRY = {
    "🏠 仪表盘": lambda: render_dashboard(config, model_loaded, demo, project=current_project, repo=repo),
    "📷 单张检测": lambda: render_single_image(config, model, model_loaded, project=current_project, repo=repo),
    "📚 批量巡检": lambda: render_batch_patrol(config, model, model_loaded, project=current_project, repo=repo),
    "🔄 巡检工作流": lambda: render_inspection_workflow(config, model, model_loaded, project=current_project, repo=repo),
    "🎥 实时监控": lambda: render_live_monitor(config, model, model_loaded, project=current_project, repo=repo),
    "📊 数据分析": lambda: render_analytics(config, model_loaded, demo, project=current_project, repo=repo),
    "📁 报告存档": lambda: render_report_archive(config, model_loaded, demo, project=current_project, repo=repo),
    "🏢 3D模型": lambda: render_model_viewer(config, model_loaded, demo, project=current_project, repo=repo),
    "⚙️ 设置": lambda: render_settings(config, model_loaded, project=current_project, repo=repo),
}

# Route to the selected page
render_fn = PAGE_REGISTRY.get(page)
if render_fn:
    render_fn()
else:
    st.error(f"Unknown page: {page}")
