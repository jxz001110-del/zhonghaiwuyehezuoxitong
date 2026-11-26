"""
Building Inspector Pro v5.0 — AI-Powered Building Inspection System
建筑巡检系统 Pro v5.0 · AI 驱动的建筑智能检测系统

生产级模块化架构，支持商业部署。
入口模块：负责加载配置、AI模型、UI主题，并路由到功能页面。

主要功能:
  - 配置加载: 从 config.yaml 读取并校验所有运行参数
  - 模型加载: 按「检测方式」自动加载对应 YOLO 权重，支持 CUDA/CPU 推理
  - 页面路由: 基于 PAGE_REGISTRY 的声明式路由系统
  - 侧边栏: 导航菜单、项目选择、模型状态、快捷统计、近期动态

页面清单:
  仪表盘 / 图片检测 / 巡检工作流 / 实时监控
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
st.set_page_config(
    page_title="物业建筑巡检系统",
    layout="wide",
    initial_sidebar_state="expanded",
)

from building_inspector.config.settings import AppConfig
from building_inspector.core.model import load_model as _load_model
from building_inspector.core.defect_taxonomy import (
    get_mode_names,
    get_mode_model_path,
)
from building_inspector.services.demo_data import DemoDataProvider
from building_inspector.services.project_repository import ProjectRepository
from building_inspector.ui.theme import inject_theme, inject_image_lightbox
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
        r'^(model_path:\s*)("[^"\n]*"|\S+)(\s*(?:#.*)?)$',
        rf'\g<1>"{new_relative_path}"\g<3>',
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
# 模型路径跟踪 + 检测方式 → 模型自动绑定
# ═══════════════════════════════════════════════════════════════════════════════

if "_model_path" not in st.session_state:
    st.session_state["_model_path"] = str(config.model_abs_path)


@st.cache_resource
def _get_model(model_path: str, device: str):
    """加载并缓存 YOLO 模型，缓存键包含 model_path 和 device。

    切换检测方式时会自动生成新的缓存条目。
    """
    if not model_path:
        return None
    return _load_model(model_path, device)


# 检测方式（可见光 / 红外热像 / 超声波）——以 session_state 为唯一真值源
_mode_names = get_mode_names()
if st.session_state.get("_detection_mode") not in _mode_names:
    st.session_state["_detection_mode"] = _mode_names[0]

# 仅在「检测方式」发生切换时自动绑定其模型；
# 在设置页手动启用的模型不会被下一次 rerun 覆盖回原值。
_current_mode = st.session_state["_detection_mode"]
if st.session_state.get("_bound_mode") != _current_mode:
    st.session_state["_bound_mode"] = _current_mode
    _mode_model_rel = get_mode_model_path(_current_mode)
    _mode_model_path = str(_PROJECT_ROOT / _mode_model_rel) if _mode_model_rel else ""

    if _mode_model_path != st.session_state["_model_path"]:
        st.session_state["_model_path"] = _mode_model_path
        if _mode_model_rel:
            _update_config_model_path(_mode_model_rel)
        # 释放旧模型占用的显存/内存，避免多模型同时驻留
        _get_model.clear()

# ═══════════════════════════════════════════════════════════════════════════════
# 加载模型（以 model_path + device 为缓存键）
# ═══════════════════════════════════════════════════════════════════════════════

model = _get_model(st.session_state["_model_path"], config.device)
model_loaded = model is not None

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
# ── 图片点击查看大图 ──────────────────────────────────────────────────────────
inject_image_lightbox()

# ── 页面导航（侧边栏菜单）──
PAGE_OPTIONS = [
    "仪表盘", "图片检测", "巡检工作流", "实时监控",
    "数据分析", "报告存档", "3D模型", "设置", "标注工作台",
]
if "_page" not in st.session_state or st.session_state["_page"] not in PAGE_OPTIONS:
    st.session_state["_page"] = PAGE_OPTIONS[0]

# ═══════════════════════════════════════════════════════════════════════════════
# 侧边栏 —— Logo、导航菜单、项目选择、模型状态、快速状态
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    # ── Logo ─────────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="display:flex;align-items:center;gap:10px;padding:0.25rem 0.5rem 0.75rem 0.5rem;">
        <div style="width:38px;height:38px;border-radius:8px;
        background:#1677ff;
        display:flex;align-items:center;justify-content:center;font-size:0.95rem;color:#ffffff;font-weight:700;
        ">检</div>
        <div>
            <div style="font-weight:600;font-size:0.92rem;color:rgba(0,0,0,0.88);line-height:1.25;">
            物业建筑巡检系统</div>
            <div style="font-size:0.68rem;color:rgba(0,0,0,0.45);">
            建筑智能检测平台</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── 导航菜单（Ant Design Pro 侧边菜单风格，垂直）──
    page = st.radio(
        "",
        PAGE_OPTIONS,
        index=PAGE_OPTIONS.index(st.session_state["_page"]),
        label_visibility="collapsed",
        key="_nav_radio",
    )
    st.session_state["_page"] = page

    st.markdown("---")

    # ── 项目选择器（项目中心架构入口）──
    current_project = render_project_selector(repo)
    current_project = current_project or get_current_project(repo)

    # 按当前项目播种演示数据
    demo = _get_demo_provider(current_project.id if current_project else "")

    # ── Model status badge ───────────────────────────────────────────────────
    render_model_status_badge(model_loaded)

    st.markdown("---")

    # ── 快速状态概览（基于演示数据的静态统计）──
    class_dist = demo.class_distribution
    total_demo = sum(class_dist.values())
    st.markdown("""
    <p style="font-size:0.7rem;color:rgba(0,0,0,0.45);letter-spacing:0.03em;
    font-weight:600;margin-bottom:4px;">快速状态</p>""", unsafe_allow_html=True)
    rows_html = ""
    for _name, _cnt in class_dist.items():
        rows_html += (
            f'<div class="sidebar-stat-row"><span style="color:rgba(0,0,0,0.65);">{_name}</span>'
            f'<span style="color:rgba(0,0,0,0.88);font-weight:600;">{_cnt}</span></div>'
        )
    st.markdown(
        f'<div style="background:#fafafa;border:1px solid #f0f0f0;border-radius:8px;'
        f'padding:10px 14px;font-size:0.78rem;">'
        f'<div class="sidebar-stat-row"><span style="color:rgba(0,0,0,0.65);">检测总数</span>'
        f'<span style="color:rgba(0,0,0,0.88);font-weight:600;">{total_demo}</span></div>'
        f'{rows_html}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 近期动态信息流 ──
    st.markdown("""
    <p style="font-size:0.7rem;color:rgba(0,0,0,0.45);letter-spacing:0.03em;
    font-weight:600;margin-bottom:4px;">近期动态</p>""", unsafe_allow_html=True)
    activity_html = (
        '<div style="background:#fafafa;border:1px solid #f0f0f0;'
        'border-radius:8px;padding:8px 12px;font-size:0.72rem;">'
    )
    for action, target, ago in demo.activity_feed:
        activity_html += (
            f'<div style="padding:4px 0;border-bottom:1px solid #f0f0f0;line-height:1.4;">'
            f'<span style="color:rgba(0,0,0,0.45);">{action}</span><br>'
            f'<span style="color:rgba(0,0,0,0.88);">{target}</span>'
            f'<span style="color:rgba(0,0,0,0.25);float:right;">{ago}</span></div>'
        )
    activity_html += "</div>"
    st.markdown(activity_html, unsafe_allow_html=True)

    # ── Footer ───────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="font-size:0.68rem;color:rgba(0,0,0,0.25);text-align:center;padding-top:0.8rem;
    margin-top:0.8rem;border-top:1px solid #f0f0f0;">
    © 2026 物业建筑巡检系统
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# 页面注册表 —— 遵循开闭原则：新增页面只需在此注册，无需修改路由逻辑
# ═══════════════════════════════════════════════════════════════════════════════

from building_inspector.pages.dashboard import render_dashboard
from building_inspector.pages.image_detection import render_image_detection
from building_inspector.pages.inspection_workflow import render_inspection_workflow
from building_inspector.pages.live_monitor import render_live_monitor
from building_inspector.pages.analytics import render_analytics
from building_inspector.pages.report_archive import render_report_archive
from building_inspector.pages.model_viewer import render_model_viewer
from building_inspector.pages.settings import render_settings
from building_inspector.pages.annotation import render_annotation

PAGE_REGISTRY = {
    "仪表盘": lambda: render_dashboard(config, model_loaded, demo, project=current_project, repo=repo),
    "图片检测": lambda: render_image_detection(config, model, model_loaded, project=current_project, repo=repo),
    "巡检工作流": lambda: render_inspection_workflow(config, model, model_loaded, project=current_project, repo=repo),
    "实时监控": lambda: render_live_monitor(config, model, model_loaded, project=current_project, repo=repo),
    "数据分析": lambda: render_analytics(config, model_loaded, demo, project=current_project, repo=repo),
    "报告存档": lambda: render_report_archive(config, model_loaded, demo, project=current_project, repo=repo),
    "3D模型": lambda: render_model_viewer(config, model_loaded, demo, project=current_project, repo=repo),
    "设置": lambda: render_settings(config, model_loaded, project=current_project, repo=repo),
    "标注工作台": lambda: render_annotation(config, model_loaded, project=current_project, repo=repo),
}

# ── 面包屑（Ant Design Pro 头部风格）──
st.markdown(
    f'<div style="font-size:0.8rem;color:rgba(0,0,0,0.45);margin-bottom:0.35rem;">'
    f'首页 / <span style="color:rgba(0,0,0,0.88);">{page}</span></div>',
    unsafe_allow_html=True,
)

# Route to the selected page
render_fn = PAGE_REGISTRY.get(page)
if render_fn:
    render_fn()
else:
    st.error(f"Unknown page: {page}")
