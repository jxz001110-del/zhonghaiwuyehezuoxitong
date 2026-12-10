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
  仪表盘 / 图片检测 / 巡检工作流 / 视频检测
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
from building_inspector.core.ensemble import load_ensemble as _load_ensemble
from building_inspector.core.defect_taxonomy import (
    get_mode_names,
    get_mode_model_paths,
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
    """加载并缓存模型；``ensemble|路径1|路径2`` 形式的键表示多模型融合。

    切换检测方式时会自动生成新的缓存条目。
    """
    if not model_path:
        return None
    if model_path.startswith("ensemble|"):
        return _load_ensemble(model_path.split("|")[1:], device)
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
    _mode_model_rels = get_mode_model_paths(_current_mode)
    _abs_paths = [str(_PROJECT_ROOT / rel) for rel in _mode_model_rels]
    # 界面展示用主模型路径（融合时取第一个模型）
    _primary_path = _abs_paths[0] if _abs_paths else ""
    # 加载/缓存键：多模型使用 "ensemble|路径1|路径2"
    _cache_key = (
        "ensemble|" + "|".join(_abs_paths) if len(_abs_paths) > 1 else _primary_path
    )

    if _cache_key != st.session_state.get("_model_cache_key", ""):
        st.session_state["_model_cache_key"] = _cache_key
        st.session_state["_model_path"] = _primary_path
        st.session_state["_ensemble_paths"] = _abs_paths if len(_abs_paths) > 1 else []
        # 单模型方式才回写 config.yaml，融合方式不写入
        if len(_abs_paths) == 1:
            _update_config_model_path(_mode_model_rels[0])
        # 释放旧模型占用的显存/内存，避免多模型同时驻留
        _get_model.clear()

# 设置页手动切换单个模型时，同步加载键
if (
    not st.session_state.get("_ensemble_paths")
    and st.session_state.get("_model_path")
    and st.session_state["_model_path"] != st.session_state.get("_model_cache_key")
):
    st.session_state["_model_cache_key"] = st.session_state["_model_path"]
    _get_model.clear()

# ═══════════════════════════════════════════════════════════════════════════════
# 加载模型（以 model_path + device 为缓存键）
# ═══════════════════════════════════════════════════════════════════════════════

model = _get_model(st.session_state.get("_model_cache_key", ""), config.device)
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
    "仪表盘", "图片检测", "巡检工作流", "视频检测",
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
        <div style="width:38px;height:38px;border-radius:10px;
        background:linear-gradient(135deg,#1677ff,#0ea5e9);
        display:flex;align-items:center;justify-content:center;font-size:0.95rem;color:#ffffff;font-weight:700;
        ">检</div>
        <div>
            <div class="sb-brand-title">物业建筑智能检测系统</div>
            <div class="sb-brand-sub">Building Inspection Platform</div>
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
    st.markdown('<p class="sb-section-title">快速状态</p>', unsafe_allow_html=True)
    rows_html = ""
    for _name, _cnt in class_dist.items():
        rows_html += (
            f'<div class="sb-row"><span>{_name}</span><span>{_cnt}</span></div>'
        )
    st.markdown(
        f'<div class="sb-card">'
        f'<div class="sb-row"><span>检测总数</span><span>{total_demo}</span></div>'
        f'{rows_html}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 近期动态信息流 ──
    st.markdown('<p class="sb-section-title">近期动态</p>', unsafe_allow_html=True)
    activity_html = '<div class="sb-card">'
    for action, target, ago in demo.activity_feed:
        activity_html += (
            f'<div class="sb-activity-item">'
            f'<span class="sb-activity-action">{action}</span><br>'
            f'<span class="sb-activity-target">{target}</span>'
            f'<span class="sb-activity-ago">{ago}</span></div>'
        )
    activity_html += "</div>"
    st.markdown(activity_html, unsafe_allow_html=True)

    # ── Footer ───────────────────────────────────────────────────────────────
    st.markdown(
        '<div class="sb-footer">© 2026 物业建筑智能检测系统</div>',
        unsafe_allow_html=True,
    )

# ═══════════════════════════════════════════════════════════════════════════════
# 页面注册表 —— 遵循开闭原则：新增页面只需在此注册，无需修改路由逻辑
# ═══════════════════════════════════════════════════════════════════════════════

from building_inspector.pages.dashboard import render_dashboard
from building_inspector.pages.image_detection import render_image_detection
from building_inspector.pages.inspection_workflow import render_inspection_workflow
from building_inspector.pages.video_detection import render_video_detection
from building_inspector.pages.analytics import render_analytics
from building_inspector.pages.report_archive import render_report_archive
from building_inspector.pages.model_viewer import render_model_viewer
from building_inspector.pages.settings import render_settings
from building_inspector.pages.annotation import render_annotation

PAGE_REGISTRY = {
    "仪表盘": lambda: render_dashboard(config, model_loaded, demo, project=current_project, repo=repo),
    "图片检测": lambda: render_image_detection(config, model, model_loaded, project=current_project, repo=repo),
    "巡检工作流": lambda: render_inspection_workflow(config, model, model_loaded, project=current_project, repo=repo),
    "视频检测": lambda: render_video_detection(config, model, model_loaded, project=current_project, repo=repo),
    "数据分析": lambda: render_analytics(config, model_loaded, demo, project=current_project, repo=repo),
    "报告存档": lambda: render_report_archive(config, model_loaded, demo, project=current_project, repo=repo),
    "3D模型": lambda: render_model_viewer(config, model_loaded, demo, project=current_project, repo=repo),
    "设置": lambda: render_settings(config, model_loaded, project=current_project, repo=repo),
    "标注工作台": lambda: render_annotation(config, model_loaded, project=current_project, repo=repo),
}

# ── 顶部横栏：系统名 + 当前页面 + 用户信息 ──
st.markdown(
    f'<div class="app-topbar">'
    f'<div class="app-topbar-left">'
    f'<span class="app-topbar-brand">物业建筑智能检测系统</span>'
    f'<span class="app-topbar-sep">/</span>'
    f'<span class="app-topbar-page">{page}</span>'
    f'</div>'
    f'<div class="app-topbar-right">'
    f'<span class="app-topbar-role">系统用户</span>'
    f'<span class="app-topbar-avatar">物</span>'
    f'</div></div>',
    unsafe_allow_html=True,
)

# Route to the selected page
render_fn = PAGE_REGISTRY.get(page)
if render_fn:
    render_fn()
else:
    st.error(f"Unknown page: {page}")
