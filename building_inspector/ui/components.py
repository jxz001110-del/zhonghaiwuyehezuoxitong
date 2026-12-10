"""UI 组件库 —— 页面标题、指标卡片、严重度徽章、空状态占位符、模型选择器。

所有组件的渲染逻辑集中于此，各页面无需重复编写 UI 代码。
遵循单一职责原则：本模块只负责 UI 渲染，不包含业务逻辑。

核心组件:
  page_header()              —— 统一的页面标题（标题+副标题+分割线）
  render_metric_cards()      —— 按类别展示检测数的指标卡片行
  severity_badge()           —— 严重程度文字徽章（严重/一般/良好）
  severity_display_color()   —— 严重程度对应的 CSS 颜色
  empty_state()              —— 居中空状态占位符
  render_model_status_badge() —— 侧边栏模型状态指示器（已加载/未加载）
  render_model_selector()    —— 侧边栏模型选择下拉框 + 元数据卡片 + 上传入口
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import streamlit as st

from building_inspector.core.constants import (
    CLASS_NAME_TO_ICON,
    classify_severity,
    severity_icon,
)

logger = logging.getLogger(__name__)


def page_header(icon: str, title: str, subtitle: str) -> None:
    """Render a consistent page header with a subtle divider.

    Args:
        icon: Emoji icon for the page (unused in the business theme).
        title: Page heading.
        subtitle: Descriptive subtitle shown below the title.
    """
    st.markdown(
        f'<div style="margin-bottom:0.25rem;">'
        f'<h1 style="margin:0;">{title}</h1>'
        f'<p style="margin:0;color:#6b7280;font-size:0.85rem;">{subtitle}</p></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div style="height:1px;background:#e5e7eb;margin:0.6rem 0 1.4rem 0;"></div>',
        unsafe_allow_html=True,
    )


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
        damage_types = list(counts.keys()) or ["钢筋外露", "锈迹", "裂缝", "脱落", "泛碱", "层离"]

    cols = st.columns(len(damage_types))
    for col, dt in zip(cols, damage_types):
        cnt = counts.get(dt, 0)
        pct = f"{cnt / total * 100:.1f}%" if total else "0%"
        with col:
            st.metric(label=dt, value=str(cnt), delta=f"{pct} of total")


def severity_badge(severity: str) -> str:
    """Return a plain-text severity label for display.

    Args:
        severity: One of '严重', '一般', '良好'.

    Returns:
        The severity string itself.
    """
    return severity


def severity_display_color(severity: str) -> str:
    """Return CSS color for a severity level.

    Args:
        severity: One of '严重', '一般', '良好'.

    Returns:
        Hex color string.
    """
    return {"严重": "#dc2626", "一般": "#d97706", "良好": "#16a34a"}.get(
        severity, "#6b7280"
    )


def empty_state(icon: str, message: str) -> None:
    """Render a centered empty-state placeholder.

    Args:
        icon: Large emoji icon (unused in the business theme).
        message: Descriptive message shown below the icon.
    """
    st.markdown(
        f"""
        <div style="text-align:center;padding:3rem 1rem;background:#ffffff;
        border:1px dashed #d1d5db;border-radius:10px;">
        <p style="color:#9ca3af;margin:0;">{message}</p>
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
            <div style="display:flex;align-items:center;gap:8px;background:rgba(34,197,94,0.12);
            border:1px solid rgba(34,197,94,0.35);border-radius:8px;padding:9px 14px;margin:8px 0;">
            <div style="width:8px;height:8px;border-radius:50%;background:#22c55e;"></div>
            <span style="color:#4ade80;font-weight:600;font-size:0.8rem;">模型已加载</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div style="display:flex;align-items:center;gap:8px;background:rgba(239,68,68,0.12);
            border:1px solid rgba(239,68,68,0.35);border-radius:8px;padding:9px 14px;margin:8px 0;">
            <div style="width:8px;height:8px;border-radius:50%;background:#ef4444;"></div>
            <span style="color:#f87171;font-weight:600;font-size:0.8rem;">模型未加载</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ── Model Selector ──────────────────────────────────────────────────────────────

def render_model_selector(
    available_models: list[dict],
    current_model_path: str,
    models_dir: Path,
) -> Optional[str]:
    """Render a model selection widget in the sidebar.

    Displays a dropdown of available ``.pt`` models with metadata (class count,
    file size, class names).  When no models are present, renders a file-upload
    entry-point so the user can add a model directly from the sidebar.

    An additional upload expander is shown below the selector so new models can
    be added even when models already exist.

    Args:
        available_models: List of metadata dicts returned by
            :func:`~building_inspector.core.model.get_model_metadata`.
        current_model_path: Resolved absolute path of the currently active model
            (tracked in ``st.session_state._model_path``).
        models_dir: ``Path`` to the ``models/`` directory, used as the upload
            destination.

    Returns:
        Absolute path string of the selected model, or ``None`` when no valid
        selection exists or an upload-triggered rerun is in progress.
    """
    # ── Section label ────────────────────────────────────────────────────────
    st.markdown(
        '<p style="font-size:0.72rem;color:#6b7280;text-transform:uppercase;'
        'letter-spacing:0.05em;font-weight:600;margin-bottom:4px;">'
        'YOLO 模型选择</p>',
        unsafe_allow_html=True,
    )

    # ── No models available → upload entry ───────────────────────────────────
    if not available_models:
        st.warning("models/ 目录中没有模型文件")
        st.markdown(
            '<p style="font-size:0.72rem;color:#6b7280;">'
            '上传 .pt 模型文件以开始检测</p>',
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "上传 YOLO 模型",
            type=["pt"],
            key="model_uploader_empty",
            label_visibility="collapsed",
        )
        if uploaded_file is not None:
            dest_path = models_dir / uploaded_file.name
            _save_uploaded_model(uploaded_file, dest_path)
        return None

    # ── Build dropdown labels ────────────────────────────────────────────────
    _model_labels: list[str] = []
    for m in available_models:
        label = m["name"]
        nc = m.get("num_classes", 0)
        sz = m.get("size_mb", 0)
        if nc > 0:
            label += f"  ({nc} 类 · {sz} MB)"
        else:
            label += f"  ({sz} MB)"
        _model_labels.append(label)

    # ── Locate current model index ───────────────────────────────────────────
    try:
        current_index = next(
            i for i, m in enumerate(available_models)
            if m["path"] == current_model_path
        )
    except StopIteration:
        current_index = 0

    # ── Dropdown ─────────────────────────────────────────────────────────────
    selected_label: str = st.selectbox(
        "选择模型",
        _model_labels,
        index=current_index,
        label_visibility="collapsed",
        key="_model_selector_dropdown",
    )

    selected_model: dict = available_models[_model_labels.index(selected_label)]

    # ── Metadata card ────────────────────────────────────────────────────────
    _render_model_metadata_card(selected_model)

    # ── Upload expander (always available) ───────────────────────────────────
    with st.expander("上传新模型"):
        uploaded_file = st.file_uploader(
            "选择 .pt 文件",
            type=["pt"],
            key="model_uploader_extra",
            label_visibility="collapsed",
        )
        if uploaded_file is not None:
            dest_path = models_dir / uploaded_file.name
            _save_uploaded_model(uploaded_file, dest_path)

    return selected_model["path"]


# ── Internal helpers for render_model_selector ──────────────────────────────────

def _render_model_metadata_card(meta: dict) -> None:
    """Render a compact metadata card below the model selector.

    Args:
        meta: Model metadata dict from :func:`get_model_metadata`.
    """
    classes_str = (
        ", ".join(meta.get("class_names", []))
        if meta.get("class_names")
        else "—"
    )
    if len(classes_str) > 80:
        classes_str = classes_str[:77] + "..."

    st.markdown(
        f"""
        <div style="background:#f9fafb;border:1px solid #e5e7eb;
        border-radius:8px;padding:8px 12px;font-size:0.72rem;margin-top:6px;">
            <div style="display:flex;justify-content:space-between;margin-bottom:3px;">
                <span style="color:#6b7280;">类别数</span>
                <span style="color:#1f2937;font-weight:600;">{meta['num_classes']}</span>
            </div>
            <div style="display:flex;justify-content:space-between;margin-bottom:3px;">
                <span style="color:#6b7280;">文件大小</span>
                <span style="color:#1f2937;font-weight:600;">{meta['size_mb']} MB</span>
            </div>
            <div style="margin-top:4px;">
                <span style="color:#6b7280;display:block;margin-bottom:2px;">类别</span>
                <span style="color:#4b5563;font-size:0.65rem;">{classes_str}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _save_uploaded_model(uploaded_file, dest_path: Path) -> None:
    """Persist an uploaded model file to disk and trigger a rerun.

    Args:
        uploaded_file: Streamlit ``UploadedFile`` object.
        dest_path: Destination ``Path`` where the file will be written.
    """
    models_dir = dest_path.parent
    models_dir.mkdir(parents=True, exist_ok=True)

    with open(dest_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    logger.info("Model uploaded and saved to %s", dest_path)
    st.success(f"已保存: {uploaded_file.name}  →  models/")
    st.rerun()

def render_detection_class_filter(
    model: object, key: str = "_detection_class_filter"
) -> list[str] | None:
    """渲染「检测类别」多选控件，返回勾选的中文类别名列表。

    供单张检测/批量巡检等页面使用：用户勾选要保留的缺陷类别，
    推理结果按返回的类别名列表过滤。

    Args:
        model: 已加载的 YOLO 模型实例（可为 None）。
        key: 控件唯一标识，同一页面存在多个筛选器时需分别传入。

    Returns:
        勾选的中文类别名列表；模型不可用或无法读取类别时返回 None（不加过滤）。
    """
    from building_inspector.core.detection import get_model_chinese_class_names

    if model is None:
        return None

    names = get_model_chinese_class_names(model)
    if not names:
        return None

    st.markdown(
        '<p style="font-size:0.72rem;color:#6b7280;text-transform:uppercase;'
        'letter-spacing:0.05em;font-weight:600;margin-bottom:4px;">'
        '检测类别</p>',
        unsafe_allow_html=True,
    )
    # 勾选式选择：类别全部平铺为复选框，不再收进下拉框
    cols = st.columns(2)
    selected: list[str] = []
    for i, name in enumerate(names):
        with cols[i % 2]:
            if st.checkbox(name, value=True, key=f"{key}_{name}"):
                selected.append(name)
    return selected



# ── 检测手段（可见光 / 红外热像 / 超声波）──


def render_detection_mode_selector() -> str:
    """渲染「检测方式」分段控件（可见光 / 红外热像 / 超声波），返回选中的方式名。

    以 session_state["_detection_mode"] 作为唯一真值源（非控件 key），
    控件使用独立 key 并在变化时同步回真值源 + rerun，
    从而使 app.py 能据此自动重新加载该检测方式绑定的模型。
    """
    from building_inspector.core.defect_taxonomy import get_mode_names

    modes = get_mode_names()
    current = st.session_state.get("_detection_mode", modes[0])
    if current not in modes:
        current = modes[0]
    st.session_state["_detection_mode"] = current

    with st.container(key="mode_selector"):
        picked = st.radio(
            "检测方式",
            modes,
            index=modes.index(current),
            horizontal=True,
            label_visibility="collapsed",
            key="_detection_mode_widget",
        )

    picked = picked or current
    if picked != current:
        st.session_state["_detection_mode"] = picked
        st.rerun()
    return current


def get_current_detection_mode() -> str:
    """返回当前选中的检测手段（未初始化时回退为第一个手段）。"""
    from building_inspector.core.defect_taxonomy import get_mode_names

    modes = get_mode_names()
    return st.session_state.get("_detection_mode", modes[0])


def render_defect_taxonomy_panel(mode: str) -> None:
    """渲染指定检测方式的「可检测缺陷」面板（大类 → 细分缺陷）。

    Args:
        mode: 检测方式名（如 "可见光" / "红外热像" / "超声波"）。
    """
    from building_inspector.core.defect_taxonomy import get_categories, get_mode_description

    desc = get_mode_description(mode)
    categories = get_categories(mode)
    if not categories:
        st.info("该检测方式尚未配置可检测缺陷清单。")
        return

    blocks = ""
    for cat, defects in categories.items():
        chips = "".join(
            '<span style="display:inline-block;background:#e6f4ff;color:#1677ff;'
            'border:1px solid #91caff;border-radius:4px;padding:1px 10px;'
            'font-size:0.75rem;margin:2px 6px 2px 0;line-height:1.7;">%s</span>' % d
            for d in defects
        )
        blocks += (
            '<div style="margin-bottom:10px;">'
            '<div style="font-weight:600;color:rgba(0,0,0,0.88);font-size:0.82rem;'
            'margin-bottom:5px;">%s</div>'
            '<div>%s</div></div>' % (cat, chips)
        )

    st.markdown(
        '<div class="ant-card">'
        '<div class="ant-card-title">检测方式：%s —— 可检测缺陷</div>'
        '<div style="color:rgba(0,0,0,0.45);font-size:0.8rem;margin-bottom:10px;">%s</div>'
        '%s</div>' % (mode, desc, blocks),
        unsafe_allow_html=True,
    )
