"""侧边栏项目选择器 —— 项目中心架构的入口组件。

在侧边栏渲染「当前项目」下拉框，并提供新建 / 删除项目的能力。
当前项目 ID 持久化在 ``st.session_state["_current_project_id"]``，跨页面共享。

组件:
  render_project_selector(repo) —— 渲染选择器并返回当前 Project（无项目返回 None）
  get_current_project(repo)      —— 兜底获取当前 Project（找不到则回退到第一个）
"""

from __future__ import annotations

import streamlit as st

from building_inspector.core.types import Project
from building_inspector.services.project_repository import ProjectRepository


def _labels_and_ids(projects: list[Project]) -> tuple[list[str], list[str]]:
    """拆分为显示标签列表与 ID 列表。"""
    ids = [p.id for p in projects]
    labels = [p.name for p in projects]
    return labels, ids


def render_project_selector(repo: ProjectRepository) -> Project | None:
    """渲染项目选择下拉框 + 新建/删除按钮。

    Args:
        repo: 项目仓库实例。

    Returns:
        当前选中的 ``Project``；若无项目返回 ``None``。
    """
    # ── 无项目时兜底创建默认项目 ──────────────────────────────────────────
    projects = repo.list()
    if not projects:
        projects = [repo.ensure_default()]

    labels, ids = _labels_and_ids(projects)

    # ── 校正当前项目 ID（不存在则回退到第一个）──
    current_id = st.session_state.get("_current_project_id", "")
    if current_id not in ids:
        current_id = ids[0]
        st.session_state["_current_project_id"] = current_id

    current_index = ids.index(current_id)

    # ── 下拉框 ─────────────────────────────────────────────────────────────
    st.markdown(
        '<p style="font-size:0.7rem;color:#64748b;text-transform:uppercase;'
        'letter-spacing:0.05em;font-weight:600;margin-bottom:4px;">📁 项目中心</p>',
        unsafe_allow_html=True,
    )
    selected_label = st.selectbox(
        "当前项目",
        labels,
        index=current_index,
        label_visibility="collapsed",
        key="_project_selector_dropdown",
    )
    current = projects[labels.index(selected_label)]
    st.session_state["_current_project_id"] = current.id

    # 显示当前项目的位置信息（若有）
    if current.location:
        st.markdown(
            f'<p style="font-size:0.68rem;color:#64748b;margin:-8px 0 6px 0;">'
            f'📍 {current.location}</p>',
            unsafe_allow_html=True,
        )

    # ── 新建 / 删除按钮行 ─────────────────────────────────────────────────
    col_new, col_del = st.columns(2)
    with col_new:
        if st.button("➕ 新建项目", key="_new_project_btn"):
            st.session_state["_new_project_open"] = True
    with col_del:
        if st.button("🗑 删除项目", key="_delete_project_btn"):
            st.session_state["_delete_project_open"] = True

    # ── 新建项目输入区 ─────────────────────────────────────────────────────
    if st.session_state.get("_new_project_open"):
        name = st.text_input("项目名称", key="_new_project_name", placeholder="如：中海物业-3号楼外墙巡检")
        location = st.text_input("位置 / 区域", key="_new_project_location", placeholder="如：3号楼外墙")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("创建", key="_create_project_confirm"):
                if name.strip():
                    project = repo.create(name.strip(), location=location.strip())
                    st.session_state["_current_project_id"] = project.id
                    st.session_state["_new_project_open"] = False
                    st.rerun()
                else:
                    st.warning("项目名称不能为空")
        with c2:
            if st.button("取消", key="_new_project_cancel"):
                st.session_state["_new_project_open"] = False
                st.rerun()

    # ── 删除项目确认区 ─────────────────────────────────────────────────────
    if st.session_state.get("_delete_project_open"):
        st.warning(f"确认删除项目「{current.name}」？该操作不可撤销。")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("确认删除", key="_delete_project_confirm"):
                repo.delete(current.id)
                remaining = repo.list()
                st.session_state["_current_project_id"] = remaining[0].id if remaining else ""
                st.session_state["_delete_project_open"] = False
                st.rerun()
        with c2:
            if st.button("取消", key="_delete_project_cancel"):
                st.session_state["_delete_project_open"] = False
                st.rerun()

    return current


def get_current_project(repo: ProjectRepository) -> Project | None:
    """根据 session 中的 ID 返回当前项目，找不到则回退到第一个并写回 session。

    Args:
        repo: 项目仓库实例。

    Returns:
        当前项目；无任何项目时返回 ``None``。
    """
    projects = repo.list()
    if not projects:
        return None

    current_id = st.session_state.get("_current_project_id", "")
    for project in projects:
        if project.id == current_id:
            return project

    first = projects[0]
    st.session_state["_current_project_id"] = first.id
    return first
