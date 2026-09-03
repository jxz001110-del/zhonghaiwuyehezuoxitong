"""报告存档 —— 搜索、筛选、管理历史巡检报告。

页面功能:
  1. 四维筛选器（关键词搜索 + 严重程度多选 + 排序方式 + 时间范围）
  2. 统计栏（找到报告数、总大小、累计损伤数）
  3. 批量操作（下载全部筛选结果、刷新）
  4. 报告表格（编号、日期、位置、图片数、损伤数、严重程度、大小、巡检员）
  5. 逐报告详情（下载/预览按钮 + 元数据卡片）

数据流: 项目 reports/ 目录下的真实 PDF 文件 → 筛选 → 排序 → 展示
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import streamlit as st

from building_inspector.config.settings import AppConfig
from building_inspector.core.types import Project
from building_inspector.services.demo_data import DemoDataProvider
from building_inspector.services.project_repository import ProjectRepository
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
    project: Project | None = None,
    repo: ProjectRepository | None = None,
) -> None:
    """渲染报告存档页面。"""
    if project is None:
        empty_state("📁", "尚未选择项目，请先在左侧「项目中心」创建或选择一个项目。")
        return

    subtitle = f"当前项目：{project.name}"
    if project.location:
        subtitle += f" · {project.location}"
    page_header("📁", "报告存档", subtitle)

    # ── 列出当前项目 reports/ 目录下的真实 PDF 文件 ──
    reports: list[dict] = []
    if repo is not None:
        reports_dir = repo.reports_dir(project.id)
        if reports_dir.exists():
            for pdf_path in reports_dir.glob("*.pdf"):
                stat = pdf_path.stat()
                reports.append({
                    "id": pdf_path.stem,
                    "filename": pdf_path.name,
                    "date": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
                    "location": project.location,
                    "images": 0,
                    "damages": 0,
                    "severity": "未知",
                    "size_kb": round(stat.st_size / 1024, 1),
                    "inspector": "—",
                })
            reports.sort(key=lambda e: e["date"], reverse=True)

    if not reports:
        empty_state("📁", "本项目暂无报告，去「单张检测」或「批量巡检」生成一份吧")
        return

    # ── 筛选器 ──
    fc1, fc2, fc3, fc4 = st.columns([2, 2, 1.5, 2])
    with fc1:
        search_query = st.text_input("🔍 搜索编号或文件名", placeholder="例如：report_2026 或 报告")
    with fc2:
        severity_filter = st.multiselect("严重程度", ["严重", "一般", "良好", "未知"],
                                         default=["严重", "一般", "良好", "未知"])
    with fc3:
        sort_by = st.selectbox("排序方式", [
            "日期（最新）", "日期（最早）", "大小（大）", "大小（小）",
        ])
    with fc4:
        date_range_filter = st.selectbox("时间范围", [
            "全部", "最近7天", "最近30天", "本月", "上月",
        ])

    # ── 应用筛选 ──
    filtered = list(reports)
    if search_query:
        q = search_query.lower()
        filtered = [e for e in filtered
                    if q in e["id"].lower() or q in e["filename"].lower()]
    if severity_filter:
        filtered = [e for e in filtered if e["severity"] in severity_filter]

    now = datetime.now()
    if date_range_filter == "最近7天":
        cutoff = now - timedelta(days=7)
        filtered = [e for e in filtered if datetime.strptime(e["date"], "%Y-%m-%d %H:%M") >= cutoff]
    elif date_range_filter == "最近30天":
        cutoff = now - timedelta(days=30)
        filtered = [e for e in filtered if datetime.strptime(e["date"], "%Y-%m-%d %H:%M") >= cutoff]
    elif date_range_filter == "本月":
        filtered = [e for e in filtered
                    if datetime.strptime(e["date"], "%Y-%m-%d %H:%M").month == now.month]
    elif date_range_filter == "上月":
        lm = now.replace(day=1) - timedelta(days=1)
        filtered = [e for e in filtered
                    if datetime.strptime(e["date"], "%Y-%m-%d %H:%M").month == lm.month]

    # ── 排序 ──
    sort_key_map = {
        "日期（最新）": ("date", True),
        "日期（最早）": ("date", False),
        "大小（大）": ("size_kb", True),
        "大小（小）": ("size_kb", False),
    }
    key, reverse = sort_key_map.get(sort_by, ("date", True))
    filtered = sorted(filtered, key=lambda x: x[key], reverse=reverse)

    # ── 统计栏 ──
    st.markdown("---")
    sc = st.columns(3)
    sc[0].metric("找到报告", str(len(filtered)), delta=f"共 {len(reports)} 份存档")
    sc[1].metric("总大小",
                 f"{sum(e['size_kb'] for e in filtered) / 1024:.1f} MB"
                 if sum(e['size_kb'] for e in filtered) > 1024
                 else f"{sum(e['size_kb'] for e in filtered):.0f} KB")
    sc[2].metric("累计损伤数", str(sum(e["damages"] for e in filtered)))

    # ── 批量操作 ──
    if filtered:
        bc1, bc2, _ = st.columns([2, 1, 4])
        with bc1:
            if st.button("📥 下载全部筛选结果（模拟）", use_container_width=True):
                st.info(f"将下载 {len(filtered)} 份报告的 ZIP 压缩包。此功能需服务端实现。")
        with bc2:
            st.button("🔄 刷新", use_container_width=True)

    st.markdown("---")

    # ── 报告表格 ──
    if not filtered:
        empty_state("📭", "没有匹配筛选条件的报告，请尝试调整搜索条件。")
        return

    st.markdown(f'<p style="color:#94a3b8;font-size:0.85rem;margin-bottom:8px;">显示 {len(filtered)} 份报告</p>',
                unsafe_allow_html=True)

    table_df = pd.DataFrame(filtered)
    table_display = table_df[["id", "date", "location", "images", "damages", "severity", "size_kb", "inspector"]].copy()
    table_display.columns = ["编号", "日期", "位置", "图片", "损伤数", "严重程度", "大小(KB)", "巡检员"]
    table_display["严重程度"] = table_display["严重程度"].apply(severity_badge)

    st.dataframe(
        table_display, use_container_width=True, hide_index=True,
        height=min(500, 38 * len(filtered) + 38),
        column_config={
            "编号": st.column_config.TextColumn(width="small"),
            "日期": st.column_config.TextColumn(width="medium"),
            "位置": st.column_config.TextColumn(width="medium"),
            "损伤数": st.column_config.ProgressColumn(min_value=0, max_value=50, format="%d", width="small"),
        },
    )

    # ── 逐报告详情 ──
    with st.expander("📄 报告详情与操作", expanded=False):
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
                · {entry['images']} 张图片 · {entry['damages']} 处损伤 · {entry['size_kb']} KB · {entry['inspector']}</span>
                </div>""", unsafe_allow_html=True)
            with dc2:
                st.button("⬇ 下载", key=f"dl_{entry['id']}", use_container_width=True)
            with dc3:
                st.button("👁 预览", key=f"pv_{entry['id']}", use_container_width=True)
