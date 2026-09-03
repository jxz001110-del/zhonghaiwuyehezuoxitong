"""仪表盘 —— 系统健康总览与近期活动。

页面布局（由上到下）:
  1. 系统状态卡片 ×5（检测总数、平均置信度、近期巡检、严重告警、模型状态）
  2. 图表行（检测趋势面积图 + 类别分布环形图）
  3. 快捷操作 + 最近巡检记录表
  4. 底部统计（监控楼栋数、已处理图片、已生成报告、系统运行天数）
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from building_inspector.config.settings import AppConfig
from building_inspector.core.types import Project
from building_inspector.services.demo_data import DemoDataProvider
from building_inspector.services.project_repository import ProjectRepository
from building_inspector.ui.charts import area_chart, donut_chart, render_chart
from building_inspector.ui.components import empty_state, page_header, severity_badge


def render_dashboard(
    config: AppConfig,
    model_loaded: bool,
    demo: DemoDataProvider,
    *,
    project: Project | None = None,
    repo: ProjectRepository | None = None,
) -> None:
    """渲染仪表盘页面 —— 以当前项目为主语的健康总览、关键图表、快捷入口与巡检记录。"""
    if project is None:
        page_header("🏠", "仪表盘", "实时物业巡检概览与系统健康状态")
        empty_state("📭", "尚未选择项目。请在左侧「项目中心」创建或选择一个项目后查看仪表盘。")
        return

    _ = repo  # 本页面暂无持久化输出，报告目录能力由其他页面使用

    location = project.location or "未设置巡检位置"
    page_header("🏠", "仪表盘", f"{project.name} · 实时巡检概览与系统健康状态")

    # ── 项目信息 banner（以当前项目为主语）──
    st.markdown(
        f"""
        <div style="display:flex;align-items:center;gap:10px;background:rgba(59,130,246,0.08);
        border:1px solid rgba(59,130,246,0.25);border-radius:12px;padding:12px 18px;margin:12px 0 4px 0;">
            <span style="font-size:1.4rem;">📁</span>
            <div>
                <div style="font-weight:700;color:#f1f5f9;font-size:0.95rem;">{project.name}</div>
                <div style="color:#93c5fd;font-size:0.78rem;">📍 {location}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── 第一行：5个系统状态卡片（均来自当前项目的 demo 数据）──
    class_dist = demo.class_distribution
    total_detections = sum(class_dist.values())
    avg_conf = demo.confidence_samples["confidence"].mean()
    recent = demo.recent_inspections
    high_severity = sum(1 for r in recent if r["severity"] == "严重")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("🔍 检测总数", str(total_detections), delta="本周 +12")
    c2.metric("📊 平均置信度", f"{avg_conf:.1%}", delta="+2.3%")
    c3.metric("📋 近期巡检", str(len(recent)), delta="最近72小时")
    c4.metric("⚠️ 严重告警", str(high_severity),
              delta="较上周 -1" if high_severity > 0 else "一切正常")
    c5.metric("🤖 模型状态", "就绪" if model_loaded else "演示",
              delta="YOLO 可用" if model_loaded else "无权重文件")
    st.markdown("---")

    # ── 第二行：图表 ──
    chart_col1, chart_col2 = st.columns([3, 2])
    with chart_col1:
        st.markdown('<h3 style="margin-bottom:0.5rem;">📈 检测趋势（近30天）</h3>', unsafe_allow_html=True)
        render_chart(area_chart(demo.trend_data), static=True)

    with chart_col2:
        st.markdown('<h3 style="margin-bottom:0.5rem;">🥧 类别分布</h3>', unsafe_allow_html=True)
        render_chart(donut_chart(class_dist), static=True)
    st.markdown("---")

    # ── 第三行：快捷操作 + 最近巡检表 ──
    action_col, table_col = st.columns([1, 3])
    with action_col:
        st.markdown('<h3 style="margin-bottom:0.75rem;">⚡ 快捷操作</h3>', unsafe_allow_html=True)
        for label, target in [
            ("📷 新建单张检测", "📷 单张检测"),
            ("📚 启动批量巡检", "📚 批量巡检"),
            ("🎥 打开实时监控", "🎥 实时监控"),
            ("📊 查看数据分析", "📊 数据分析"),
            ("📁 浏览报告存档", "📁 报告存档"),
        ]:
            if st.button(label, use_container_width=True, key=f"qa_{target}"):
                st.session_state["_page"] = target
                st.rerun()

    with table_col:
        st.markdown('<h3 style="margin-bottom:0.5rem;">📋 最近巡检记录</h3>', unsafe_allow_html=True)
        df = pd.DataFrame(recent)
        df.columns = ["时间", "位置", "巡检员", "损伤数", "严重程度", "图片数"]
        df["严重程度"] = df["严重程度"].apply(severity_badge)
        st.dataframe(df, use_container_width=True, hide_index=True, height=280)

    # ── 第四行：底部统计（均来自当前项目的 demo 数据）──
    st.markdown("---")
    report_entries = demo.report_entries
    monitored_buildings = len(demo.location_data)
    total_images = sum(e["images"] for e in report_entries)
    total_reports = len(report_entries)

    fc = st.columns(4)
    fc[0].markdown(f'<p style="color:#64748b;font-size:0.75rem;">🏢 监控楼栋</p><p style="font-weight:700;font-size:1.2rem;">{monitored_buildings}</p>', unsafe_allow_html=True)
    fc[1].markdown(f'<p style="color:#64748b;font-size:0.75rem;">📸 已处理图片</p><p style="font-weight:700;font-size:1.2rem;">{total_images:,}</p>', unsafe_allow_html=True)
    fc[2].markdown(f'<p style="color:#64748b;font-size:0.75rem;">📄 已生成报告</p><p style="font-weight:700;font-size:1.2rem;">{total_reports}</p>', unsafe_allow_html=True)
    fc[3].markdown('<p style="color:#64748b;font-size:0.75rem;">⏱ 系统运行</p><p style="font-weight:700;font-size:1.2rem;">47 天</p>', unsafe_allow_html=True)
