"""数据分析 —— 检测趋势、类别分布与建筑健康度洞察。

页面布局:
  1. 筛选器（时间范围 + 类别多选）
  2. 第一行：趋势折线图 + 类别分布环形图
  3. 第二行：置信度分布直方图 + 各位置损伤排行条形图
  4. 汇总统计卡片（累计检测、平均置信度、覆盖楼栋、高置信度占比）
"""

from __future__ import annotations

import streamlit as st

from building_inspector.config.settings import AppConfig
from building_inspector.services.demo_data import DemoDataProvider, generate_trend_data
from building_inspector.ui.charts import (
    line_chart,
    donut_chart,
    confidence_histogram,
    horizontal_bar_chart,
    render_chart,
)
from building_inspector.ui.components import page_header


def render_analytics(config: AppConfig, model_loaded: bool, demo: DemoDataProvider) -> None:
    """渲染数据分析页面。"""
    page_header("📊", "数据分析", "检测趋势、类别分布、建筑健康度等全面洞察")

    # ── 筛选器 ──
    ac1, ac2, _ = st.columns([2, 2, 3])
    with ac1:
        date_range = st.selectbox(
            "时间范围", ["最近7天", "最近30天", "最近90天", "全部"], index=1,
        )
    with ac2:
        class_filter = st.multiselect(
            "类别筛选", ["裂缝", "脱皮", "醉酒行人", "入侵人员"],
            default=["裂缝", "脱皮", "醉酒行人", "入侵人员"],
        )

    days_map = {"最近7天": 7, "最近30天": 30, "最近90天": 90, "全部": 365}
    n_days = days_map[date_range]
    trend_df = generate_trend_data(n_days).tail(n_days)

    st.markdown("---")

    # ── 第一行：趋势图 + 饼图 ──
    r1c1, r1c2 = st.columns([3, 2])
    with r1c1:
        st.markdown('<h3 style="margin-bottom:0.25rem;">📈 检测趋势</h3>', unsafe_allow_html=True)
        render_chart(line_chart(trend_df))

    with r1c2:
        st.markdown('<h3 style="margin-bottom:0.25rem;">🍩 类别分布</h3>', unsafe_allow_html=True)
        class_dist = demo.class_distribution
        filtered_dist = {k: v for k, v in class_dist.items() if k in class_filter} or class_dist
        render_chart(donut_chart(filtered_dist))

    st.markdown("---")

    # ── 第二行：置信度直方图 + 位置排行 ──
    r2c1, r2c2 = st.columns([1, 1])
    with r2c1:
        st.markdown('<h3 style="margin-bottom:0.25rem;">📊 置信度分布</h3>', unsafe_allow_html=True)
        render_chart(confidence_histogram(demo.confidence_samples, class_filter=class_filter))

    with r2c2:
        st.markdown('<h3 style="margin-bottom:0.25rem;">🏢 各位置损伤排行</h3>', unsafe_allow_html=True)
        loc_df = demo.location_data
        loc_melted = loc_df.melt(id_vars="location", var_name="类别", value_name="数量")
        if class_filter:
            loc_melted = loc_melted[loc_melted["类别"].isin(class_filter)]
        fig_bar = horizontal_bar_chart(loc_melted, x="数量", y="location", color="类别")
        render_chart(fig_bar)

    st.markdown("---")

    # ── 汇总统计 ──
    st.markdown('<h3 style="margin-bottom:0.5rem;">📋 汇总统计</h3>', unsafe_allow_html=True)
    total_demo = sum(class_dist.values())
    avg_conf = demo.confidence_samples["confidence"].mean()
    high_conf_count = int((demo.confidence_samples["confidence"] > 0.8).sum())

    sc = st.columns(4)
    sc[0].metric("累计检测（全部）", str(total_demo), delta="较前期 +8%")
    sc[1].metric("平均置信度", f"{avg_conf:.1%}", delta="+1.5%")
    sc[2].metric("受影响楼栋", "6/6", delta="100% 覆盖")
    sc[3].metric("高置信度（>80%）", str(high_conf_count),
                 delta=f"{high_conf_count / total_demo:.0%} 占比")
