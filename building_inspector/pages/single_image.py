"""单张检测 —— 上传建筑图片，即时 AI 损伤分析。

功能流程:
  1. 用户上传建筑图片（JPG/PNG/BMP，最大10MB）
  2. 图片校验（格式魔数 + 尺寸自动缩放）
  3. YOLO 推理检测 标注绘制
  4. 显示原图 vs 检测结果对比
  5. 置信度分布图 + 检测明细表
  6. 操作：生成 PDF 报告 / 下载报告 / 下载标注图片
"""

from __future__ import annotations

import html, io, base64
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from building_inspector.config.settings import AppConfig
from building_inspector.core.detection import run_inference, annotate_image
from building_inspector.core.image_utils import decode_image_bytes, validate_image_bytes, resize_if_needed
from building_inspector.core.types import Project
from building_inspector.services.analytics import compute_class_counts, build_detection_dataframe
from building_inspector.services.project_repository import ProjectRepository
from building_inspector.services.report_generator import get_report_builder
from building_inspector.ui.charts import confidence_bar_chart, render_chart
from building_inspector.ui.components import (
    empty_state,
    get_current_detection_mode,
    render_defect_taxonomy_panel,
    page_header,
    render_detection_class_filter,
    render_metric_cards,
)


def render_single_image(
    config: AppConfig,
    model: object,
    model_loaded: bool,
    *,
    project: Project | None = None,
    repo: ProjectRepository | None = None,
) -> None:
    """渲染单张检测页面。"""
    if project is None:
        empty_state("📁", "请先在左侧「项目中心」选择或创建一个项目。")
        return

    page_header(
        "📷",
        "单张检测",
        f"当前项目：{project.name} · 上传建筑图片，AI 即时分析损伤情况",
    )

    render_defect_taxonomy_panel(get_current_detection_mode())

    if not model_loaded:
        st.warning("模型未加载。请将模型权重文件放到 `models/best.pt`，当前检测结果将为空。")

    uploaded = st.file_uploader(
        "拖拽或选择建筑图片",
        type=["jpg", "jpeg", "png", "bmp"],
        help="支持 JPG、JPEG、PNG、BMP 格式（最大 10 MB）",
    )

    if not uploaded:
        return

    file_bytes = uploaded.read()

    err = validate_image_bytes(file_bytes, uploaded.name)
    if err:
        st.error(err)
        st.stop()

    img = decode_image_bytes(file_bytes)
    if img is None:
        st.error(f"无法解码图片：{html.escape(uploaded.name)}，文件可能已损坏。")
        st.stop()

    img, was_resized = resize_if_needed(img)
    if was_resized:
        st.caption(f"图片已自动缩放至 {img.shape[1]}×{img.shape[0]} 像素以内。")

    # ── 检测类别多选（多类检测：只保留勾选的类别）──
    selected_classes = render_detection_class_filter(model)

    # ── 图片信息 ──
    file_size_kb = len(file_bytes) / 1024
    h, w = img.shape[:2]
    meta_cols = st.columns(4)
    for col, label, value in [
        (meta_cols[0], "文件名", html.escape(uploaded.name)),
        (meta_cols[1], "分辨率", f"{w} × {h}"),
        (meta_cols[2], "文件大小", f"{file_size_kb:.1f} KB"),
        (meta_cols[3], "分析时间", datetime.now().strftime("%H:%M:%S")),
    ]:
        with col:
            st.markdown(
                f'<div style="background:var(--frost);border:1px solid var(--border);'
                f'border-radius:10px;padding:10px 14px;">'
                f'<span style="color:#64748b;font-size:0.7rem;">{label}</span><br>'
                f'<span style="color:#f1f5f9;font-weight:600;font-size:0.85rem;">{value}</span></div>',
                unsafe_allow_html=True,
            )

    # ── 原图 vs 检测结果 ──
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<p style="font-weight:600;font-size:0.85rem;color:#94a3b8;margin-bottom:4px;">原始图片</p>',
                    unsafe_allow_html=True)
        st.image(img, caption=f"来源：{html.escape(uploaded.name)}", channels="BGR", use_container_width=True)
    with c2:
        st.markdown('<p style="font-weight:600;font-size:0.85rem;color:#94a3b8;margin-bottom:4px;">检测结果</p>',
                    unsafe_allow_html=True)
        detections = run_inference(model, img, confidence=config.confidence, iou=config.iou)
        if selected_classes is not None:
            detections = [d for d in detections if d.class_name in selected_classes]
        annotated = annotate_image(img, detections)
        st.image(annotated,
                 caption=f"检测到 {len(detections)} 处损伤" if detections else "未检测到损伤",
                 channels="BGR", use_container_width=True)

    if not detections:
        return

    st.markdown("---")

    # ── 检测详情 ──
    st.markdown('<h3 style="margin-bottom:0.75rem;">置信度分布</h3>', unsafe_allow_html=True)
    conf_chart_df = pd.DataFrame([
        {"Detection": f"#{i+1} - {d.class_name}", "Confidence": d.confidence}
        for i, d in enumerate(detections)
    ])
    if not conf_chart_df.empty:
        render_chart(confidence_bar_chart(conf_chart_df))

    st.markdown('<h3 style="margin-bottom:0.75rem;">检测明细</h3>', unsafe_allow_html=True)
    counts = compute_class_counts(detections)
    render_metric_cards(counts, len(detections))
    st.dataframe(build_detection_dataframe(detections), use_container_width=True, hide_index=True)

    # ── 操作按钮 ──
    st.markdown("<br>", unsafe_allow_html=True)
    col_btn1, col_btn2, col_btn3 = st.columns([2, 2, 3])
    with col_btn1:
        if st.button("生成 PDF 报告", type="primary", use_container_width=True, key="single_pdf"):
            report_dir = repo.reports_dir(project.id) if repo is not None else config.report_abs_dir
            builder = get_report_builder(report_dir)
            rpt_path = builder.build(detections, [annotated], source=uploaded.name)
            if rpt_path:
                st.session_state["last_report_path"] = rpt_path
                st.success(f"报告已生成：{Path(rpt_path).name}")
            else:
                st.error("PDF 报告生成失败。")
    with col_btn2:
        if "last_report_path" in st.session_state:
            rp = st.session_state["last_report_path"]
            if Path(rp).exists():
                with open(rp, "rb") as f:
                    st.download_button("下载报告", f.read(), Path(rp).name,
                                       "application/pdf", use_container_width=True, key="single_dl")
    with col_btn3:
        buf = io.BytesIO()
        buf.write(cv2.imencode(".jpg", annotated)[1].tobytes())
        b64 = base64.b64encode(buf.getvalue()).decode()
        st.markdown(
            f'<a href="data:image/jpeg;base64,{b64}" download="inspection_result.jpg" '
            f'style="text-decoration:none;">'
            f'<button style="width:100%;background:var(--card-bg);border:1px solid var(--border);'
            f'border-radius:10px;padding:0.55rem 1rem;color:#f1f5f9;font-weight:500;'
            f'cursor:pointer;">下载标注图片</button></a>',
            unsafe_allow_html=True,
        )
