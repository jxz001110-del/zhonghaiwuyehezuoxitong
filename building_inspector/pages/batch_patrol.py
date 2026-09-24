"""批量巡检 —— 多图片批量检测与统一报告。

功能流程:
  1. 设置参数（置信度阈值、自动生成报告、缩略图显示）
  2. 上传多张图片（上限 MAX_BATCH_SIZE=50）
  3. 逐张处理：解码 缩放 YOLO推理 标注
  4. 进度条实时显示处理状态
  5. 结果汇总：指标卡片 + 逐文件汇总表
  6. 自动生成 PDF 报告 + 缩略图画廊

异常处理: 单张图片处理失败不影响其余图片，失败文件记录在 failed_files 中
"""

from __future__ import annotations

import html
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from building_inspector.config.settings import AppConfig
from building_inspector.core.constants import MAX_BATCH_SIZE
from building_inspector.core.detection import run_inference, annotate_image
from building_inspector.core.image_utils import decode_image_bytes, resize_if_needed
from building_inspector.core.types import Project
from building_inspector.services.analytics import compute_class_counts
from building_inspector.services.project_repository import ProjectRepository
from building_inspector.services.report_generator import get_report_builder
from building_inspector.ui.components import (
    empty_state,
    get_current_detection_mode,
    render_defect_taxonomy_panel,
    page_header,
    render_detection_class_filter,
    render_metric_cards,
)


def render_batch_patrol(
    config: AppConfig,
    model: object,
    model_loaded: bool,
    *,
    project: Project | None = None,
    repo: ProjectRepository | None = None,
) -> None:
    """渲染批量巡检页面。"""
    if project is None:
        empty_state("📁", "请先在左侧「项目中心」选择或创建一个项目。")
        return

    page_header(
        "📚",
        "批量巡检",
        f"当前项目：{project.name} · 上传多张图片，批量检测并生成统一报告",
    )

    render_defect_taxonomy_panel(get_current_detection_mode())

    if not model_loaded:
        st.warning("模型未加载。请将模型权重文件放到 `models/best.pt`。")

    # ── 设置 ──
    with st.expander("批量设置", expanded=False):
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            batch_confidence = st.slider("置信度阈值", 0.1, 0.99, float(config.confidence), 0.05)
        with sc2:
            auto_report = st.checkbox("完成后自动生成报告", value=True)
        with sc3:
            show_thumbs = st.checkbox("显示缩略图画廊", value=True)

    files = st.file_uploader(
        "拖拽或选择多张建筑图片",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        help="选择多张图片进行批量处理",
    )

    if not files:
        return

    if len(files) > MAX_BATCH_SIZE:
        st.error(f"批量上限为 {MAX_BATCH_SIZE} 张，你上传了 {len(files)} 张。")
        st.stop()

    # ── 检测类别多选（多类检测：只保留勾选的类别）──
    selected_classes = render_detection_class_filter(model)

    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:10px;background:rgba(59,130,246,0.08);
    border:1px solid rgba(59,130,246,0.25);border-radius:12px;padding:14px 18px;margin:12px 0;">
    
    <span style="color:#93c5fd;font-weight:500;">{len(files)} 张图片已就绪 · 预计耗时 ~{len(files) * 0.3:.1f}s</span>
    </div>
    """, unsafe_allow_html=True)

    if not st.button("开始批量巡检", type="primary"):
        return

    all_detections = []
    all_annotated: list[np.ndarray] = []
    all_metadata: list[dict] = []
    failed_files: list[str] = []

    bar = st.progress(0)
    status_placeholder = st.empty()

    for i, f in enumerate(files):
        progress_pct = (i + 1) / len(files)
        status_placeholder.markdown(f"""
        <div style="display:flex;align-items:center;gap:12px;padding:10px 0;">
        <div style="width:28px;height:28px;border-radius:50%;background:rgba(59,130,246,0.2);
        display:flex;align-items:center;justify-content:center;font-weight:700;font-size:0.8rem;
        color:#60a5fa;">{i+1}/{len(files)}</div>
        <span style="color:#cbd5e1;font-size:0.9rem;">正在处理 <strong>{html.escape(f.name)}</strong></span>
        </div>""", unsafe_allow_html=True)

        try:
            file_data = f.read()
            b = np.frombuffer(file_data, np.uint8)
            img = cv2.imdecode(b, cv2.IMREAD_COLOR)
            if img is None:
                failed_files.append(f.name)
                st.warning(f"跳过 {html.escape(f.name)}：格式损坏或不支持")
                bar.progress(progress_pct)
                continue

            img, _ = resize_if_needed(img)
            detections = run_inference(model, img, confidence=batch_confidence, iou=config.iou)
            if selected_classes is not None:
                detections = [d for d in detections if d.class_name in selected_classes]
            annotated = annotate_image(img, detections)

            all_detections.extend(detections)
            all_annotated.append(annotated)
            all_metadata.append({
                "文件名": f.name,
                "大小(KB)": f"{len(file_data) / 1024:.1f}",
                "分辨率": f"{img.shape[1]}×{img.shape[0]}",
                "检测数": len(detections),
            })
        except Exception as exc:
            failed_files.append(f.name)
            st.warning(f"跳过 {html.escape(f.name)}：处理失败（{exc}）")

        bar.progress(progress_pct)

    status_placeholder.markdown("""
    <div style="display:flex;align-items:center;gap:10px;padding:8px 0;">
    
    <span style="color:#6ee7b7;font-weight:600;">巡检完成 —— 报告已就绪</span>
    </div>""", unsafe_allow_html=True)

    # ── 结果 ──
    st.markdown("---")
    st.markdown('<h3 style="margin-bottom:1rem;">批量巡检结果</h3>', unsafe_allow_html=True)
    counts = compute_class_counts(all_detections)
    render_metric_cards(counts, len(all_detections))

    st.markdown('<h3 style="margin:1rem 0 0.5rem 0;">逐文件汇总</h3>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(all_metadata), use_container_width=True, hide_index=True)

    success_msg = f"巡检完成：{len(files)} 张图片，检测到 {len(all_detections)} 处损伤"
    if failed_files:
        success_msg += f"（{len(failed_files)} 张跳过）"
    st.success(success_msg)

    # ── 报告 ──
    if auto_report and all_detections:
        report_dir = repo.reports_dir(project.id) if repo is not None else config.report_abs_dir
        builder = get_report_builder(report_dir)
        rpt_path = builder.build(all_detections, all_annotated,
                                 source=f"批量巡检 — {len(files)} 张图片")
        if rpt_path:
            with open(rpt_path, "rb") as f:
                st.download_button(
                    "下载完整巡检报告（PDF）",
                    f.read(), Path(rpt_path).name, "application/pdf", use_container_width=True,
                )

    # ── 缩略图 ──
    if show_thumbs and all_annotated:
        with st.expander(f"检测缩略图（{len(all_annotated)} 张）",
                         expanded=len(all_annotated) <= 8):
            thumbs = all_annotated[:20]
            rows = [thumbs[i : i + 4] for i in range(0, len(thumbs), 4)]
            for row in rows:
                cs = st.columns(4)
                for j, im in enumerate(row):
                    cs[j].image(im, channels="BGR", use_container_width=True)
            if len(all_annotated) > 20:
                st.caption(f"显示前 20 张，共 {len(all_annotated)} 张。")
