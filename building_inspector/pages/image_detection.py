"""图片检测 —— 上传图片自动识别单张 / 批量，支持可见光 / 红外热像 / 超声波。

合并原「单张检测」与「批量巡检」两个页面：
  - 上传 1 张 → 单张流程（原图/标注图对比 + 置信度分布 + 明细表 + PDF）
  - 上传多张 → 批量流程（进度条 + 汇总表 + 自动报告 + 缩略图画廊）

页面顶部可选择检测方式（可见光 / 红外热像 / 超声波），并展示该方式可检测的缺陷清单。
检测方式切换后由 app.py 自动加载对应模型。
"""

from __future__ import annotations

import base64
import html
import io
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from building_inspector.config.settings import AppConfig
from building_inspector.core.detection import run_inference, annotate_image
from building_inspector.core.image_utils import (
    decode_image_bytes,
    validate_image_bytes,
    resize_if_needed,
)
from building_inspector.core.types import Project
from building_inspector.services.analytics import (
    compute_class_counts,
    build_detection_dataframe,
)
from building_inspector.services.project_repository import ProjectRepository
from building_inspector.services.report_generator import get_report_builder
from building_inspector.ui.charts import confidence_bar_chart, render_chart
from building_inspector.ui.components import (
    empty_state,
    page_header,
    render_defect_taxonomy_panel,
    render_detection_class_filter,
    render_detection_mode_selector,
    render_metric_cards,
)


_SUPPORTED_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")


class _LocalImage:
    """把本地文件夹中扫描到的图片包装成 file_uploader 兼容对象（name + read）。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.name = path.name

    def read(self) -> bytes:
        return self.path.read_bytes()


def render_image_detection(
    config: AppConfig,
    model: object,
    model_loaded: bool,
    *,
    project: Project | None = None,
    repo: ProjectRepository | None = None,
) -> None:
    """渲染图片检测页面（单张 / 批量自适应）。"""
    if project is None:
        empty_state("", "请先在左侧「项目中心」选择或创建一个项目。")
        return

    page_header(
        "",
        "图片检测",
        f"当前项目：{project.name} · 上传 1 张执行单张检测，上传多张自动批量巡检",
    )

    # ── 检测方式选择（可见光 / 红外热像 / 超声波）+ 可检测缺陷清单 ──
    mode = render_detection_mode_selector()
    render_defect_taxonomy_panel(mode)

    if not model_loaded:
        st.warning(
            f"「{mode}」检测方式当前未加载模型，检测结果将为空。"
            f"请将对应模型权重放入 models/ 目录。"
        )

    # ── 上传（单张 / 批量共用）──
    files = st.file_uploader(
        "拖拽或选择建筑图片（1 张为单张检测，多张自动批量巡检）",
        type=["jpg", "jpeg", "png", "bmp"],
        accept_multiple_files=True,
        help="支持 JPG / JPEG / PNG / BMP，数量不限",
    )

    # ── 或直接指定本地文件夹，批量检测目录内全部图片 ──
    folder_path = st.text_input(
        "或填写本地图片文件夹路径（批量检测该目录下所有图片）",
        placeholder=r"例如：D:\photos\2026-11-12",
        help="指定文件夹后无需逐张上传，扫描到多少张就检测多少张。",
    ).strip()

    if folder_path:
        folder = Path(folder_path).expanduser()
        if not folder.is_dir():
            st.error(f"文件夹不存在：{folder}")
            return
        found = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in _SUPPORTED_SUFFIXES
        )
        if not found:
            st.warning(f"该文件夹下没有支持的图片：{folder}")
            return
        files = [_LocalImage(p) for p in found]
        st.caption(f"已从文件夹扫描到 {len(files)} 张图片。")

    if not files:
        return

    # ── 检测类别多选（多类检测：只保留勾选的类别）──
    selected_classes = render_detection_class_filter(model)

    if len(files) == 1:
        _render_single(config, model, files[0], selected_classes, project, repo)
    else:
        _render_batch(config, model, files, selected_classes, project, repo)


# ═══════════════════════════════════════════════════════════════════════════════
# 单张流程
# ═══════════════════════════════════════════════════════════════════════════════

def _render_single(
    config: AppConfig,
    model: object,
    uploaded,
    selected_classes: list[str] | None,
    project: Project,
    repo: ProjectRepository | None,
) -> None:
    """单张图片：原图 vs 检测结果对比 + 置信度分布 + 明细表 + 报告下载。"""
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

    # ── 图片信息 ──
    h, w = img.shape[:2]
    meta_cols = st.columns(4)
    for col, label, value in [
        (meta_cols[0], "文件名", html.escape(uploaded.name)),
        (meta_cols[1], "分辨率", f"{w} × {h}"),
        (meta_cols[2], "文件大小", f"{len(file_bytes) / 1024:.1f} KB"),
        (meta_cols[3], "分析时间", datetime.now().strftime("%H:%M:%S")),
    ]:
        with col:
            st.markdown(
                f'<div class="ant-card" style="padding:10px 14px;margin-bottom:0;">'
                f'<span style="color:rgba(0,0,0,0.45);font-size:0.72rem;">{label}</span><br>'
                f'<span style="color:rgba(0,0,0,0.88);font-weight:600;font-size:0.85rem;">'
                f'{value}</span></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # ── 原图 vs 检测结果 ──
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            '<p style="font-weight:600;font-size:0.85rem;color:rgba(0,0,0,0.65);'
            'margin-bottom:4px;">原始图片</p>',
            unsafe_allow_html=True,
        )
        st.image(img, caption=f"来源：{html.escape(uploaded.name)}",
                 channels="BGR", use_container_width=True)
    with c2:
        st.markdown(
            '<p style="font-weight:600;font-size:0.85rem;color:rgba(0,0,0,0.65);'
            'margin-bottom:4px;">检测结果</p>',
            unsafe_allow_html=True,
        )
        detections = run_inference(model, img, confidence=config.confidence, iou=config.iou)
        if selected_classes is not None:
            detections = [d for d in detections if d.class_name in selected_classes]
        annotated = annotate_image(img, detections)
        st.image(
            annotated,
            caption=f"检测到 {len(detections)} 处损伤" if detections else "未检测到损伤",
            channels="BGR",
            use_container_width=True,
        )

    if not detections:
        return

    st.markdown("---")

    # ── 置信度分布 ──
    st.markdown('<h3 style="margin-bottom:0.75rem;">置信度分布</h3>', unsafe_allow_html=True)
    conf_chart_df = pd.DataFrame([
        {"Detection": f"#{i + 1} - {d.class_name}", "Confidence": d.confidence}
        for i, d in enumerate(detections)
    ])
    if not conf_chart_df.empty:
        render_chart(confidence_bar_chart(conf_chart_df))

    # ── 检测明细 ──
    st.markdown('<h3 style="margin-bottom:0.75rem;">检测明细</h3>', unsafe_allow_html=True)
    counts = compute_class_counts(detections)
    render_metric_cards(counts, len(detections))
    st.dataframe(build_detection_dataframe(detections),
                 use_container_width=True, hide_index=True)

    # ── 操作按钮 ──
    st.markdown("<br>", unsafe_allow_html=True)
    col_btn1, col_btn2, col_btn3 = st.columns([2, 2, 3])
    with col_btn1:
        if st.button("生成 PDF 报告", type="primary",
                     use_container_width=True, key="img_pdf"):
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
                                       "application/pdf", use_container_width=True,
                                       key="img_dl")
    with col_btn3:
        buf = io.BytesIO()
        buf.write(cv2.imencode(".jpg", annotated)[1].tobytes())
        b64 = base64.b64encode(buf.getvalue()).decode()
        st.markdown(
            f'<a href="data:image/jpeg;base64,{b64}" download="inspection_result.jpg" '
            f'style="text-decoration:none;">'
            f'<button style="width:100%;background:#ffffff;border:1px solid #d9d9d9;'
            f'border-radius:6px;padding:0.5rem 1rem;color:rgba(0,0,0,0.88);font-weight:400;'
            f'cursor:pointer;">下载标注图片</button></a>',
            unsafe_allow_html=True,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# 批量流程
# ═══════════════════════════════════════════════════════════════════════════════

def _render_batch(
    config: AppConfig,
    model: object,
    files: list,
    selected_classes: list[str] | None,
    project: Project,
    repo: ProjectRepository | None,
) -> None:
    """多张图片：进度条 + 汇总表 + 自动 PDF 报告 + 缩略图画廊。"""
    # ── 设置 ──
    with st.expander("批量设置", expanded=False):
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            batch_confidence = st.slider("置信度阈值", 0.1, 0.99,
                                         float(config.confidence), 0.05)
        with sc2:
            auto_report = st.checkbox("完成后自动生成报告", value=True)
        with sc3:
            show_thumbs = st.checkbox("显示缩略图画廊", value=True)

    st.markdown(
        f'<div class="ant-card" style="background:#e6f4ff;border-color:#91caff;">'
        f'<span style="color:#1677ff;font-weight:500;">{len(files)} 张图片已就绪'
        f' · 预计耗时 ~{len(files) * 0.3:.1f}s</span></div>',
        unsafe_allow_html=True,
    )

    if not st.button("开始批量检测", type="primary"):
        return

    all_detections = []
    all_annotated: list[np.ndarray] = []
    all_metadata: list[dict] = []
    failed_files: list[str] = []

    bar = st.progress(0)
    status_placeholder = st.empty()

    for i, f in enumerate(files):
        progress_pct = (i + 1) / len(files)
        status_placeholder.markdown(
            f'<div style="padding:10px 0;color:rgba(0,0,0,0.65);font-size:0.9rem;">'
            f'正在处理 <strong>{html.escape(f.name)}</strong>'
            f'<span style="color:rgba(0,0,0,0.45);"> （{i + 1}/{len(files)}）</span></div>',
            unsafe_allow_html=True,
        )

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

    status_placeholder.markdown(
        '<div style="padding:8px 0;color:#52c41a;font-weight:600;">'
        '检测完成 —— 报告已就绪</div>',
        unsafe_allow_html=True,
    )

    # ── 结果 ──
    st.markdown("---")
    st.markdown('<h3 style="margin-bottom:1rem;">批量检测结果</h3>', unsafe_allow_html=True)
    counts = compute_class_counts(all_detections)
    render_metric_cards(counts, len(all_detections))

    st.markdown('<h3 style="margin:1rem 0 0.5rem 0;">逐文件汇总</h3>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(all_metadata), use_container_width=True, hide_index=True)

    success_msg = f"检测完成：{len(files)} 张图片，检测到 {len(all_detections)} 处损伤"
    if failed_files:
        success_msg += f"（{len(failed_files)} 张跳过）"
    st.success(success_msg)

    # ── 报告 ──
    if auto_report and all_detections:
        report_dir = repo.reports_dir(project.id) if repo is not None else config.report_abs_dir
        builder = get_report_builder(report_dir)
        rpt_path = builder.build(all_detections, all_annotated,
                                 source=f"批量检测 — {len(files)} 张图片")
        if rpt_path:
            with open(rpt_path, "rb") as f:
                st.download_button(
                    "下载完整检测报告（PDF）",
                    f.read(), Path(rpt_path).name, "application/pdf",
                    use_container_width=True,
                )

    # ── 缩略图 ──
    if show_thumbs and all_annotated:
        with st.expander(f"检测缩略图（{len(all_annotated)} 张）",
                         expanded=len(all_annotated) <= 8):
            thumbs = all_annotated[:20]
            rows = [thumbs[i:i + 4] for i in range(0, len(thumbs), 4)]
            for row in rows:
                cs = st.columns(4)
                for j, im in enumerate(row):
                    cs[j].image(im, channels="BGR", use_container_width=True)
            if len(all_annotated) > 20:
                st.caption(f"显示前 20 张，共 {len(all_annotated)} 张。")
