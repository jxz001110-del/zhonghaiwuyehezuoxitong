"""Single Image Detection — upload and analyze one building image."""

from __future__ import annotations

import html
import io
import base64
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from building_inspector.config.settings import AppConfig
from building_inspector.core.constants import CLASS_NAME_TO_CSS_COLOR, CLASS_NAME_TO_ICON
from building_inspector.core.detection import run_inference, annotate_image
from building_inspector.core.image_utils import decode_image_bytes, validate_image_bytes, resize_if_needed
from building_inspector.services.analytics import compute_class_counts, build_detection_dataframe
from building_inspector.services.report_generator import get_report_builder
from building_inspector.ui.charts import confidence_bar_chart, render_chart
from building_inspector.ui.components import page_header, render_metric_cards


def render_single_image(
    config: AppConfig,
    model: object,
    model_loaded: bool,
) -> None:
    """Render the Single Image Detection page.

    Args:
        config: Validated application configuration.
        model: Loaded YOLO model (may be None).
        model_loaded: Whether the model is active (explicit flag for UI).
    """
    page_header("📷", "Single Image Detection",
                "Upload an image for instant AI-powered damage analysis with metadata & sharing")

    if not model_loaded:
        st.warning("⚠️ AI model not loaded. Place model weights at `models/best.pt` to enable detection. "
                   "Current results will be empty.")

    uploaded = st.file_uploader(
        "Drag and drop a building image here",
        type=["jpg", "jpeg", "png", "bmp"],
        help="Supports JPG, JPEG, PNG, BMP formats (max 10 MB)",
    )

    if not uploaded:
        return

    file_bytes = uploaded.read()

    # Validate
    err = validate_image_bytes(file_bytes, uploaded.name)
    if err:
        st.error(err)
        st.stop()

    img = decode_image_bytes(file_bytes)
    if img is None:
        st.error(f"Cannot decode image: {html.escape(uploaded.name)}. The file may be corrupt.")
        st.stop()

    img, was_resized = resize_if_needed(img)
    if was_resized:
        st.caption(f"Image auto-resized to fit within {img.shape[1]}x{img.shape[0]} pixels.")

    # ── Metadata display ──
    file_size_kb = len(file_bytes) / 1024
    h, w = img.shape[:2]
    meta_cols = st.columns(4)
    for col, label, value in [
        (meta_cols[0], "📄 Filename", html.escape(uploaded.name)),
        (meta_cols[1], "📐 Resolution", f"{w} x {h}"),
        (meta_cols[2], "💾 File Size", f"{file_size_kb:.1f} KB"),
        (meta_cols[3], "⏰ Analyzed", datetime.now().strftime("%H:%M:%S")),
    ]:
        with col:
            st.markdown(
                f'<div style="background:var(--frost);border:1px solid var(--border);'
                f'border-radius:10px;padding:10px 14px;">'
                f'<span style="color:#64748b;font-size:0.7rem;">{label}</span><br>'
                f'<span style="color:#f1f5f9;font-weight:600;font-size:0.85rem;">{value}</span></div>',
                unsafe_allow_html=True,
            )

    # ── Side-by-side images ──
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<p style="font-weight:600;font-size:0.85rem;color:#94a3b8;margin-bottom:4px;">📥 Original</p>',
                    unsafe_allow_html=True)
        st.image(img, caption=f"Source: {html.escape(uploaded.name)}", channels="BGR", use_container_width=True)
    with c2:
        st.markdown('<p style="font-weight:600;font-size:0.85rem;color:#94a3b8;margin-bottom:4px;">🔍 Detection</p>',
                    unsafe_allow_html=True)
        detections = run_inference(model, img, confidence=config.confidence, iou=config.iou)
        annotated = annotate_image(img, detections)
        st.image(annotated,
                 caption=f"Detected: {len(detections)} damage(s)" if detections else "No damage detected",
                 channels="BGR", use_container_width=True)

    if not detections:
        return

    st.markdown("---")

    # ── Detection results ──
    st.markdown('<h3 style="margin-bottom:0.75rem;">📊 Detection Confidence Distribution</h3>', unsafe_allow_html=True)
    conf_data = build_detection_dataframe(detections)
    chart_data = conf_data.rename(columns={"#": "Detection", "Confidence": "Confidence_str"})
    # Build proper DataFrame for confidence bar
    conf_chart_df = np.array([(f"#{i+1} - {d.class_name}", d.confidence) for i, d in enumerate(detections)],
                              dtype=[("Detection", "U50"), ("Confidence", "f8")])
    import pandas as pd
    conf_chart_df = pd.DataFrame(conf_chart_df)
    if not conf_chart_df.empty:
        fig_conf = confidence_bar_chart(conf_chart_df)
        render_chart(fig_conf)

    st.markdown('<h3 style="margin-bottom:0.75rem;">📋 Detection Breakdown</h3>', unsafe_allow_html=True)
    counts = compute_class_counts(detections)
    render_metric_cards(counts, len(detections))
    st.dataframe(build_detection_dataframe(detections), use_container_width=True, hide_index=True)

    # ── Action buttons ──
    st.markdown("<br>", unsafe_allow_html=True)
    col_btn1, col_btn2, col_btn3 = st.columns([2, 2, 3])
    with col_btn1:
        if st.button("📥 Generate PDF Report", type="primary", use_container_width=True, key="single_pdf"):
            builder = get_report_builder(config.report_abs_dir)
            rpt_path = builder.build(detections, [annotated], source=uploaded.name)
            if rpt_path:
                st.session_state["last_report_path"] = rpt_path
                st.success(f"Report generated: {Path(rpt_path).name}")
            else:
                st.error("Failed to generate PDF report.")
    with col_btn2:
        if "last_report_path" in st.session_state:
            rp = st.session_state["last_report_path"]
            if Path(rp).exists():
                with open(rp, "rb") as f:
                    st.download_button("⬇ Download Report", f.read(), Path(rp).name,
                                       "application/pdf", use_container_width=True, key="single_dl")
    with col_btn3:
        buf = io.BytesIO()
        cv2.imencode(".jpg", annotated)[1].tofile(buf)
        b64 = base64.b64encode(buf.getvalue()).decode()
        st.markdown(
            f'<a href="data:image/jpeg;base64,{b64}" download="inspection_result.jpg" '
            f'style="text-decoration:none;">'
            f'<button style="width:100%;background:var(--card-bg);border:1px solid var(--border);'
            f'border-radius:10px;padding:0.55rem 1rem;color:#f1f5f9;font-weight:500;'
            f'cursor:pointer;">🔗 Download Annotated Image</button></a>',
            unsafe_allow_html=True,
        )
