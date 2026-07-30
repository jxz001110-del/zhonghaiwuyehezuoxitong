"""Batch Patrol — upload multiple images for bulk inspection."""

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
from building_inspector.services.analytics import compute_class_counts
from building_inspector.services.report_generator import get_report_builder
from building_inspector.ui.components import page_header, render_metric_cards


def render_batch_patrol(
    config: AppConfig,
    model: object,
    model_loaded: bool,
) -> None:
    """Render the Batch Patrol page.

    Args:
        config: Validated application configuration.
        model: Loaded YOLO model.
        model_loaded: Whether the model is active.
    """
    page_header("📚", "Batch Patrol Inspection",
                "Upload multiple images for bulk inspection with unified reporting and thumbnail gallery")

    if not model_loaded:
        st.warning("⚠️ AI model not loaded. Place model weights at `models/best.pt` to enable detection.")

    # ── Settings ──
    with st.expander("⚙️ Batch Settings", expanded=False):
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            batch_confidence = st.slider("Confidence Threshold", 0.1, 0.99, float(config.confidence), 0.05)
        with sc2:
            auto_report = st.checkbox("Auto-generate report after batch", value=True)
        with sc3:
            show_thumbs = st.checkbox("Show thumbnail gallery", value=True)

    files = st.file_uploader(
        "Drag and drop multiple building images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        help="Select multiple images for batch processing",
    )

    if not files:
        return

    if len(files) > MAX_BATCH_SIZE:
        st.error(f"Maximum batch size is {MAX_BATCH_SIZE} files. You uploaded {len(files)}.")
        st.stop()

    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:10px;background:rgba(59,130,246,0.08);
    border:1px solid rgba(59,130,246,0.25);border-radius:12px;padding:14px 18px;margin:12px 0;">
    <span style="font-size:1.3rem;">📦</span>
    <span style="color:#93c5fd;font-weight:500;">{len(files)} images queued · Est. time: ~{len(files) * 0.3:.1f}s</span>
    </div>
    """, unsafe_allow_html=True)

    if not st.button("🚀 Start Batch Inspection", type="primary"):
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
        <span style="color:#cbd5e1;font-size:0.9rem;">Processing <strong>{html.escape(f.name)}</strong></span>
        </div>""", unsafe_allow_html=True)

        try:
            file_data = f.read()
            b = np.frombuffer(file_data, np.uint8)
            img = cv2.imdecode(b, cv2.IMREAD_COLOR)
            if img is None:
                failed_files.append(f.name)
                st.warning(f"Skipping {html.escape(f.name)}: corrupt or unsupported format")
                bar.progress(progress_pct)
                continue

            img, _ = resize_if_needed(img)
            detections = run_inference(model, img, confidence=batch_confidence, iou=config.iou)
            annotated = annotate_image(img, detections)

            all_detections.extend(detections)
            all_annotated.append(annotated)
            all_metadata.append({
                "file": f.name,
                "size_kb": len(file_data) / 1024,
                "resolution": f"{img.shape[1]}x{img.shape[0]}",
                "detections": len(detections),
            })
        except Exception as exc:
            failed_files.append(f.name)
            st.warning(f"Skipping {html.escape(f.name)}: processing failed ({exc})")

        bar.progress(progress_pct)

    status_placeholder.markdown("""
    <div style="display:flex;align-items:center;gap:10px;padding:8px 0;">
    <span style="font-size:1.2rem;">✅</span>
    <span style="color:#6ee7b7;font-weight:600;">Inspection complete — report ready</span>
    </div>""", unsafe_allow_html=True)

    # ── Results ──
    st.markdown("---")
    st.markdown('<h3 style="margin-bottom:1rem;">📊 Batch Inspection Results</h3>', unsafe_allow_html=True)
    counts = compute_class_counts(all_detections)
    render_metric_cards(counts, len(all_detections))

    st.markdown('<h3 style="margin:1rem 0 0.5rem 0;">📋 Per-File Summary</h3>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(all_metadata), use_container_width=True, hide_index=True)

    success_msg = f"✅ Batch complete: {len(files)} images analyzed, {len(all_detections)} damages detected"
    if failed_files:
        success_msg += f" ({len(failed_files)} files skipped)"
    st.success(success_msg)

    # ── Report ──
    if auto_report and all_detections:
        builder = get_report_builder(config.report_abs_dir)
        rpt_path = builder.build(all_detections, all_annotated,
                                 source=f"Batch Patrol — {len(files)} images")
        if rpt_path:
            with open(rpt_path, "rb") as f:
                st.download_button(
                    "⬇ Download Full Inspection Report (PDF)",
                    f.read(), Path(rpt_path).name, "application/pdf", use_container_width=True,
                )

    # ── Thumbnails ──
    if show_thumbs and all_annotated:
        with st.expander(f"📷 View Detection Thumbnails ({len(all_annotated)} images)",
                         expanded=len(all_annotated) <= 8):
            # Show max 20 thumbnails to avoid browser freeze
            thumbs = all_annotated[:20]
            rows = [thumbs[i : i + 4] for i in range(0, len(thumbs), 4)]
            for row in rows:
                cs = st.columns(4)
                for j, im in enumerate(row):
                    cs[j].image(im, channels="BGR", use_container_width=True)
            if len(all_annotated) > 20:
                st.caption(f"Showing first 20 of {len(all_annotated)} images.")
