"""Live Camera Monitor — real-time AI detection with intrusion alerts."""

from __future__ import annotations

import time
from collections import deque
from datetime import datetime

import cv2
import streamlit as st

from building_inspector.config.settings import AppConfig
from building_inspector.core.constants import ALERT_LOG_MAXLEN, MAX_LIVE_DURATION_SECONDS
from building_inspector.core.detection import run_inference, annotate_image
from building_inspector.services.analytics import filter_intruder_detections
from building_inspector.ui.components import page_header


def render_live_monitor(
    config: AppConfig,
    model: object,
    model_loaded: bool,
) -> None:
    """Render the Live Camera Monitor page.

    Args:
        config: Validated application configuration.
        model: Loaded YOLO model.
        model_loaded: Whether the model is active.
    """
    page_header("🎥", "Live Camera Monitor",
                "Real-time AI detection with intrusion alerts and event logging")

    if not model_loaded:
        st.warning("⚠️ AI model not loaded. Live detection requires model weights at `models/best.pt`.")

    # ── Settings ──
    lc1, lc2, lc3 = st.columns([2, 1, 1])
    with lc1:
        run = st.toggle("🔴 Enable Live Detection", help="Toggle to start/stop real-time camera detection")
    with lc2:
        live_conf = st.select_slider(
            "Sensitivity",
            options=["Low (0.6)", "Medium (0.4)", "High (0.25)"],
            value="Medium (0.4)",
        )
    with lc3:
        alert_only = st.checkbox("Alert Only Mode", value=False,
                                 help="Show only intrusion/abnormal events")

    conf_map = {"Low (0.6)": 0.6, "Medium (0.4)": 0.4, "High (0.25)": 0.25}
    live_conf_val = conf_map[live_conf]

    if not run:
        st.info("👆 Toggle the switch above to start live camera detection.")
        return

    source = config.camera.source_identifier
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        st.error(f"Failed to open camera source: {source}")
        return

    try:
        st.markdown("""
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:16px;">
        <div style="width:10px;height:10px;border-radius:50%;background:#10b981;
        animation:pulse-glow 2s ease-in-out infinite;"></div>
        <span style="color:#6ee7b7;font-weight:600;font-size:0.9rem;">Live — Camera Active</span>
        </div>""", unsafe_allow_html=True)

        placeholder = st.empty()
        alert_box = st.empty()
        stats_box = st.empty()
        alert_log: deque[str] = deque(maxlen=ALERT_LOG_MAXLEN)
        frame_count = 0
        det_count_total = 0
        start_time = time.time()

        while run and (time.time() - start_time) < MAX_LIVE_DURATION_SECONDS:
            ret, frame = cap.read()
            if not ret:
                st.warning("Camera disconnected. Stopping live monitor.")
                break

            frame_count += 1

            # Frame skipping: detect every 3rd frame for performance
            if frame_count % 3 == 0:
                try:
                    detections = run_inference(model, frame, confidence=live_conf_val)
                except Exception:
                    detections = []
            else:
                # Reuse last detections
                pass

            det_count_total += len(detections) if frame_count % 3 == 0 else 0
            intruder_dets = filter_intruder_detections(
                detections if frame_count % 3 == 0 else [], min_confidence=0.4,
            )

            # Draw only when displaying
            if (alert_only and intruder_dets) or not alert_only:
                ann = annotate_image(frame, detections if frame_count % 3 == 0 else [])
                placeholder.image(ann, channels="BGR", use_container_width=True)

            # Alert logging
            if intruder_dets:
                for d in intruder_dets:
                    alert_log.append(
                        f"[{datetime.now().strftime('%H:%M:%S')}] ⚠️ "
                        f"{d.class_name} (conf: {d.confidence:.2f})"
                    )
                alert_box.warning("\n".join(alert_log))

            # Periodic stats update
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                fps = frame_count / elapsed if elapsed > 0 else 0
                stats_box.markdown(f"""
                <div style="display:flex;gap:16px;font-size:0.8rem;color:#94a3b8;">
                <span>📊 FPS: {fps:.1f}</span>
                <span>🔍 Total Detections: {det_count_total}</span>
                <span>⏱ Runtime: {elapsed:.0f}s</span>
                </div>""", unsafe_allow_html=True)

            time.sleep(0.05)

        if (time.time() - start_time) >= MAX_LIVE_DURATION_SECONDS:
            st.warning("Live monitor auto-stopped after 1 hour. Restart to continue.")
    finally:
        cap.release()

    # ── Final stats ──
    elapsed = time.time() - start_time
    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:10px;margin-top:12px;
    background:rgba(100,116,139,0.15);border-radius:10px;padding:12px 16px;">
    <span style="color:#94a3b8;font-size:0.9rem;">⏹ Camera stopped · {frame_count} frames · {det_count_total} detections · {elapsed:.0f}s runtime</span>
    </div>""", unsafe_allow_html=True)

    # ── Alert log ──
    if alert_log:
        with st.expander(f"🚨 Alert Log ({len(alert_log)} events)", expanded=False):
            for entry in reversed(list(alert_log)[-50:]):
                st.markdown(f'<div style="font-size:0.8rem;color:#fca5a5;padding:2px 0;">{entry}</div>',
                            unsafe_allow_html=True)
