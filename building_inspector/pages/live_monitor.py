"""实时监控 —— 摄像头实时 AI 检测与入侵告警。

功能要点:
  1. 灵敏度三档可选（高/中/低 → 置信度 0.25/0.4/0.6）
  2. 仅告警模式：只显示入侵类（醉酒行人+入侵人员）检测框
  3. 每3帧检测一次以提升性能（帧率约 20 FPS）
  4. 告警日志（队列容量 ALERT_LOG_MAXLEN=200）
  5. 自动停止（MAX_LIVE_DURATION_SECONDS=3600s，即1小时上限）

摄像头源: 由 CameraConfig.source_identifier 决定（本地索引或 RTSP URL）
"""

from __future__ import annotations

import html
import time
from collections import deque
from datetime import datetime

import cv2
import streamlit as st

from building_inspector.config.settings import AppConfig
from building_inspector.core.constants import ALERT_LOG_MAXLEN, MAX_LIVE_DURATION_SECONDS
from building_inspector.core.detection import run_inference, annotate_image
from building_inspector.core.types import Project
from building_inspector.services.analytics import filter_intruder_detections
from building_inspector.services.project_repository import ProjectRepository
from building_inspector.ui.components import empty_state, page_header


def _render_project_context(project: Project | None) -> None:
    """在页面头部渲染当前项目上下文横幅（无项目时显示系统级提示）。"""
    if project is None:
        st.markdown(
            '<div style="background:rgba(100,116,139,0.12);border:1px solid rgba(100,116,139,0.3);'
            'border-radius:10px;padding:8px 14px;margin:4px 0 14px 0;">'
            '<span style="color:#94a3b8;font-weight:600;font-size:0.82rem;">📁 当前项目：未选择</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    name = html.escape(project.name)
    location_html = ""
    if project.location:
        location_html = (
            f'<span style="color:#64748b;font-size:0.75rem;margin-left:8px;">'
            f'📍 {html.escape(project.location)}</span>'
        )
    st.markdown(
        f'<div style="background:rgba(59,130,246,0.08);border:1px solid rgba(59,130,246,0.25);'
        f'border-radius:10px;padding:8px 14px;margin:4px 0 14px 0;">'
        f'<span style="color:#93c5fd;font-weight:600;font-size:0.82rem;">📁 当前项目：{name}</span>'
        f'{location_html}</div>',
        unsafe_allow_html=True,
    )


def render_live_monitor(
    config: AppConfig,
    model: object,
    model_loaded: bool,
    *,
    project: Project | None = None,
    repo: ProjectRepository | None = None,
) -> None:
    """渲染实时监控页面。"""
    page_header("🎥", "实时监控", "AI 实时检测与入侵告警")

    if project is None:
        empty_state("📁", "尚未选择项目。请先在左侧边栏「项目中心」创建或选择一个巡检项目。")
        return

    _render_project_context(project)

    if not model_loaded:
        st.warning("⚠️ AI 模型未加载。实时检测需要模型权重文件 `models/best.pt`。")

    # ── 设置 ──
    lc1, lc2, lc3 = st.columns([2, 1, 1])
    with lc1:
        run = st.toggle("🔴 启用实时检测", help="切换以启动/停止摄像头实时检测")
    with lc2:
        live_conf = st.select_slider(
            "灵敏度",
            options=["低 (0.6)", "中 (0.4)", "高 (0.25)"],
            value="中 (0.4)",
        )
    with lc3:
        alert_only = st.checkbox("仅告警模式", value=False, help="仅显示入侵/异常事件")

    conf_map = {"低 (0.6)": 0.6, "中 (0.4)": 0.4, "高 (0.25)": 0.25}
    live_conf_val = conf_map[live_conf]

    if not run:
        st.info("👆 打开上方开关以启动实时摄像头检测。")
        return

    source = config.camera.source_identifier
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        st.error(f"无法打开摄像头：{source}")
        return

    # Initialize all variables before the try block so they are always
    # defined for the post-loop statistics section (finally or after try).
    start_time = time.time()
    frame_count = 0
    det_count_total = 0
    alert_log: deque[str] = deque(maxlen=ALERT_LOG_MAXLEN)

    try:
        st.markdown("""
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:16px;">
        <div style="width:10px;height:10px;border-radius:50%;background:#10b981;
        animation:pulse-glow 2s ease-in-out infinite;"></div>
        <span style="color:#6ee7b7;font-weight:600;font-size:0.9rem;">实时 — 摄像头运行中</span>
        </div>""", unsafe_allow_html=True)

        placeholder = st.empty()
        alert_box = st.empty()
        stats_box = st.empty()

        while run and (time.time() - start_time) < MAX_LIVE_DURATION_SECONDS:
            ret, frame = cap.read()
            if not ret:
                st.warning("摄像头已断开，实时监控停止。")
                break

            frame_count += 1
            # 每隔3帧执行一次推理（平衡实时性与性能）
            detections = []
            if frame_count % 3 == 0:
                try:
                    detections = run_inference(model, frame, confidence=live_conf_val)
                    det_count_total += len(detections)
                except Exception:
                    pass

            intruder_dets = filter_intruder_detections(detections, min_confidence=0.4)

            # 仅告警模式: 只绘制入侵类检测框（醉酒行人+入侵人员）；否则绘制全部检测
            if (alert_only and intruder_dets) or not alert_only:
                draw_targets = intruder_dets if alert_only else detections
                ann = annotate_image(frame, draw_targets)
                placeholder.image(ann, channels="BGR", use_container_width=True)

            # 告警日志
            if intruder_dets:
                for d in intruder_dets:
                    alert_log.append(
                        f"[{datetime.now().strftime('%H:%M:%S')}] ⚠️ "
                        f"{d.class_name}（置信度：{d.confidence:.2f}）"
                    )
                alert_box.warning("\n".join(alert_log))

            # 定期更新统计
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                fps = frame_count / elapsed if elapsed > 0 else 0
                stats_box.markdown(f"""
                <div style="display:flex;gap:16px;font-size:0.8rem;color:#94a3b8;">
                <span>📊 帧率：{fps:.1f} FPS</span>
                <span>🔍 累计检测：{det_count_total}</span>
                <span>⏱ 运行时间：{elapsed:.0f}s</span>
                </div>""", unsafe_allow_html=True)

            time.sleep(0.05)

        if (time.time() - start_time) >= MAX_LIVE_DURATION_SECONDS:
            st.warning("实时监控已自动停止（达到1小时上限），重新开启即可继续。")
    finally:
        cap.release()

    # ── 结束统计 ──
    elapsed = time.time() - start_time
    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:10px;margin-top:12px;
    background:rgba(100,116,139,0.15);border-radius:10px;padding:12px 16px;">
    <span style="color:#94a3b8;font-size:0.9rem;">⏹ 摄像头已停止 · {frame_count} 帧 · {det_count_total} 次检测 · 运行 {elapsed:.0f}s</span>
    </div>""", unsafe_allow_html=True)

    # ── 告警日志 ──
    if alert_log:
        with st.expander(f"🚨 告警日志（{len(alert_log)} 条）", expanded=False):
            for entry in reversed(list(alert_log)[-50:]):
                st.markdown(f'<div style="font-size:0.8rem;color:#fca5a5;padding:2px 0;">{entry}</div>',
                            unsafe_allow_html=True)
