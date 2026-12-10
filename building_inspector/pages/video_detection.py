"""视频检测 —— 上传视频按间隔抽帧检测 / 接入摄像头实时检测。

功能要点:
  1. 视频文件：左侧控制面板 + 右侧大画面预览，按设定间隔抽帧检测
  2. 摄像头：本地索引或 RTSP/HTTP 流，每隔 N 秒检测一帧，实时画面叠加标注
  3. 检测类别、置信度阈值可调；支持标注帧 ZIP 下载与 PDF 报告
"""

from __future__ import annotations

import base64
import io
import json
import math
import time
import zipfile
from collections import deque
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from building_inspector.config.settings import AppConfig
from building_inspector.core.constants import (
    ALERT_LOG_MAXLEN,
    CLASS_NAME_TO_CSS_COLOR,
    MAX_LIVE_DURATION_SECONDS,
    PDF_MAX_IMAGES,
)
from building_inspector.core.detection import annotate_image, run_inference
from building_inspector.core.types import Project
from building_inspector.services.analytics import compute_class_counts
from building_inspector.services.project_repository import ProjectRepository
from building_inspector.services.report_generator import get_report_builder
from building_inspector.ui.components import (
    empty_state,
    page_header,
    render_detection_class_filter,
    render_metric_cards,
)

_VIDEO_TYPES = ["mp4", "avi", "mov", "mkv", "webm", "m4v", "flv"]

# 浏览器可直接播放、能叠加检测框的封装格式
_PLAYABLE_SUFFIXES = {".mp4", ".m4v", ".mov", ".webm", ".ogg", ".ogv"}


def _source_value(text: str) -> int | str:
    """把摄像头来源文本转成 OpenCV 可用的索引或 URL。"""
    text = text.strip()
    return int(text) if text.isdigit() else text


def _mmss(seconds: float) -> str:
    """秒数 → mm:ss。"""
    total = int(round(seconds))
    return f"{total // 60:02d}:{total % 60:02d}"


def _probe_video(data: bytes, suffix: str) -> dict | None:
    """把视频写入临时文件并读取元信息 / 首帧缩略图，读完立即删除临时文件。"""
    try:
        with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            path = Path(tmp.name)
    except OSError:
        return None

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        thumb = None
        ok, frame = cap.read()
        if ok and frame is not None:
            ok_jpg, buf = cv2.imencode(
                ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80]
            )
            if ok_jpg:
                thumb = buf.tobytes()
        return {
            "fps": float(fps),
            "frames": frames,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            "thumb": thumb,
        }
    finally:
        cap.release()
        path.unlink(missing_ok=True)


def _video_bytes(uploaded) -> bytes:
    """按文件身份缓存上传内容，避免每次 rerun 重复读取大文件。"""
    key = f"{uploaded.name}:{uploaded.size}"
    if st.session_state.get("_video_upload_key") != key:
        uploaded.seek(0)
        st.session_state["_video_upload_data"] = uploaded.read()
        st.session_state["_video_upload_key"] = key
    return st.session_state["_video_upload_data"]


def _panel_title(text: str, badge: str = "") -> None:
    """左侧面板的小标题。"""
    badge_html = (
        f'<span style="margin-left:auto;font-size:0.68rem;font-weight:500;'
        f'color:#16a34a;background:rgba(22,163,74,0.10);border:1px solid '
        f'rgba(22,163,74,0.25);border-radius:99px;padding:2px 9px;">{badge}</span>'
        if badge
        else ""
    )
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:10px;">'
        f'<span style="width:3px;height:13px;background:#1677ff;border-radius:2px;"></span>'
        f'<span style="font-size:0.9rem;font-weight:600;color:rgba(0,0,0,0.88);">'
        f"{text}</span>{badge_html}</div>",
        unsafe_allow_html=True,
    )


def render_video_detection(
    config: AppConfig,
    model: object,
    model_loaded: bool,
    *,
    project: Project | None = None,
    repo: ProjectRepository | None = None,
) -> None:
    """渲染视频检测页面（视频文件 / 摄像头实时 两个模式）。"""
    page_header("", "视频检测", "上传视频按间隔抽帧检测，或接入摄像头实时检测")

    if project is None:
        empty_state("📁", "尚未选择项目。请先在左侧边栏「项目中心」创建或选择一个巡检项目。")
        return

    if not model_loaded:
        st.warning("模型未加载，检测结果将为空。请确认 models/ 目录下的权重文件可用。")

    tab_file, tab_cam = st.tabs(["视频文件检测", "摄像头实时检测"])
    with tab_file:
        _render_video_file(config, model, model_loaded, project, repo)
    with tab_cam:
        _render_camera(config, model, model_loaded)


# ═══════════════════════════════════════════════════════════════════════════════
# 视频文件检测
# ═══════════════════════════════════════════════════════════════════════════════

def _render_video_file(
    config: AppConfig,
    model: object,
    model_loaded: bool,
    project: Project,
    repo: ProjectRepository | None,
) -> None:
    """左侧控制面板 + 右侧画面预览，上传视频抽帧检测。"""
    left, right = st.columns([1, 2.15], gap="large")

    uploaded = None
    data = b""
    meta = None
    interval = 3
    confidence = float(config.confidence)
    selected_classes = None
    cached = None
    start_clicked = False

    with left:
        with st.container(border=True):
            _panel_title("视频源", "抽帧检测")
            uploaded = st.file_uploader(
                "上传视频文件",
                type=_VIDEO_TYPES,
                help="支持 MP4 / AVI / MOV / MKV / WEBM 等常见格式，文件大小不限。",
                label_visibility="collapsed",
                key="video_uploader",
            )

            if uploaded is not None:
                data = _video_bytes(uploaded)
                suffix = Path(uploaded.name).suffix or ".mp4"
                meta = _probe_video(data, suffix)
                if meta is None:
                    st.error("无法读取该视频，请确认文件未损坏或编码受支持。")
                    uploaded = None

            if uploaded is not None and meta is not None:
                fps = meta["fps"]
                duration = (
                    meta["frames"] / fps if fps > 0 and meta["frames"] > 0 else 0.0
                )
                thumb = meta.get("thumb")
                thumb_html = (
                    f'<img src="data:image/jpeg;base64,{base64.b64encode(thumb).decode()}" '
                    f'style="width:74px;height:48px;object-fit:cover;border-radius:6px;'
                    f'border:1px solid rgba(0,0,0,0.08);flex:0 0 74px;" />'
                    if thumb
                    else '<div style="width:74px;height:48px;border-radius:6px;'
                    'background:#eef2f7;flex:0 0 74px;"></div>'
                )
                st.markdown(
                    f'<div style="font-size:0.68rem;color:rgba(0,0,0,0.45);'
                    f'margin:12px 0 6px;">已上传的视频</div>'
                    f'<div style="display:flex;gap:10px;align-items:center;'
                    f'background:#f8fafc;border:1px solid rgba(0,0,0,0.06);'
                    f'border-radius:9px;padding:8px 10px;">{thumb_html}'
                    f'<div style="min-width:0;">'
                    f'<div style="font-size:0.78rem;font-weight:600;color:rgba(0,0,0,0.85);'
                    f'white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">'
                    f"{uploaded.name}</div>"
                    f'<div style="font-size:0.66rem;color:rgba(0,0,0,0.45);margin-top:3px;">'
                    f'{meta["width"]}×{meta["height"]} · {fps:.1f} FPS · '
                    f"{_mmss(duration)} · {uploaded.size / 1024 / 1024:.1f} MB</div>"
                    f"</div></div>",
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

            interval = st.number_input(
                "抽帧间隔（秒）",
                min_value=1,
                max_value=600,
                value=3,
                step=1,
                help="每隔多少秒截取一帧进行检测。",
                key="video_interval",
            )
            confidence = st.slider(
                "置信度阈值",
                0.1,
                0.99,
                float(config.confidence),
                0.05,
                key="video_conf",
            )
            selected_classes = render_detection_class_filter(
                model, key="video_class_filter"
            )

            if uploaded is not None and meta is not None:
                fps = meta["fps"]
                duration = (
                    meta["frames"] / fps if fps > 0 and meta["frames"] > 0 else 0.0
                )
                est = math.ceil(duration / interval) if duration > 0 else 0
                st.caption(
                    f"预计抽帧 {est} 帧 · 间隔越短处理越久"
                    if est
                    else "按实际读取帧数抽帧"
                )

            cache_key = (
                f"{uploaded.name}:{len(data)}" if uploaded is not None else ""
            )
            cached = st.session_state.get("_video_result")
            if cached and cached.get("key") != cache_key:
                cached = None

            if uploaded is not None and cached is None:
                start_clicked = st.button(
                    "开始抽帧检测",
                    type="primary",
                    use_container_width=True,
                    key="video_start",
                )
            else:
                start_clicked = False

            if cached is not None:
                st.success(
                    f"检测完成：采样 {len(cached['frames'])} 帧，"
                    f"检出 {len(cached['detections'])} 处"
                )
                if st.button(
                    "重新检测", use_container_width=True, key="video_again"
                ):
                    st.session_state.pop("_video_result", None)
                    st.rerun()

    # ── 右侧：视频 / 检测画面预览 ──
    with right:
        with st.container(border=True):
            if cached is not None:
                _panel_title("检测画面", "检测完成")
                suffix = (
                    Path(uploaded.name).suffix.lower() if uploaded is not None else ""
                )
                if suffix in _PLAYABLE_SUFFIXES:
                    # 播放原始视频，检测框实时叠加，可暂停 / 继续 / 截取画面
                    st.video(data)
                    _inject_video_overlay(cached)
                    st.caption(
                        "播放时检测框实时跟随 · 可暂停 / 继续 · "
                        "点击「截取画面」保存当前帧"
                    )
                else:
                    _render_frame_viewer(cached)
                # 画面下方直接展示检测结果：明细 / 抽帧预览 / 逐帧统计
                _render_video_results(cached, config, project, repo)
            else:
                _panel_title("视频预览", "待检测")
                if uploaded is not None:
                    st.video(data)
                else:
                    st.markdown(
                        '<div style="height:360px;display:flex;flex-direction:column;'
                        'align-items:center;justify-content:center;gap:8px;'
                        'border:1px dashed rgba(0,0,0,0.14);border-radius:10px;'
                        'background:rgba(0,0,0,0.015);">'
                        '<div style="font-size:1.6rem;opacity:0.35;">🎞️</div>'
                        '<div style="font-size:0.82rem;color:rgba(0,0,0,0.45);">'
                        "上传视频后在此预览画面</div></div>",
                        unsafe_allow_html=True,
                    )

    if uploaded is None or meta is None or not start_clicked:
        return

    if not model_loaded:
        st.error("模型未加载，无法执行检测。")
        return

    # ── 抽帧 + 检测 ──
    fps = meta["fps"]
    suffix = Path(uploaded.name).suffix or ".mp4"
    step = max(1, int(round(fps * interval))) if fps > 0 else max(1, interval * 5)

    with right:
        bar = st.progress(0.0)
        status = st.empty()

    sampled: list[tuple[float, bytes, list]] = []
    all_detections = []
    frame_idx = 0

    with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)

    cap = cv2.VideoCapture(str(tmp_path))
    if not cap.isOpened():
        tmp_path.unlink(missing_ok=True)
        st.error("无法打开视频进行检测。")
        return

    try:
        while True:
            if meta["frames"] > 0 and frame_idx >= meta["frames"]:
                break

            # 未到采样点：只做解码跳过（grab 不返回图像，开销更低）
            if step > 1 and frame_idx % step != 0:
                if not cap.grab():
                    break
                frame_idx += 1
                continue

            ok, frame = cap.read()
            if not ok:
                break

            timestamp = frame_idx / fps if fps > 0 else len(sampled) * interval
            detections = run_inference(model, frame, confidence=confidence, iou=config.iou)
            if selected_classes is not None:
                detections = [d for d in detections if d.class_name in selected_classes]

            annotated = annotate_image(frame, detections)
            ok_jpg, buf = cv2.imencode(
                ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
            )
            if ok_jpg:
                sampled.append((timestamp, buf.tobytes(), detections))
            all_detections.extend(detections)

            if meta["frames"] > 0:
                bar.progress(min((frame_idx + 1) / meta["frames"], 1.0))
            status.markdown(
                f'<span style="color:rgba(0,0,0,0.65);font-size:0.85rem;">'
                f"正在处理 {_mmss(timestamp)} · 已采样 {len(sampled)} 帧 · "
                f"检出 {len(all_detections)} 处</span>",
                unsafe_allow_html=True,
            )
            frame_idx += 1
    finally:
        cap.release()
        tmp_path.unlink(missing_ok=True)

    bar.progress(1.0)
    status.empty()

    if not sampled:
        st.warning("未能从该视频中读取到有效帧。")
        return

    # 写入缓存后 rerun，让结果在后续交互（如生成报告）中保持不丢失
    st.session_state.pop("video_report_path", None)
    st.session_state["_video_result"] = {
        "key": cache_key,
        "interval": interval,
        "frames": sampled,
        "detections": all_detections,
        "name": uploaded.name,
    }
    st.rerun()


def _render_frame_viewer(cached: dict) -> None:
    """右侧大画面：选择抽帧时间并查看带标注的画面。"""
    frames: list[tuple[float, bytes, list]] = cached["frames"]
    if len(frames) > 1:
        labels = [
            f"{_mmss(t)} · {len(d)} 处" for t, _, d in frames
        ]
        idx = st.select_slider(
            "抽帧时间",
            options=list(range(len(frames))),
            format_func=lambda i: labels[i],
            value=0,
            key="video_frame_idx",
            label_visibility="collapsed",
        )
    else:
        idx = 0

    timestamp, jpg, detections = frames[idx]
    _render_frame_image(jpg)
    st.markdown(
        f'<div style="display:flex;justify-content:space-between;font-size:0.72rem;'
        f'color:rgba(0,0,0,0.5);margin-top:2px;">'
        f"<span>第 {idx + 1} / {len(frames)} 帧 · {_mmss(timestamp)}</span>"
        f"<span>检出 {len(detections)} 处缺陷</span></div>",
        unsafe_allow_html=True,
    )


def _render_frame_image(jpg: bytes) -> None:
    """渲染一帧检测画面：高度不超过 540px，按比例居中显示。"""
    b64 = base64.b64encode(jpg).decode()
    st.markdown(
        f'<div style="display:flex;justify-content:center;">'
        f'<img src="data:image/jpeg;base64,{b64}" '
        f'style="max-height:min(58vh,540px);max-width:100%;'
        f'border-radius:10px;display:block;" /></div>',
        unsafe_allow_html=True,
    )


def _inject_video_overlay(cached: dict) -> None:
    """在播放器上叠加检测框，并提供暂停 / 继续与截取画面按钮。"""
    samples: list[dict] = []
    for timestamp, _, detections in cached["frames"]:
        boxes = []
        for d in detections:
            x1, y1, x2, y2 = d.bbox
            boxes.append(
                [
                    int(x1),
                    int(y1),
                    int(x2),
                    int(y2),
                    CLASS_NAME_TO_CSS_COLOR.get(d.class_name, "#f97316"),
                    d.class_name,
                    round(float(d.confidence), 4),
                ]
            )
        samples.append({"t": round(float(timestamp), 3), "b": boxes})

    overlay_html = f"""
<script>
(function () {{
  var doc = window.parent.document;
  var samples = {json.dumps(samples, ensure_ascii=False)};

  if (doc.__videoOverlayRAF) {{ cancelAnimationFrame(doc.__videoOverlayRAF); }}
  ["__video_overlay_canvas", "__video_overlay_bar", "__video_overlay_toast"].forEach(
    function (id) {{
      var old = doc.getElementById(id);
      if (old) {{ old.remove(); }}
    }}
  );

  function findVideo() {{
    var list = Array.prototype.filter.call(doc.querySelectorAll("video"), function (v) {{
      var r = v.getBoundingClientRect();
      return r.width > 80 && r.height > 60 && v.offsetParent !== null;
    }});
    return list.length ? list[0] : null;
  }}

  function fmt(t) {{
    t = Math.max(0, Math.floor(t));
    var m = Math.floor(t / 60), s = t % 60;
    return ("0" + m).slice(-2) + ":" + ("0" + s).slice(-2);
  }}

  function sampleAt(t) {{
    var cur = null;
    for (var i = 0; i < samples.length; i++) {{
      if (samples[i].t <= t + 0.05) {{ cur = samples[i]; }} else {{ break; }}
    }}
    return cur;
  }}

  function draw(ctx, w, sx, sy, t) {{
    var s = sampleAt(t);
    if (!s) {{ return; }}
    ctx.lineWidth = Math.max(1.5, w / 640);
    ctx.textBaseline = "top";
    for (var i = 0; i < s.b.length; i++) {{
      var b = s.b[i];
      var x = b[0] * sx, y = b[1] * sy;
      ctx.strokeStyle = b[4];
      ctx.strokeRect(x, y, (b[2] - b[0]) * sx, (b[3] - b[1]) * sy);
      var text = b[5] + " " + Math.round(b[6] * 100) + "%";
      ctx.font = "600 12px -apple-system, 'Segoe UI', sans-serif";
      var tw = ctx.measureText(text).width + 10;
      var ty = y >= 18 ? y - 18 : y + 2;
      ctx.fillStyle = b[4];
      ctx.fillRect(x, ty, tw, 16);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(text, x + 5, ty + 3);
    }}
  }}

  function setup(video) {{
    var token = (doc.__videoOverlayToken || 0) + 1;
    doc.__videoOverlayToken = token;

    var canvas = doc.createElement("canvas");
    canvas.id = "__video_overlay_canvas";
    canvas.style.cssText = "position:fixed;pointer-events:none;z-index:999990;display:none;";
    doc.body.appendChild(canvas);
    var ctx = canvas.getContext("2d");

    var ui = doc.createElement("div");
    ui.id = "__video_overlay_bar";
    ui.style.cssText =
      "display:flex;align-items:center;gap:10px;margin-top:8px;padding:8px 12px;" +
      "background:#f8fafc;border:1px solid rgba(0,0,0,0.08);border-radius:9px;";
    video.controls = false;
    video.style.maxHeight = "min(58vh, 540px)";
    video.style.maxWidth = "100%";
    video.style.width = "auto";
    video.style.height = "auto";
    video.style.display = "block";
    var host = video.closest('[data-testid="stVideo"]') || video.parentElement;
    if (host) {{
      host.style.display = "flex";
      host.style.justifyContent = "center";
    }}
    if (host && host.parentElement) {{
      host.parentElement.insertBefore(ui, host.nextSibling);
    }} else {{
      doc.body.appendChild(ui);
    }}

    var range = doc.createElement("input");
    range.type = "range";
    range.min = "0";
    range.max = "100";
    range.step = "0.05";
    range.value = "0";
    range.style.cssText = "flex:1;min-width:0;accent-color:#1677ff;cursor:pointer;";
    ui.appendChild(range);

    var timeLabel = doc.createElement("span");
    timeLabel.style.cssText =
      "font-size:12px;color:rgba(0,0,0,0.55);white-space:nowrap;";
    ui.appendChild(timeLabel);

    function makeButton(text, bg) {{
      var btn = doc.createElement("button");
      btn.textContent = text;
      btn.style.cssText =
        "border:none;cursor:pointer;border-radius:8px;padding:6px 12px;" +
        "font-size:12px;color:#ffffff;white-space:nowrap;background:" + bg + ";";
      ui.appendChild(btn);
      return btn;
    }}

    var toggle = makeButton("⏸ 暂停", "rgba(17,24,39,0.75)");
    var capture = makeButton("📷 截取画面", "rgba(22,119,255,0.88)");

    var toast = doc.createElement("div");
    toast.id = "__video_overlay_toast";
    toast.style.cssText =
      "position:fixed;z-index:999992;display:none;padding:6px 12px;border-radius:8px;" +
      "background:rgba(17,24,39,0.82);color:#ffffff;font-size:12px;";
    doc.body.appendChild(toast);

    toggle.addEventListener("click", function (e) {{
      e.stopPropagation();
      if (video.paused) {{ video.play(); }} else {{ video.pause(); }}
    }});
    video.addEventListener("play", function () {{ toggle.textContent = "⏸ 暂停"; }});
    video.addEventListener("pause", function () {{ toggle.textContent = "▶ 继续"; }});
    toggle.textContent = video.paused ? "▶ 继续" : "⏸ 暂停";

    range.addEventListener("input", function () {{
      if (isFinite(video.duration) && video.duration > 0) {{
        video.currentTime = parseFloat(range.value);
      }}
    }});

    capture.addEventListener("click", function (e) {{
      e.stopPropagation();
      if (!video.videoWidth) {{ return; }}
      var cv = doc.createElement("canvas");
      cv.width = video.videoWidth;
      cv.height = video.videoHeight;
      var cx = cv.getContext("2d");
      cx.drawImage(video, 0, 0, cv.width, cv.height);
      draw(cx, cv.width, 1, 1, video.currentTime);
      var a = doc.createElement("a");
      a.href = cv.toDataURL("image/jpeg", 0.92);
      a.download = "detection_" + fmt(video.currentTime).replace(":", "m") + "s.jpg";
      doc.body.appendChild(a);
      a.click();
      a.remove();
      var r = ui.getBoundingClientRect();
      toast.textContent = "已截取 " + fmt(video.currentTime) + " 画面";
      toast.style.left = r.left + "px";
      toast.style.top = (r.top - 34) + "px";
      toast.style.display = "block";
      clearTimeout(toast.__timer);
      toast.__timer = setTimeout(function () {{ toast.style.display = "none"; }}, 1600);
    }});

    function sync() {{
      if (doc.__videoOverlayToken !== token) {{ return false; }}
      if (!doc.contains(video)) {{
        cancelAnimationFrame(doc.__videoOverlayRAF);
        [canvas, ui, toast].forEach(function (el) {{ el.remove(); }});
        return false;
      }}
      var r = video.getBoundingClientRect();
      var view = doc.defaultView;
      var onScreen = r.width > 40 && r.bottom > 0 && r.top < view.innerHeight;
      canvas.style.display = onScreen ? "block" : "none";
      if (!onScreen) {{ return true; }}
      canvas.style.left = r.left + "px";
      canvas.style.top = r.top + "px";
      canvas.style.width = r.width + "px";
      canvas.style.height = r.height + "px";
      var cw = Math.round(r.width), ch = Math.round(r.height);
      if (canvas.width !== cw || canvas.height !== ch) {{
        canvas.width = cw;
        canvas.height = ch;
      }}
      ctx.clearRect(0, 0, cw, ch);
      if (video.videoWidth) {{
        draw(ctx, cw, cw / video.videoWidth, ch / video.videoHeight, video.currentTime);
      }}
      if (isFinite(video.duration) && video.duration > 0) {{
        range.max = video.duration;
        range.value = video.currentTime;
        timeLabel.textContent =
          fmt(video.currentTime) + " / " + fmt(video.duration) +
          (video.paused ? " · 已暂停" : " · 播放中");
      }}
      return true;
    }}

    function tick() {{
      if (doc.__videoOverlayToken !== token) {{ return; }}
      if (sync()) {{ doc.__videoOverlayRAF = requestAnimationFrame(tick); }}
    }}
    doc.__videoOverlayRAF = requestAnimationFrame(tick);
  }}

  var tries = 0;
  function boot() {{
    var v = findVideo();
    if (v) {{ setup(v); }}
    else if (tries++ < 30) {{ setTimeout(boot, 200); }}
  }}
  boot();
}})();
</script>
"""
    components.html(overlay_html, height=0)


def _render_video_results(
    cached: dict,
    config: AppConfig,
    project: Project,
    repo: ProjectRepository | None,
) -> None:
    """底部：检测汇总、明细表、抽帧画廊与导出。"""
    sampled: list[tuple[float, bytes, list]] = cached["frames"]
    all_detections = cached["detections"]
    name = cached["name"]

    st.markdown(
        '<h3 style="margin:1rem 0 0.5rem;">检测结果</h3>', unsafe_allow_html=True
    )
    counts = compute_class_counts(all_detections)
    render_metric_cards(counts, len(all_detections))

    tab_detail, tab_frames, tab_events = st.tabs([
        "检测明细", "抽帧预览", "逐帧统计"
    ])

    with tab_detail:
        detail_rows = []
        for timestamp, _, detections in sampled:
            for d in detections:
                detail_rows.append(
                    {
                        "帧时间": _mmss(timestamp),
                        "缺陷类别": d.class_name,
                        "置信度": f"{d.confidence:.2%}",
                    }
                )
        if detail_rows:
            st.dataframe(
                pd.DataFrame(detail_rows), use_container_width=True, hide_index=True
            )
        else:
            st.info("该视频未检出缺陷。")

    with tab_frames:
        preview_limit = 30
        st.caption(
            f"共采样 {len(sampled)} 帧，显示前 {min(preview_limit, len(sampled))} 帧"
        )
        thumbs = sampled[:preview_limit]
        for start in range(0, len(thumbs), 4):
            cols = st.columns(4)
            for col, (timestamp, jpg, detections) in zip(cols, thumbs[start:start + 4]):
                col.image(
                    jpg,
                    caption=f"{_mmss(timestamp)} · {len(detections)} 处",
                    use_container_width=True,
                )

    with tab_events:
        rows = []
        for timestamp, _, detections in sampled:
            names = "、".join(d.class_name for d in detections) or "—"
            rows.append(
                {
                    "帧时间": _mmss(timestamp),
                    "缺陷数": len(detections),
                    "类别": names,
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ── 导出 ──
    st.markdown("<br>", unsafe_allow_html=True)
    btn1, btn2, btn3 = st.columns([2, 2, 3])

    with btn1:
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for i, (timestamp, jpg, _) in enumerate(sampled):
                zf.writestr(
                    f"frame_{i:04d}_{_mmss(timestamp).replace(':', 'm')}s.jpg", jpg
                )
        st.download_button(
            f"下载全部抽帧（ZIP · {len(sampled)} 张）",
            zip_buf.getvalue(),
            f"{Path(name).stem}_frames.zip",
            "application/zip",
            use_container_width=True,
            key="video_zip",
        )

    with btn2:
        if all_detections and st.button(
            "生成 PDF 报告", use_container_width=True, key="video_pdf"
        ):
            report_dir = (
                repo.reports_dir(project.id) if repo is not None else config.report_abs_dir
            )
            images = []
            for _, jpg, detections in sampled:
                if not detections:
                    continue
                img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    images.append(img)
                if len(images) >= PDF_MAX_IMAGES:
                    break
            builder = get_report_builder(report_dir)
            rpt_path = builder.build(
                all_detections, images, source=f"视频检测 — {name}"
            )
            if rpt_path:
                st.session_state["video_report_path"] = rpt_path
                st.success(f"报告已生成：{Path(rpt_path).name}")
            else:
                st.error("PDF 报告生成失败。")

    with btn3:
        rpt = st.session_state.get("video_report_path")
        if rpt and Path(rpt).exists():
            with open(rpt, "rb") as f:
                st.download_button(
                    "下载检测报告",
                    f.read(),
                    Path(rpt).name,
                    "application/pdf",
                    use_container_width=True,
                    key="video_pdf_dl",
                )


# ═══════════════════════════════════════════════════════════════════════════════
# 摄像头实时检测
# ═══════════════════════════════════════════════════════════════════════════════

def _render_camera(
    config: AppConfig,
    model: object,
    model_loaded: bool,
) -> None:
    """左侧控制面板 + 右侧实时画面，每隔 N 秒检测一帧。"""
    left, right = st.columns([1, 2.15], gap="large")

    with left:
        with st.container(border=True):
            _panel_title("摄像头", "实时")
            source_text = st.text_input(
                "摄像头来源",
                value=str(config.camera.source_identifier),
                help="本地摄像头填 0 / 1，网络摄像头填 RTSP 或 HTTP 地址。",
                key="cam_source",
            )
            interval = st.number_input(
                "检测间隔（秒）",
                min_value=1,
                max_value=600,
                value=3,
                step=1,
                help="每隔多少秒执行一次模型推理。",
                key="cam_interval",
            )
            confidence = st.slider(
                "置信度阈值",
                0.1,
                0.99,
                float(config.confidence),
                0.05,
                key="cam_conf",
            )
            selected_classes = render_detection_class_filter(
                model, key="cam_class_filter"
            )
            run = st.toggle(
                "启用摄像头实时检测",
                help=f"单次运行最长 {MAX_LIVE_DURATION_SECONDS // 60} 分钟。",
                key="cam_run",
            )
            st.caption("检测间隔越小，画面上的标注刷新越快，占用算力也越高。")

    with right:
        with st.container(border=True):
            _panel_title("实时画面", "运行中" if run else "待启动")
            if not run:
                st.markdown(
                    '<div style="height:360px;display:flex;flex-direction:column;'
                    'align-items:center;justify-content:center;gap:8px;'
                    'border:1px dashed rgba(0,0,0,0.14);border-radius:10px;'
                    'background:rgba(0,0,0,0.015);">'
                    '<div style="font-size:1.6rem;opacity:0.35;">📷</div>'
                    '<div style="font-size:0.82rem;color:rgba(0,0,0,0.45);">'
                    "在左侧启用后，此处显示实时画面</div></div>",
                    unsafe_allow_html=True,
                )
                return

            source = _source_value(source_text)
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                st.error(f"无法打开摄像头：{source_text}")
                return

            if not model_loaded:
                st.warning("模型未加载，仅显示原始画面，不产生检测结果。")

            start_time = time.time()
            last_detect = 0.0
            frame_count = 0
            det_count_total = 0
            alert_log: deque[str] = deque(maxlen=ALERT_LOG_MAXLEN)

            status = st.empty()
            placeholder = st.empty()
            stats_box = st.empty()
            alert_box = st.empty()

            try:
                status.markdown(
                    '<div style="display:flex;align-items:center;gap:8px;'
                    'font-size:0.78rem;color:#16a34a;margin-bottom:8px;">'
                    '<span style="width:8px;height:8px;border-radius:50%;'
                    'background:#10b981;"></span>'
                    f"摄像头运行中 · 每 {interval} 秒检测一帧</div>",
                    unsafe_allow_html=True,
                )

                while (time.time() - start_time) < MAX_LIVE_DURATION_SECONDS:
                    ok, frame = cap.read()
                    if not ok:
                        st.warning("摄像头已断开，实时检测停止。")
                        break

                    frame_count += 1
                    now = time.time()
                    detections = []
                    if now - last_detect >= interval:
                        last_detect = now
                        detections = run_inference(
                            model, frame, confidence=confidence, iou=config.iou
                        )
                        if selected_classes is not None:
                            detections = [
                                d for d in detections if d.class_name in selected_classes
                            ]
                        det_count_total += len(detections)

                        if detections:
                            for d in detections:
                                alert_log.append(
                                    f"[{time.strftime('%H:%M:%S')}] "
                                    f"{d.class_name}（置信度：{d.confidence:.2f}）"
                                )
                            alert_box.warning("\n".join(alert_log))

                    # 仅在检测帧叠加标注，其余帧显示原始画面，避免旧框错位
                    placeholder.image(
                        annotate_image(frame, detections) if detections else frame,
                        channels="BGR",
                        use_container_width=True,
                    )

                    if frame_count % 30 == 0:
                        elapsed = time.time() - start_time
                        stats_box.markdown(
                            f'<div style="display:flex;gap:16px;font-size:0.75rem;'
                            f'color:rgba(0,0,0,0.45);">'
                            f"<span>已读取：{frame_count} 帧</span>"
                            f"<span>累计检测：{det_count_total}</span>"
                            f"<span>运行时间：{elapsed:.0f}s</span></div>",
                            unsafe_allow_html=True,
                        )

                    time.sleep(0.03)
            finally:
                cap.release()

            elapsed = time.time() - start_time
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:10px;margin-top:10px;'
                f'background:rgba(100,116,139,0.12);border-radius:9px;padding:10px 14px;">'
                f'<span style="color:rgba(0,0,0,0.45);font-size:0.8rem;">'
                f"摄像头已停止 · {frame_count} 帧 · {det_count_total} 次检测 · "
                f"运行 {elapsed:.0f}s</span></div>",
                unsafe_allow_html=True,
            )
