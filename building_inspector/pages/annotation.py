"""缺陷标注工作台页面。

以 iframe 方式嵌入独立的缺陷标注服务（FastAPI + 静态前端），
宿主系统负责导航、项目上下文和配色一致性。
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

import streamlit as st
import streamlit.components.v1 as components


DEFAULT_SERVICE = "http://127.0.0.1:8020"


def _check_service(base_url: str) -> dict | None:
    try:
        with urllib.request.urlopen(f"{base_url}/api/health", timeout=2) as response:
            if response.status != 200:
                return None
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None


def render_annotation(config=None, model_loaded: bool = False, project=None, repo=None) -> None:
    st.markdown("### 缺陷标注工作台")
    st.caption("AI 只框出候选区域，缺陷类型由人工逐框确认；标注结果可导出为图片、YOLO 标签和 JSON。")

    base_url = os.environ.get("BI_ANNOTATION_URL", DEFAULT_SERVICE).rstrip("/")
    with st.expander("标注服务设置", expanded=False):
        base_url = st.text_input(
            "服务地址",
            value=base_url,
            key="annotation_service_url",
            help="独立标注服务的地址。部署到服务器后，改成对应域名。",
        ).rstrip("/")
        st.caption("启动命令：在缺陷标注服务目录执行 uvicorn app:app --host 127.0.0.1 --port 8020")

    project_name = getattr(project, "name", "") if project is not None else ""
    project_id = getattr(project, "id", "") if project is not None else ""
    if project_name:
        st.markdown(
            f'<div style="display:flex;gap:8px;align-items:center;margin:2px 0 14px;">'
            f'<span style="background:#e6f4ff;border:1px solid #91caff;color:#0958d9;'
            f'border-radius:6px;padding:3px 10px;font-size:12px;">当前项目：{project_name}</span>'
            f'<span style="color:rgba(0,0,0,0.45);font-size:12px;">标注批次默认归属于该项目</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    health = _check_service(base_url)
    if health is None:
        st.error("标注服务未启动，无法加载标注工作台。")
        st.code(
            "cd E:\\D-date\\codex\\Human–AI\\defect-labeler\n"
            "E:\\D-date\\codex\\Human–AI\\ai-service\\.venv\\Scripts\\python.exe -m uvicorn "
            "app:app --host 127.0.0.1 --port 8020",
            language="powershell",
        )
        st.caption("服务启动后刷新本页即可；如需部署到服务器，请在“标注服务设置”中修改地址。")
        return

    device = health.get("device", "unknown")
    version = health.get("version", "")
    st.markdown(
        f'<div style="display:flex;gap:8px;margin-bottom:12px;">'
        f'<span style="background:#f6ffed;border:1px solid #b7eb8f;color:#389e0d;'
        f'border-radius:6px;padding:3px 10px;font-size:12px;">标注服务在线</span>'
        f'<span style="background:#fafafa;border:1px solid #f0f0f0;color:rgba(0,0,0,0.65);'
        f'border-radius:6px;padding:3px 10px;font-size:12px;">推理设备：{device}</span>'
        f'<span style="background:#fafafa;border:1px solid #f0f0f0;color:rgba(0,0,0,0.45);'
        f'border-radius:6px;padding:3px 10px;font-size:12px;">v{version}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    query = f"embed=1&theme=zhonghai&project_id={project_id}"
    components.iframe(f"{base_url}/?{query}", height=900, scrolling=True)

    st.caption(
        "若 iframe 内容高度不足，可调整上方“标注服务设置”或在浏览器中直接打开服务地址。"
        "标注数据保存在标注服务的本地 SQLite 中，不会写入项目数据库。"
    )
