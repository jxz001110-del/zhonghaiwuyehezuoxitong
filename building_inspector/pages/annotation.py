"""缺陷标注工作台页面。

标注服务随页面自动启动，用户只需要打开巡检系统，无需再单独运行一个服务。
宿主系统负责导航、项目上下文和配色一致性。
"""

from __future__ import annotations

import atexit
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import streamlit as st
import streamlit.components.v1 as components


DEFAULT_SERVICE = "http://127.0.0.1:8020"
SERVICE_DIR = Path(__file__).resolve().parents[2] / "annotation_service"
_SERVICE_PROCESS: subprocess.Popen | None = None


def _check_service(base_url: str) -> dict | None:
    try:
        with urllib.request.urlopen(f"{base_url}/api/health", timeout=1.5) as response:
            if response.status != 200:
                return None
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None


def _wait_service(base_url: str, timeout: float = 60.0) -> dict | None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        health = _check_service(base_url)
        if health is not None:
            return health
        time.sleep(0.5)
    return None


def _port_in_use(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


def _start_service(base_url: str) -> tuple[bool, str]:
    """在巡检系统进程内自动拉起标注服务，只启动一次。"""
    global _SERVICE_PROCESS

    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    if host not in {"127.0.0.1", "localhost"}:
        return False, "外部标注服务不可用，请检查 BI_ANNOTATION_URL。"

    if _SERVICE_PROCESS is not None and _SERVICE_PROCESS.poll() is None:
        return _wait_service(base_url) is not None, "标注服务正在启动，请稍候刷新。"

    app_file = SERVICE_DIR / "app.py"
    if not app_file.exists():
        return False, f"找不到标注服务目录：{SERVICE_DIR}"

    if _port_in_use(host, port):
        health = _wait_service(base_url, timeout=20)
        if health is not None:
            return True, "标注服务已就绪。"
        return False, f"端口 {port} 已被其他程序占用，无法启动内置标注服务。"

    log_dir = SERVICE_DIR / "data"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "annotation-service.log"
    log_handle = open(log_file, "ab")
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    python = os.environ.get("BI_ANNOTATION_PYTHON") or sys.executable
    try:
        _SERVICE_PROCESS = subprocess.Popen(
            [
                python,
                "-m",
                "uvicorn",
                "app:app",
                "--host",
                host,
                "--port",
                str(port),
                "--log-level",
                "warning",
            ],
            cwd=str(SERVICE_DIR),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
    except OSError as exc:
        log_handle.close()
        return False, f"启动标注服务失败：{exc}"
    finally:
        log_handle.close()

    atexit.register(_stop_service)
    if _wait_service(base_url) is not None:
        return True, "内置标注服务已启动。"

    tail = ""
    try:
        lines = log_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        tail = "\n".join(lines[-15:])
    except OSError:
        pass
    return False, f"标注服务启动超时。\n{tail}"


def _stop_service() -> None:
    global _SERVICE_PROCESS
    proc = _SERVICE_PROCESS
    _SERVICE_PROCESS = None
    if proc is not None and proc.poll() is None:
        proc.terminate()


def render_annotation(config=None, model_loaded: bool = False, project=None, repo=None) -> None:
    st.markdown("### 缺陷标注")
    st.caption("AI 只框出候选区域，缺陷类型由人工逐框确认；标注结果可导出为图片、YOLO 标签和 JSON。")

    base_url = os.environ.get("BI_ANNOTATION_URL", DEFAULT_SERVICE).rstrip("/")
    parsed = urlparse(base_url)
    is_local = (parsed.hostname or "") in {"127.0.0.1", "localhost"}

    health = _check_service(base_url)
    started_now = False
    if health is None and is_local:
        with st.spinner("正在启动内置标注服务，首次启动需要几秒钟…"):
            ok, message = _start_service(base_url)
        started_now = ok
        health = _check_service(base_url)
        if not ok and health is None:
            st.error(message)
            st.caption(
                "若提示缺少依赖，请在巡检系统所在环境执行："
                "pip install -r annotation_service/requirements.txt"
            )
            st.code(
                "pip install -r annotation_service/requirements.txt\n"
                "streamlit run app.py",
                language="powershell",
            )
            return

    if health is None:
        st.error("标注服务不可用，请检查 BI_ANNOTATION_URL 或服务日志。")
        return

    project_name = getattr(project, "name", "") if project is not None else ""
    project_id = getattr(project, "id", "") if project is not None else ""
    device = health.get("device", "unknown")
    version = health.get("version", "")
    mode = "内置服务" if is_local else "外部服务"
    chips = [
        f'<span style="background:#f6ffed;border:1px solid #b7eb8f;color:#389e0d;'
        f'border-radius:6px;padding:3px 10px;font-size:12px;">标注服务已就绪</span>',
        f'<span style="background:#fafafa;border:1px solid #f0f0f0;color:rgba(0,0,0,0.65);'
        f'border-radius:6px;padding:3px 10px;font-size:12px;">{mode}</span>',
        f'<span style="background:#fafafa;border:1px solid #f0f0f0;color:rgba(0,0,0,0.65);'
        f'border-radius:6px;padding:3px 10px;font-size:12px;">推理设备：{device}</span>',
    ]
    if project_name:
        chips.insert(
            0,
            f'<span style="background:#e6f4ff;border:1px solid #91caff;color:#0958d9;'
            f'border-radius:6px;padding:3px 10px;font-size:12px;">当前项目：{project_name}</span>',
        )
    st.markdown(
        f'<div style="display:flex;flex-wrap:wrap;gap:8px;margin:2px 0 12px;">{"".join(chips)}</div>',
        unsafe_allow_html=True,
    )

    query = f"embed=1&theme=zhonghai&project_id={project_id}"
    components.iframe(f"{base_url}/?{query}", height=900, scrolling=True)

    st.caption(
        "标注服务由本系统自动启动和管理，无需单独打开。"
        "标注数据保存在 annotation_service/data 的本地 SQLite 中，不会写入项目数据库。"
    )
