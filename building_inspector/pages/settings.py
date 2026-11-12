"""系统设置 —— LLM API 配置、系统参数与模型文件管理。

页面结构（3个部分 + 只读检测类别展示）:
  1. LLM API 配置（Provider选择、API Key、模型名、端点URL、连接测试）
  2. 系统设置（报告输出目录、默认巡检员、置信度阈值、推理设备）
  3. 模型文件管理（上传.pt、查看列表、切换当前模型）
  4. 检测类别列表（只读展示，来源于 config.yaml）

保存机制: 点击"保存设置" 更新 AppConfig 字段 write_yaml() 写回 config.yaml
"""

from __future__ import annotations

import html
import os
import time
from pathlib import Path
from datetime import datetime

import streamlit as st

from building_inspector.config.settings import AppConfig, LLMConfig
from building_inspector.core.types import Project
from building_inspector.services.project_repository import ProjectRepository
from building_inspector.ui.components import page_header, empty_state


# ═══════════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════════

_PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "openai": {
        "label": "OpenAI",
        "api_base": "https://api.openai.com/v1",
        "model_name": "gpt-4o",
    },
    "deepseek": {
        "label": "DeepSeek",
        "api_base": "https://api.deepseek.com/v1",
        "model_name": "deepseek-chat",
    },
    "custom": {
        "label": "自定义",
        "api_base": "",
        "model_name": "",
    },
}

_DEFAULT_KEY_HELP = "留空则使用环境变量 BI_LLM_API_KEY"


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _format_size(size_bytes: int) -> str:
    """Return a human-readable file size string."""
    for unit in ("B", "KB", "MB", "GB"):
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"


def _format_time(timestamp: float) -> str:
    """Return a human-readable modification time in local time."""
    dt = datetime.fromtimestamp(timestamp)
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def _scan_model_files(models_dir: Path) -> list[dict[str, object]]:
    """Scan the models directory for ``.pt`` files.

    Returns:
        A list of dicts with keys ``name``, ``path``, ``size_bytes``,
        ``size_human``, and ``modified``.
    """
    if not models_dir.exists():
        return []
    files: list[dict[str, object]] = []
    for entry in sorted(models_dir.iterdir(), key=lambda e: e.stat().st_mtime, reverse=True):
        if entry.is_file() and entry.suffix == ".pt":
            stat = entry.stat()
            files.append({
                "name": entry.name,
                "path": str(entry),
                "size_bytes": stat.st_size,
                "size_human": _format_size(stat.st_size),
                "modified": _format_time(stat.st_mtime),
            })
    return files


# ═══════════════════════════════════════════════════════════════════════════════
# Section renderers
# ═══════════════════════════════════════════════════════════════════════════════

def _render_llm_section(config: AppConfig) -> LLMConfig:
    """Render LLM API configuration form.

    Returns a new ``LLMConfig`` reflecting user edits.
    """
    st.markdown("### LLM API 配置")
    st.caption("配置 分析报告与智能问答所使用的语言模型。")

    llm = config.llm

    # Provider selector
    provider_keys = list(_PROVIDER_PRESETS.keys())
    current_idx = provider_keys.index(llm.provider) if llm.provider in provider_keys else 2
    provider_key = st.selectbox(
        "API 提供商",
        options=provider_keys,
        index=current_idx,
        format_func=lambda k: _PROVIDER_PRESETS[k]["label"],
        key="settings_llm_provider",
        help="选择预设提供商将自动填充端点和模型字段。",
    )
    preset = _PROVIDER_PRESETS[provider_key]

    col1, col2 = st.columns(2)

    with col1:
        api_key = st.text_input(
            "API 密钥",
            type="password",
            value=llm.api_key,
            key="settings_llm_api_key",
            help=_DEFAULT_KEY_HELP,
            placeholder="sk-..." if llm.api_key else "输入密钥或留空使用环境变量",
        )

    with col2:
        # Use preset default when provider changed or no value saved yet
        provider_changed = provider_key != llm.provider
        model_name = st.text_input(
            "模型名称",
            value=preset["model_name"] if (provider_changed or not llm.model_name) else llm.model_name,
            key="settings_llm_model_name",
            help="例如: gpt-4o, deepseek-chat, claude-3-opus",
        )

    provider_changed_2 = provider_key != llm.provider
    api_base = st.text_input(
        "API 端点 URL",
        value=preset["api_base"] if (provider_changed_2 or not llm.api_base) else llm.api_base,
        key="settings_llm_api_base",
        help="OpenAI 兼容的 API 端点地址。",
    )

    # Test connection
    test_col1, test_col2 = st.columns([1, 3])
    with test_col1:
        if st.button("测试连接", key="settings_test_llm", use_container_width=True):
            with test_col2:
                with st.spinner("正在测试连接…"):
                    _test_llm_connection(
                        api_base or preset["api_base"],
                        api_key or llm.resolved_key,
                        model_name or preset["model_name"],
                    )

    st.markdown("---")
    return LLMConfig(
        provider=provider_key,
        api_key=api_key,
        api_base=api_base or preset["api_base"],
        model_name=model_name or preset["model_name"],
    )


def _test_llm_connection(api_base: str, api_key: str, model_name: str) -> None:
    """LLM 连接测试：发送最小 chat completion 请求并显示成功/失败 toast。

    使用 chat.completions.create 而非 models.list()，因为后者不被所有兼容
    提供商支持（如某些 DeepSeek 部署、vLLM、LocalAI）。
    """
    if not api_key:
        st.error("请提供 API 密钥或设置环境变量 BI_LLM_API_KEY")
        return

    try:
        from openai import OpenAI
    except ImportError:
        st.error("未安装 openai 库。请运行: pip install openai")
        return

    try:
        client = OpenAI(api_key=api_key, base_url=api_base, timeout=10)
        # Use a minimal chat completion request instead of models.list()
        # — the /v1/models endpoint is not implemented by all compatible
        # providers (e.g. some DeepSeek deployments, vLLM, LocalAI).
        client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=5,
            timeout=10,
        )
        st.success(f"连接成功！端点 {api_base} 可访问。")
    except Exception as exc:
        st.error(f"连接失败: {exc}")


def _render_system_section(config: AppConfig) -> tuple[str, str, float, str]:
    """Render system settings form.

    Returns a tuple of ``(report_output_dir, inspector_name, confidence, device)``.
    """
    st.markdown("### 系统设置")
    st.caption("应用级参数与运行环境配置。")

    col1, col2 = st.columns(2)

    with col1:
        output_dir = st.text_input(
            "报告输出目录",
            value=config.report.output_dir,
            key="settings_report_dir",
            help="相对于项目根目录的路径，例如 reports。",
        )
        inspector = st.text_input(
            "默认巡检员名称",
            value=config.report.inspector,
            key="settings_inspector",
            help="将出现在巡检报告中的签名。",
        )

    with col2:
        confidence = st.slider(
            "置信度阈值",
            min_value=0.05,
            max_value=1.0,
            value=float(config.confidence),
            step=0.05,
            key="settings_confidence",
            help="低于此值的检测结果将被过滤。",
        )
        device_options = ["cpu", "cuda"]
        if config.device not in device_options:
            device_options.append(config.device)
        device = st.selectbox(
            "推理设备",
            options=device_options,
            index=device_options.index(config.device) if config.device in device_options else 0,
            key="settings_device",
            help="cpu = 仅 CPU; cuda = GPU 加速。",
        )

    st.markdown("---")
    return output_dir, inspector, confidence, device


def _activate_model(config: AppConfig, model_file: dict) -> None:
    """立即启用指定模型：写入 config.yaml、更新运行时路径并重新加载。"""
    relative_path = f"models/{model_file['name']}"
    config.model_path = relative_path
    st.session_state["_model_path"] = str(model_file["path"])
    try:
        config.write_yaml()
    except Exception as exc:
        st.error(f"写入 config.yaml 失败：{exc}")
        return
    # 清空缓存，让模型按新路径重新加载（同时刷新配置缓存）
    st.cache_resource.clear()
    st.rerun()


def _render_model_files_section(config: AppConfig) -> None:
    """Render model file management section.

    当前使用中的模型以运行时实际加载的路径为准（session_state["_model_path"]），
    不再读取 config.yaml，避免与「检测方式」自动绑定产生显示错位。
    """
    st.markdown("### 模型文件管理")
    st.caption("管理 YOLO 权重文件（.pt）。上传新模型或切换当前使用的模型。")

    models_dir = config._base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_files = _scan_model_files(models_dir)

    # ── Upload ──
    uploaded_file = st.file_uploader(
        "上传模型文件",
        type=["pt"],
        key="settings_upload_model",
        help="支持 YOLOv5 / YOLOv8 / YOLOv11 的 .pt 权重文件。",
    )
    if uploaded_file is not None:
        dest = models_dir / uploaded_file.name
        dest.write_bytes(uploaded_file.getvalue())
        st.success(f"已上传: {uploaded_file.name} ({_format_size(len(uploaded_file.getvalue()))})")
        time.sleep(0.3)
        st.rerun()

    # ── File list ──
    if not model_files:
        empty_state("📭", "models/ 目录下尚未存放 .pt 模型文件。请上传一个文件，或手动复制到 models/ 目录。")
        st.markdown("---")
        return

    st.markdown("#### 现有模型文件")

    # 运行时实际加载的模型路径（「检测方式」未绑定模型时为空）
    runtime_path = st.session_state.get("_model_path") or ""

    for mf in model_files:
        is_current = bool(runtime_path) and (
            os.path.abspath(str(mf["path"])) == os.path.abspath(runtime_path)
        )
        col1, col2, col3 = st.columns([3, 2, 1])

        with col1:
            label = f"**{mf['name']}**"
            if is_current:
                label += " 当前使用中"
            st.markdown(
                f'<p style="margin:8px 0 0 0;">{label}</p>',
                unsafe_allow_html=True,
            )

        with col2:
            st.markdown(
                f'<p style="margin:8px 0 0 0;color:rgba(0,0,0,0.45);font-size:0.8rem;">'
                f'{mf["size_human"]} · {mf["modified"]}</p>',
                unsafe_allow_html=True,
            )

        with col3:
            if not is_current:
                if st.button("启用", key=f"settings_use_model_{mf['name']}", use_container_width=True):
                    _activate_model(config, mf)

    st.markdown("---")


# ═══════════════════════════════════════════════════════════════════════════════
# Main render entry point
# ═══════════════════════════════════════════════════════════════════════════════

def _render_project_context(project: Project | None) -> None:
    """在页面头部渲染当前项目上下文横幅（无项目时显示系统级提示）。"""
    if project is None:
        st.markdown(
            '<div style="background:rgba(100,116,139,0.12);border:1px solid rgba(100,116,139,0.3);'
            'border-radius:10px;padding:8px 14px;margin:4px 0 14px 0;">'
            '<span style="color:rgba(0,0,0,0.45);font-weight:600;font-size:0.82rem;">当前项目：未选择</span>'
            '<span style="color:rgba(0,0,0,0.45);font-size:0.75rem;margin-left:8px;">（本页为系统级设置）</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    name = html.escape(project.name)
    location_html = ""
    if project.location:
        location_html = (
            f'<span style="color:rgba(0,0,0,0.45);font-size:0.75rem;margin-left:8px;">'
            f'{html.escape(project.location)}</span>'
        )
    st.markdown(
        f'<div style="background:rgba(59,130,246,0.08);border:1px solid rgba(59,130,246,0.25);'
        f'border-radius:10px;padding:8px 14px;margin:4px 0 14px 0;">'
        f'<span style="color:#1677ff;font-weight:600;font-size:0.82rem;">当前项目：{name}</span>'
        f'{location_html}</div>',
        unsafe_allow_html=True,
    )


def render_settings(
    config: AppConfig,
    model_loaded: bool,
    *,
    project: Project | None = None,
    repo: ProjectRepository | None = None,
) -> None:
    """渲染系统设置页面。

    Args:
        config: The validated application configuration (mutated in-place).
        model_loaded: Whether the YOLO model is currently loaded.
        project: 当前巡检项目（系统级设置页面，仅用于上下文提示，可为 None）。
        repo: 项目仓库实例（本页未使用，仅为保持页面注册表签名一致）。
    """
    page_header("⚙️", "系统设置", "LLM API 配置、系统参数与模型文件管理")

    _render_project_context(project)

    st.caption(
        "修改将保存到 ``config.yaml``。"
        "API 密钥可通过环境变量 ``BI_LLM_API_KEY`` 设置，避免写入文件。"
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # Section 1: LLM API Configuration
    # ═══════════════════════════════════════════════════════════════════════════
    new_llm = _render_llm_section(config)

    # ═══════════════════════════════════════════════════════════════════════════
    # Section 2: System Settings
    # ═══════════════════════════════════════════════════════════════════════════
    output_dir, inspector, confidence, device = _render_system_section(config)

    # ═══════════════════════════════════════════════════════════════════════════
    # Section 3: Model File Management
    # ═══════════════════════════════════════════════════════════════════════════
    _render_model_files_section(config)

    # ═══════════════════════════════════════════════════════════════════════════
    # Detection-class overview (read-only)
    # ═══════════════════════════════════════════════════════════════════════════
    st.markdown("### 检测类别")
    st.caption("当前配置的检测类别（由 config.yaml 定义）。")
    if config.classes:
        cols = st.columns(min(len(config.classes), 4))
        for i, (cls_id, cls_name) in enumerate(sorted(config.classes.items())):
            with cols[i % 4]:
                st.markdown(
                    f'<div style="background:#fafafa;border:1px solid #1e293b;'
                    f'border-radius:10px;padding:10px 14px;margin:4px 0;">'
                    f'<span style="color:rgba(0,0,0,0.45);font-size:0.7rem;">ID {cls_id}</span><br>'
                    f'<span style="color:rgba(0,0,0,0.88);font-weight:600;">{cls_name}</span></div>',
                    unsafe_allow_html=True,
                )
    else:
        st.info("未定义检测类别。请在 config.yaml 中设置 classes 字段。")

    # ═══════════════════════════════════════════════════════════════════════════
    # Save button
    # ═══════════════════════════════════════════════════════════════════════════
    st.markdown("---")
    save_col1, save_col2, save_col3 = st.columns([2, 1, 2])

    with save_col2:
        if st.button("保存设置", key="settings_save", use_container_width=True, type="primary"):
            # Apply LLM config
            config.llm = new_llm
            # Apply system config
            config.report.output_dir = output_dir
            config.report.inspector = inspector
            config.confidence = confidence
            config.device = device

            try:
                config.write_yaml()
                st.success("设置已保存到 config.yaml。部分更改需要重启应用才能生效。")
                # Only clear config cache (forcing reload of config.yaml on rerun).
                # Model cache is evicted separately and only when model_path changes.
                # Avoids unnecessary model reload that can take tens of seconds.
                time.sleep(0.5)
                st.rerun()
            except Exception as exc:
                st.error(f"保存失败: {exc}")

    # ── Status bar ──
    st.markdown(
        f'<div style="text-align:center;font-size:0.68rem;color:rgba(0,0,0,0.45);margin-top:1rem;">'
        f"模型状态: {'模型就绪' if model_loaded else '演示模式'} · "
        f"设备: {config.device} · "
        f"置信度: {config.confidence:.0%} · "
        f"LLM 提供商: {_PROVIDER_PRESETS.get(config.llm.provider, {}).get('label', config.llm.provider)}"
        f"</div>",
        unsafe_allow_html=True,
    )
