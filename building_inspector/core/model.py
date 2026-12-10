"""YOLO 模型加载、缓存、模型发现与元数据提取。

核心函数:
  load_model()        —— 加载 .pt 权重文件，自动启用 FP16 + Warm-up
  scan_models_dir()   —— 扫描 models/ 目录获取所有 .pt 文件
  get_model_metadata() —— 读取模型元数据（类别数、类别名、文件大小）

设计说明:
  - FP16 推理: CUDA 设备自动启用，速度翻倍，显存减半
  - Warm-up:   首次推理前用零数组预热，触发 CUDA kernel 编译
  - 缓存:      Streamlit @st.cache_resource 管理缓存生命周期
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Module-level model reference (managed by Streamlit's @st.cache_resource in app.py)
_MODEL: Optional[object] = None


# ── Core model loading ──────────────────────────────────────────────────────────

def _resolve_device(device: str) -> str:
    """把请求的设备解析为当前环境真正可用的设备。

    在没有 GPU 的环境（如 Streamlit Community Cloud）中请求 ``cuda`` 时
    自动回退到 ``cpu``，避免 ``model.to('cuda')`` 直接抛异常导致启动失败。
    """
    if device == "cpu":
        return "cpu"
    try:
        import torch

        if not torch.cuda.is_available():
            logger.info("CUDA unavailable, falling back to CPU.")
            return "cpu"
    except Exception:
        logger.info("Torch unavailable for device check, falling back to CPU.")
        return "cpu"
    return device


def load_model(model_path: str | Path, device: str = "cpu") -> Optional[object]:
    """Load a YOLO model from the given path.

    Args:
        model_path: Path to the .pt weights file.
        device: Device string ('cpu', 'cuda', or '0', '1', etc.).

    Returns:
        Loaded YOLO model instance, or None if the file does not exist.

    Raises:
        ImportError: If ultralytics is not installed.
    """
    from ultralytics import YOLO

    path = Path(model_path)
    if not path.exists():
        logger.warning("Model weights not found at %s. Running in demo mode.", path)
        return None

    device = _resolve_device(device)

    model = YOLO(str(path))
    model.to(device)

    # CUDA 设备启用 FP16 半精度推理（速度翻倍 + 显存减半约50%）
    if device != "cpu":
        try:
            import torch
            if torch.cuda.is_available():
                model.model.half()
                logger.info("FP16 mode enabled for CUDA inference.")
        except Exception:
            logger.info("FP16 not supported on this device; using FP32.")

    # 预热推理：用零数组触发 CUDA kernel 编译，避免首次推理卡顿
    try:
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        model(dummy, verbose=False)
        logger.info("Model warm-up complete.")
    except Exception:
        logger.warning("Model warm-up failed; first inference may be slower.")

    logger.info("Model loaded from %s on %s.", path, device)
    return model


def get_model() -> Optional[object]:
    """Return the globally loaded model, if any."""
    return _MODEL


def set_model(model: Optional[object]) -> None:
    """Set the global model reference."""
    global _MODEL
    _MODEL = model


# ── Model discovery ─────────────────────────────────────────────────────────────

def scan_models_dir(base_dir: Optional[str | Path] = None) -> list[Path]:
    """Scan the models/ directory and return all .pt files found.

    Args:
        base_dir: Project root directory.  If ``None``, auto-detected relative to
            this file (``building_inspector/core/model.py`` → project root is two
            levels up: ``parents[2]``).

    Returns:
        Sorted list of absolute ``Path`` objects for every ``*.pt`` file in
        ``models/``.  Returns an empty list when the directory does not exist or
        contains no ``.pt`` files.
    """
    if base_dir is None:
        # model.py is at: <project>/building_inspector/core/model.py
        # Project root is two directories up.
        base_dir = Path(__file__).resolve().parents[2]

    models_dir = Path(base_dir) / "models"
    if not models_dir.exists():
        logger.warning("Models directory does not exist: %s", models_dir)
        return []

    pt_files = sorted(models_dir.glob("*.pt"))
    logger.info(
        "Found %d model(s) in %s: %s",
        len(pt_files),
        models_dir,
        [f.name for f in pt_files],
    )
    return pt_files


def get_model_metadata(model_path: str | Path) -> dict:
    """Read metadata from a YOLO model file.

    Attempts to load the model with ultralytics to extract class names and count.
    Falls back to filesystem-only metadata (name, path, size) if the model cannot
    be loaded or parsed.

    Args:
        model_path: Path to the ``.pt`` model file.

    Returns:
        A dict with the following keys:

        * ``name`` (``str``) – file name, e.g. ``"best.pt"``.
        * ``path`` (``str``) – resolved absolute path.
        * ``size_mb`` (``float``) – file size in megabytes.
        * ``num_classes`` (``int``) – number of detection classes (0 if unreadable).
        * ``class_names`` (``list[str]``) – human-readable class names.
        * ``device`` (``str``) – ``"unknown"``（TODO: 未来从模型文件中提取训练设备信息）。
    """
    path = Path(model_path).resolve()
    metadata: dict = {
        "name": path.name,
        "path": str(path),
        "size_mb": 0.0,
        "num_classes": 0,
        "class_names": [],
        "device": "unknown",
    }

    if not path.exists():
        logger.warning("Model file not found: %s", path)
        return metadata

    metadata["size_mb"] = round(path.stat().st_size / (1024 * 1024), 2)

    try:
        from ultralytics import YOLO

        model = YOLO(str(path), verbose=False)
        if hasattr(model, "model") and model.model is not None:
            m = model.model
            if hasattr(m, "names") and m.names is not None:
                names = m.names
                if isinstance(names, dict):
                    metadata["class_names"] = [
                        str(v) for _k, v in sorted(names.items())
                    ]
                elif isinstance(names, (list, tuple)):
                    metadata["class_names"] = [str(v) for v in names]
                metadata["num_classes"] = len(metadata["class_names"])
    except Exception as exc:
        logger.warning("Could not read model metadata from %s: %s", path, exc)

    return metadata
