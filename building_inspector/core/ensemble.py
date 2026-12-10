"""多模型融合推理 —— 同时运行多个 YOLO 模型并合并检测结果。

用于把「可见光 6 类模型」「缺陷 7 类模型」和「建筑缺陷预筛模型（5 类）」组合起来：
  1. 每个模型独立推理
  2. 把各自的类别名映射到统一中文类别
  3. 按类别做 NMS 去重，再做跨类别冲突消解

对外提供与单个 YOLO 模型一致的 ``names`` 属性和 ``detect()`` 方法，
检测页面无需感知底层是一个还是多个模型。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np

from building_inspector.core.model import load_model
from building_inspector.core.types import Detection

logger = logging.getLogger(__name__)

# ── 统一类别（13 类）────────────────────────────────────────────────────────────
UNIFIED_CLASSES: list[str] = [
    "钢筋外露",
    "锈迹",
    "露筋锈蚀",
    "裂缝",
    "脱落",
    "泛碱",
    "层离",
    "缺棱断角",
    "断裂",
    "蜂窝麻面",
    "阶梯裂缝",
    "霉变",
    "渗水",
]
_CLASS_TO_ID: dict[str, int] = {name: i for i, name in enumerate(UNIFIED_CLASSES)}

# 各模型类别名 → 统一类别（英文 / 中文均兼容）
CLASS_ALIASES: dict[str, str] = {
    # 钢筋外露
    "exposed_reinforcement": "钢筋外露",
    "exposed rebar": "钢筋外露",
    "露筋": "钢筋外露",
    "钢筋外露": "钢筋外露",
    # 锈迹
    "rust_stain": "锈迹",
    "rust stain": "锈迹",
    "锈迹": "锈迹",
    # 露筋锈蚀
    "rebar_corrosion": "露筋锈蚀",
    "rebar corrosion": "露筋锈蚀",
    "露筋锈蚀": "露筋锈蚀",
    # 裂缝
    "crack": "裂缝",
    "裂缝": "裂缝",
    # 脱落
    "spalling": "脱落",
    "peeling": "脱落",
    "脱落": "脱落",
    # 泛碱
    "efflorescence": "泛碱",
    "泛碱": "泛碱",
    # 层离
    "delamination": "层离",
    "层离": "层离",
    # 缺棱断角
    "corner_damage": "缺棱断角",
    "corner damage": "缺棱断角",
    "缺棱断角": "缺棱断角",
    # 断裂
    "fracture": "断裂",
    "断裂": "断裂",
    # 蜂窝麻面
    "honeycombing": "蜂窝麻面",
    "蜂窝麻面": "蜂窝麻面",
    # 阶梯裂缝（砌体阶梯状裂缝）
    "stairstep crack": "阶梯裂缝",
    "stair step crack": "阶梯裂缝",
    "step crack": "阶梯裂缝",
    "阶梯裂缝": "阶梯裂缝",
    # 霉变（墙面 / 顶棚霉斑）
    "mold": "霉变",
    "mould": "霉变",
    "mildew": "霉变",
    "霉变": "霉变",
    # 渗水（水渍 / 渗漏痕迹）
    "water seepage": "渗水",
    "water damage": "渗水",
    "water stain": "渗水",
    "渗水": "渗水",
}

# 同类框 NMS 阈值 / 跨类冲突阈值
_CLASS_NMS_IOU = 0.55
_CROSS_CLASS_IOU = 0.80


def _normalize(name: object) -> str:
    key = str(name).strip().lower()
    for ch in ("_", "-"):
        key = key.replace(ch, " ")
    return " ".join(key.split())


def to_unified_class(name: object) -> str:
    """把任意模型的类别名转换为统一中文类别，未知类别原样返回。"""
    return CLASS_ALIASES.get(_normalize(name), str(name))


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _nms(detections: list[Detection], iou_threshold: float) -> list[Detection]:
    """按置信度贪心 NMS，返回保留的检测。"""
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[Detection] = []
    for det in ordered:
        if all(_iou(det.bbox, k.bbox) <= iou_threshold for k in kept):
            kept.append(det)
    return kept


class EnsembleModel:
    """多个 YOLO 模型的融合包装器，接口与单个 YOLO 模型保持兼容。"""

    is_ensemble = True
    task = "detect"

    def __init__(self, models: Sequence[object]) -> None:
        self.models = list(models)
        self.names: dict[int, str] = {
            i: name for i, name in enumerate(UNIFIED_CLASSES)
        }

    def detect(
        self,
        image: np.ndarray,
        confidence: float = 0.4,
        iou: float = 0.45,
    ) -> list[Detection]:
        """对所有子模型推理并融合结果。"""
        merged: list[Detection] = []

        for model in self.models:
            try:
                result = model(image, conf=confidence, iou=iou, verbose=False)[0]
            except Exception:
                logger.exception("Ensemble sub-model inference failed; skipped.")
                continue

            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue

            names = getattr(model, "names", {}) or {}
            for box in boxes:
                raw_name = names.get(int(box.cls.item()), "")
                unified = to_unified_class(raw_name)
                if unified not in _CLASS_TO_ID:
                    continue
                merged.append(
                    Detection(
                        class_name=unified,
                        class_id=_CLASS_TO_ID[unified],
                        confidence=float(box.conf.item()),
                        bbox=tuple(int(v) for v in box.xyxy[0]),
                    )
                )

        # 1) 同类别 NMS 去重
        by_class: dict[str, list[Detection]] = {}
        for det in merged:
            by_class.setdefault(det.class_name, []).append(det)
        deduped: list[Detection] = []
        for dets in by_class.values():
            deduped.extend(_nms(dets, _CLASS_NMS_IOU))

        # 2) 跨类别冲突消解：同一位置被不同模型判成不同类别时，保留置信度更高的
        deduped.sort(key=lambda d: d.confidence, reverse=True)
        final: list[Detection] = []
        for det in deduped:
            conflict = any(
                det.class_name != kept.class_name
                and _iou(det.bbox, kept.bbox) > _CROSS_CLASS_IOU
                for kept in final
            )
            if not conflict:
                final.append(det)

        return final


def load_ensemble(paths: Sequence[str], device: str = "cpu") -> EnsembleModel | None:
    """加载多个模型并包装为 ``EnsembleModel``；全部失败时返回 None。"""
    models = []
    for path in paths:
        p = Path(path)
        if not p.exists():
            logger.warning("Ensemble model not found: %s", p)
            continue
        model = load_model(p, device)
        if model is not None:
            models.append(model)
    if not models:
        return None
    logger.info("Ensemble ready with %d model(s): %s", len(models), [Path(p).name for p in paths])
    return EnsembleModel(models)
