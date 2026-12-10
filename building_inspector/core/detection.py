"""检测推理与标注 —— YOLO 推理 + 中文标注绘制。

核心函数:
  run_inference()   —— 对单张图片执行 YOLO 推理，返回 Detection 列表
  annotate_image()  —— 在图片副本上绘制边界框和中文标签
  detect() / draw_boxes() —— 向后兼容别名

技术要点:
  1. 中文标注使用 PIL/Pillow 而非 OpenCV putText，
     因为 OpenCV Hershey 字体不支持 CJK 字符
  2. 通过 CJK_FONT_CANDIDATES 自动探测系统可用的中文字体
  3. 字体加载结果缓存为模块级变量，避免重复文件 I/O
"""

from __future__ import annotations

import logging
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from building_inspector.core.types import Detection
from building_inspector.core.constants import (
    CLASS_DEFINITIONS,
    CLASS_ID_TO_NAME,
    CJK_FONT_CANDIDATES,
)

logger = logging.getLogger(__name__)

# 名称 → BGR 颜色（从类别定义派生），未知类别用稳定调色板取色
_NAME_TO_COLOR_BGR: dict[str, tuple[int, int, int]] = {
    c.name: c.color_bgr for c in CLASS_DEFINITIONS.values()
}

_COLOR_PALETTE: list[tuple[int, int, int]] = [
    (0, 255, 0),     # 绿
    (0, 0, 255),     # 红
    (255, 0, 0),     # 蓝
    (0, 255, 255),   # 黄
    (255, 0, 255),   # 品红
    (255, 255, 0),   # 青
    (0, 165, 255),   # 橙
    (204, 0, 204),   # 紫
]


def _resolve_class_id_to_name(model: object) -> dict[int, str]:
    """从加载的 YOLO 模型中读取类别名映射，失败时回退到常量表。

    这样不同模型（如裂缝模型 / 空鼓模型）能各自显示自己的类别名，
    而不是被硬编码的 CLASS_ID_TO_NAME 覆盖。
    """
    try:
        names = getattr(model, "names", None)
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
    except Exception:
        pass
    return dict(CLASS_ID_TO_NAME)


def _color_for_class_name(name: str) -> tuple[int, int, int]:
    """按类别名解析 BGR 颜色；未知类别用稳定的调色板取色。"""
    if name in _NAME_TO_COLOR_BGR:
        return _NAME_TO_COLOR_BGR[name]
    idx = sum(ord(ch) for ch in name) % len(_COLOR_PALETTE)
    return _COLOR_PALETTE[idx]
_CLASS_NAME_TRANSLATION: dict[str, str] = {
    # 现有模型
    "hollow": "空鼓",
    "crack": "裂缝",
    # MBDD2025（建筑立面 5 类）
    "leakage": "渗漏",
    "leak": "渗漏",
    "abscission": "脱落",
    "peeling": "脱落",
    "corrosion": "锈蚀",
    "bulge": "鼓胀",
    "bulging": "鼓胀",
    # 可见光外立面模型（7 类）
    "exposed rebar": "露筋",
    "corner damage": "缺棱断角",
    "rebar corrosion": "露筋锈蚀",
    "fracture": "断裂",
    "honeycombing": "蜂窝麻面",
    # 建筑缺陷预筛模型（YOLO26n 5 类）
    "stairstep crack": "阶梯裂缝",
    "step crack": "阶梯裂缝",
    "mold": "霉变",
    "mould": "霉变",
    "peeling paint": "脱落",
    "water seepage": "渗水",
    # CODEBRIM（混凝土桥梁 6 类）
    # 注：「剥落」与「脱落」语义重复，统一用「脱落」
    "spalling": "脱落",
    "spallation": "脱落",
    "efflorescence": "泛碱",
    "exposed reinforcement": "钢筋外露",
    "rust stain": "锈迹",
    "delamination": "层离",
    "exposed bars": "钢筋裸露",
    "exposed reinforcement bar": "钢筋裸露",
    "corrosion stain": "锈蚀污斑",
    "stain": "污渍",
    # BFDD（RGB+红外 5 类）
    "stains": "污渍",
    "erosion": "侵蚀",
    "hollow areas": "空鼓",
    "hollow area": "空鼓",
    # 背景 / 其他
    "background": "背景",
    "non defective background": "背景",
    "non-defective background": "背景",
}


def _normalize_class_key(name: str) -> str:
    """将类别名归一化为小写、去空格/下划线/连字符的稳定键，便于跨数据集匹配。"""
    key = str(name).strip().lower()
    for ch in ("_", "-"):
        key = key.replace(ch, " ")
    return " ".join(key.split())


def _translate_class_name(name: str) -> str:
    return _CLASS_NAME_TRANSLATION.get(_normalize_class_key(name), name)


def get_model_chinese_class_names(model: object) -> list[str]:
    """返回模型的中文类别名列表（去重、按类别 ID 升序）。

    供「检测类别多选」等 UI 使用。类别名会经过中文翻译映射，
    与 run_inference 返回的 Detection.class_name 保持一致。
    """
    if model is None:
        return []

    class_id_to_name = _resolve_class_id_to_name(model)
    seen: set[str] = set()
    result: list[str] = []
    for cid in sorted(class_id_to_name):
        cn = _translate_class_name(class_id_to_name[cid])
        if cn not in seen:
            seen.add(cn)
            result.append(cn)
    return result

# ── 中文字体加载（模块级缓存，避免重复文件 I/O）──
_CJK_FONT: ImageFont.ImageFont | ImageFont.FreeTypeFont | None = None
_FONT_SIZE = 18  # 标注文字字号


def _get_cjk_font() -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load a CJK-capable font, with caching. Falls back to default on failure."""
    global _CJK_FONT
    if _CJK_FONT is not None:
        return _CJK_FONT
    for path in CJK_FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                _CJK_FONT = ImageFont.truetype(path, _FONT_SIZE)
                logger.info("Loaded CJK font for annotation: %s", path)
                return _CJK_FONT
            except Exception:
                continue
    logger.warning("No CJK font found; Chinese labels will render as empty boxes.")
    _CJK_FONT = ImageFont.load_default()
    return _CJK_FONT


def run_inference(
    model: object,
    image: np.ndarray,
    confidence: float = 0.5,
    iou: float = 0.45,
) -> list[Detection]:
    """Run YOLO inference on a single image.

    Args:
        model: Loaded YOLO model instance.
        image: Input image as a BGR numpy array.
        confidence: Detection confidence threshold.
        iou: NMS IOU threshold.

    Returns:
        List of ``Detection`` objects (empty if model is None or nothing found).

    Raises:
        Does not raise — catches and logs all exceptions, returns empty list.
    """
    if model is None:
        return []

    # 多模型融合：由 EnsembleModel 自行完成多模型推理与结果合并
    if getattr(model, "is_ensemble", False):
        try:
            return model.detect(image, confidence, iou)
        except Exception:
            logger.exception("Ensemble inference failed.")
            return []

    try:
        results = model(image, conf=confidence, iou=iou, verbose=False)
    except Exception:
        logger.exception("YOLO inference failed.")
        return []

    detections: list[Detection] = []
    result = results[0]
    boxes = result.boxes
    if boxes is None:
        return detections

    class_id_to_name = _resolve_class_id_to_name(model)

    # 分割模型额外输出实例掩膜（与 boxes 一一对应）；纯检测模型该属性为 None
    masks = getattr(result, "masks", None)
    polygons = masks.xy if masks is not None else None

    for index, box in enumerate(boxes):
        class_id = int(box.cls.item())
        class_name = class_id_to_name.get(class_id, str(class_id))
        class_name = _translate_class_name(class_name)

        mask: tuple[tuple[float, float], ...] | None = None
        if polygons is not None and index < len(polygons):
            poly = polygons[index]
            if poly is not None and len(poly) >= 3:
                mask = tuple((float(px), float(py)) for px, py in poly)

        detections.append(
            Detection(
                class_name=class_name,
                class_id=class_id,
                confidence=float(box.conf.item()),
                bbox=tuple(int(v) for v in box.xyxy[0]),
                mask=mask,
            )
        )

    return detections


def annotate_image(
    image: np.ndarray,
    detections: list[Detection],
    thickness: int = 2,
) -> np.ndarray:
    """在图片副本上绘制边界框和中文标签。

    使用 PIL/Pillow 渲染中文标注文字（OpenCV 的 Hershey 字体不支持 CJK 字符）。

    绘制步骤:
      1. 将 BGR → RGB，转为 PIL Image
      2. 若结果带实例掩膜，先在半透明图层上按类别色填充掩膜并描边，再合成回原图
      3. 对每条检测结果:
         a. 有掩膜时不再叠加矩形框（避免视觉干扰）；无掩膜时绘制矩形边界框
         b. 在框上方绘制填充标签（"类别名 置信度"）
      4. 转回 BGR 返回

    Args:
        image: 输入 BGR 图片（不会被修改）
        detections: 检测结果列表
        thickness: 边界框线宽

    Returns:
        标注后的 BGR 图片（新副本）
    """
    if not detections:
        return image.copy()

    # 全程使用 PIL 绘制以确保 CJK 文字正常显示
    output = image.copy()
    rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    # ── 实例分割掩膜：先画在半透明图层上，再整体合成回原图 ──
    if any(det.mask for det in detections):
        overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay)
        for det in detections:
            if not det.mask:
                continue
            b, g, r = _color_for_class_name(det.class_name)
            points = [(float(x), float(y)) for x, y in det.mask]
            overlay_draw.polygon(points, fill=(r, g, b, 90))
            overlay_draw.line(points + [points[0]], fill=(r, g, b, 255), width=thickness)
        pil_img = Image.alpha_composite(pil_img.convert("RGBA"), overlay).convert("RGB")

    draw = ImageDraw.Draw(pil_img)
    font = _get_cjk_font()

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        color_bgr = _color_for_class_name(det.class_name)
        # PIL 使用 RGB 颜色空间，需要转换
        color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])

        # 有掩膜时以轮廓表示，无掩膜（纯检测模型）时回退为矩形框
        if not det.mask:
            draw.rectangle([(x1, y1), (x2, y2)], outline=color_rgb, width=thickness)

        # 标签: "类别名 0.95"
        label = f"{det.class_name} {det.confidence:.2f}"
        bbox = draw.textbbox((0, 0), label, font=font)
        text_w = bbox[2] - bbox[0]  # 文字宽度
        text_h = bbox[3] - bbox[1]  # 文字高度
        label_y = max(0, y1 - text_h - 8)  # 标签在框上方8px，不低于图片上边界

        # 填充背景矩形
        draw.rectangle(
            [(x1, label_y), (x1 + text_w + 6, y1)],
            fill=color_rgb,
        )
        # 白色文字
        draw.text((x1 + 3, label_y), label, fill=(255, 255, 255), font=font)

    # 转回 BGR 返回
    result = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return result


# Legacy-compatible aliases (for gradual migration)
detect = run_inference
draw_boxes = annotate_image
