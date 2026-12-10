# -*- coding: utf-8 -*-
"""建筑外立面病害检测 —— 检测手段与缺陷分类体系（三层结构）。

单一数据源（Single Source of Truth）：前端「检测手段」切换、缺陷分类展示、
检测类别过滤均从此读取，避免多处硬编码导致不一致。

三层结构:
    检测手段（可见光 / 红外热像 / 超声波）
        └─ 缺陷大类（如「表面病害」「饰面空鼓」）
            └─ 细分缺陷（如「裂缝」「瓷砖空鼓」）

数据结构:
    DETECTION_MODES: dict[str, dict]    手段名 → {"description": 说明,
                                                   "categories": {大类 → [细分缺陷...]}}
    MODE_TO_MODEL:   dict[str, str|None] 手段名 → 相对 models/ 的模型文件路径
"""

from __future__ import annotations

# ── 三级缺陷分类体系 ────────────────────────────────────────────────────────────
# 手段 → 大类 → 细分缺陷。字典顺序即前端展示顺序。
# 「可见光」的缺陷分类与多模型融合后的统一类别保持一致（13 类）。
DETECTION_MODES: dict[str, dict] = {
    "可见光": {
        "description": "外观拍照 / 摄像（多模型融合检测）",
        "categories": {
            "结构病害": ["钢筋外露", "锈迹", "露筋锈蚀", "阶梯裂缝"],
            "表面病害": ["裂缝", "脱落", "泛碱", "层离", "霉变", "渗水"],
            "其他病害": ["缺棱断角", "断裂", "蜂窝麻面"],
        },
    },
    "红外热像": {
        "description": "红外热成像",
        "categories": {
            "饰面空鼓": ["瓷砖空鼓", "石材空鼓", "保温层脱粘空鼓"],
            "保温层缺陷": ["保温层缺失", "保温层内部分层", "保温层脱空"],
            "渗漏隐患": ["墙体内部渗水", "受潮区域", "内部空洞", "内部空腔"],
        },
    },
    "超声波": {
        "description": "超声探伤",
        "categories": {
            "混凝土内部缺陷": ["内部孔洞", "疏松", "蜂窝", "深层裂缝"],
            "强度推定": ["混凝土强度推定（超声回弹综合法）"],
            "砌体内部缺陷": ["内部裂隙", "夹层", "密实度不足", "预埋构件脱开"],
        },
    },
}

# ── 检测手段 → 模型文件映射 ─────────────────────────────────────────────────────
# 选择对应手段时，前端自动加载此模型（相对项目根目录的路径）。
# None 表示该手段尚未配置模型，加载时视为「无模型」（demo / 提示待上传）。
MODE_TO_MODEL: dict[str, str | None] = {
    # 可见光缺陷：主模型（多模型融合见 MODE_TO_MODELS）
    "可见光": "models/visible_light_6cls.pt",
    "红外热像": None,
    "超声波": None,
}

# 可见光检测由多个目标检测模型融合组成；后续新增缺陷时在此追加模型即可
MODE_TO_MODELS: dict[str, list[str]] = {
    "可见光": [
        "models/visible_light_6cls.pt",
        "models/Object Detection.pt",
        "models/hf_building_defect_yolo26n.pt",
    ],
}


def get_mode_names() -> list[str]:
    """返回检测手段名列表（顺序固定）。"""
    return list(DETECTION_MODES.keys())


def get_mode_description(mode: str) -> str:
    """返回检测手段的说明文字，未知手段返回空串。"""
    return DETECTION_MODES.get(mode, {}).get("description", "")


def get_categories(mode: str) -> dict[str, list[str]]:
    """返回某手段下的「大类 → 细分缺陷」映射，未知手段返回空字典。"""
    return DETECTION_MODES.get(mode, {}).get("categories", {})


def get_defect_names(mode: str) -> list[str]:
    """返回某手段下的全部细分缺陷名（按顺序、去重）。"""
    names: list[str] = []
    for defects in get_categories(mode).values():
        for d in defects:
            if d not in names:
                names.append(d)
    return names


def get_mode_model_path(mode: str) -> str | None:
    """返回某手段绑定的模型相对路径（如 "models/visible_light.pt"），未配置返回 None。"""
    return MODE_TO_MODEL.get(mode)


def get_mode_model_paths(mode: str) -> list[str]:
    """返回某手段绑定的全部模型路径；多模型融合方式返回多个路径。"""
    paths = MODE_TO_MODELS.get(mode)
    if paths:
        return list(paths)
    single = get_mode_model_path(mode)
    return [single] if single else []
