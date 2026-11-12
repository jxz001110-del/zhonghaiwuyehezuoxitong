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
# 「可见光」的缺陷分类与 models/visible_light.pt 的实际检测类别保持一致（7 类）。
DETECTION_MODES: dict[str, dict] = {
    "可见光": {
        "description": "外观拍照 / 摄像（含高清、微距）",
        "categories": {
            "表面病害": ["裂缝", "断裂", "脱落", "缺棱断角", "蜂窝麻面"],
            "结构病害": ["露筋", "露筋锈蚀"],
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
    # 可见光缺陷：7 类目标检测模型（task=detect，yolo11s_7class_detection_50ep_zh）
    "可见光": "models/Object Detection.pt",
    "红外热像": None,
    "超声波": None,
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
