"""核心域逻辑模块 —— 类型定义、常量、模型加载、检测推理、图像工具。

对外暴露的核心符号:
  Detection / DetectionClass / DetectionResult  —— 检测结果数据类
  SeverityThresholds                              —— 严重程度阈值
  CLASS_DEFINITIONS / CLASS_ID_TO_NAME / ...      —— 检测类别常量
  classify_severity / severity_icon               —— 严重程度工具函数

子模块:
  types.py       —— 纯数据类（Detection, DetectionResult 等）
  constants.py   —— 检测类别定义、阈值、图表/PDF配置常量
  model.py       —— YOLO 模型加载、模型发现、元数据读取
  detection.py   —— YOLO 推理 + 标注绘图（支持中文字体）
  image_utils.py —— 图像编解码、格式校验、缩放
"""

from building_inspector.core.types import (
    Detection,
    DetectionClass,
    DetectionResult,
    ReportMetadata,
    SeverityThresholds,
)
from building_inspector.core.constants import (
    CLASS_DEFINITIONS,
    CLASS_ID_TO_NAME,
    CLASS_ID_TO_COLOR_BGR,
    CLASS_NAME_TO_ICON,
    CLASS_NAME_TO_CSS_COLOR,
    SEVERITY,
    classify_severity,
    severity_icon,
)

__all__ = [
    "Detection",
    "DetectionClass",
    "DetectionResult",
    "ReportMetadata",
    "SeverityThresholds",
    "CLASS_DEFINITIONS",
    "CLASS_ID_TO_NAME",
    "CLASS_ID_TO_COLOR_BGR",
    "CLASS_NAME_TO_ICON",
    "CLASS_NAME_TO_CSS_COLOR",
    "SEVERITY",
    "classify_severity",
    "severity_icon",
]
