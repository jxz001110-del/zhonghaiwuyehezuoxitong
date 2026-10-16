"""核心域数据类型 —— 纯数据类，无依赖。

所有检测相关的数据结构集中定义于此，不依赖 Streamlit、OpenCV 等外部库。
便于单元测试和服务间数据传递。

数据类:
  DetectionClass      —— 检测类别定义（ID、名称、图标、颜色），不可变
  Detection            —— 单条检测结果（类别名、置信度、边界框），不可变
  DetectionResult      —— 一次检测运行的结果聚合（包含所有检测列表 + 统计）
  SeverityThresholds   —— 严重程度分级阈值，不可变
  ReportMetadata       —— 巡检报告元数据，不可变
  Project              —— 巡检项目实体（项目中心的顶层对象）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DetectionClass:
    """Immutable definition of a single detection category.

    Attributes:
        id: Integer class ID matching YOLO model output.
        name: Chinese display name.
        icon: Emoji icon for UI rendering.
        color_bgr: OpenCV BGR color tuple for bounding boxes.
        color_css: CSS hex color string for charts and badges.
    """

    id: int
    name: str
    icon: str
    color_bgr: tuple[int, int, int]
    color_css: str


@dataclass(frozen=True)
class Detection:
    """A single detection result from the YOLO model.

    Attributes:
        class_name: Human-readable class name (e.g. '裂缝').
        class_id: Integer class ID.
        confidence: Confidence score in [0, 1].
        bbox: Bounding box as (x1, y1, x2, y2) in pixel coordinates.
        mask: Instance segmentation polygon as ((x, y), ...) in pixel
            coordinates, or None when the model outputs boxes only.
    """

    class_name: str
    class_id: int
    confidence: float
    bbox: tuple[int, int, int, int]
    mask: tuple[tuple[float, float], ...] | None = None


@dataclass
class DetectionResult:
    """Aggregate result of a detection run on one or more images.

    Attributes:
        detections: List of all individual detections.
        source: Identifying name (filename, camera ID, batch label).
        image_count: Number of source images processed.
        processing_time_ms: Total processing time in milliseconds.
    """

    detections: list[Detection] = field(default_factory=list)
    source: str = ""
    image_count: int = 0
    processing_time_ms: float = 0.0

    @property
    def total_count(self) -> int:
        """检测总数（便捷属性）。"""
        return len(self.detections)

    @property
    def class_counts(self) -> dict[str, int]:
        """按类别统计检测数，如 {'裂缝': 5, '脱皮': 3}。"""
        counts: dict[str, int] = {}
        for d in self.detections:
            counts[d.class_name] = counts.get(d.class_name, 0) + 1
        return counts


@dataclass(frozen=True)
class SeverityThresholds:
    """巡检严重程度分级阈值。

    分类规则:
      - 损伤数 > 20 → '严重' (红色)
      - 损伤数 > 5  → '一般' (黄色)
      - 否则        → '良好' (绿色)
    """

    severe: int = 20
    moderate: int = 5


@dataclass(frozen=True)
class ReportMetadata:
    """Metadata for a generated inspection report."""

    id: str
    filename: str
    date: str  # ISO-format datetime string
    location: str
    image_count: int
    damage_count: int
    severity: str  # '严重' | '一般' | '良好'
    size_kb: int
    inspector: str
    project_id: str = ""  # 所属项目 ID，默认空字符串表示未关联项目（向后兼容）


@dataclass
class Project:
    """巡检项目实体 —— 项目中心架构的顶层对象。

    一个「项目」对应一个巡检对象/任务（如某栋楼的外墙巡检），
    所有检测数据、报告与配置都挂在该项目目录下、按项目隔离。

    Attributes:
        id: 项目唯一 ID，形如 ``"proj_xxxxxxxx"``。
        name: 项目名，如 ``"中海物业-3号楼外墙巡检"``。
        description: 项目描述（可选）。
        location: 巡检对象/区域（可选）。
        created_at: 创建时间，ISO 格式字符串。
        updated_at: 最近更新时间，ISO 格式字符串。
    """

    id: str
    name: str
    description: str = ""
    location: str = ""
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        """序列化为可写盘的普通字典（用于 meta.json 持久化）。"""
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "location": self.location,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Project:
        """从字典反序列化（读取 meta.json 时使用），缺失字段回退为空值。"""
        return cls(
            id=str(data.get("id", "")),
            name=str(data.get("name", "")),
            description=str(data.get("description", "")),
            location=str(data.get("location", "")),
            created_at=str(data.get("created_at", "")),
            updated_at=str(data.get("updated_at", "")),
        )
