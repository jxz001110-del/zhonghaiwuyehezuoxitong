"""核心域数据类型 —— 纯数据类，无依赖。

所有检测相关的数据结构集中定义于此，不依赖 Streamlit、OpenCV 等外部库。
便于单元测试和服务间数据传递。

数据类:
  DetectionClass      —— 检测类别定义（ID、名称、图标、颜色），不可变
  Detection            —— 单条检测结果（类别名、置信度、边界框），不可变
  DetectionResult      —— 一次检测运行的结果聚合（包含所有检测列表 + 统计）
  SeverityThresholds   —— 严重程度分级阈值，不可变
  ReportMetadata       —— 巡检报告元数据，不可变
"""

from dataclasses import dataclass, field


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
    """

    class_name: str
    class_id: int
    confidence: float
    bbox: tuple[int, int, int, int]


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
