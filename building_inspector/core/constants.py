"""检测类别定义与可视化常量。

所有检测类别的元数据集中在此模块。新增检测类别只需在 CLASS_DEFINITIONS
中添加一条记录，其余查找表（CLASS_ID_TO_NAME、CLASS_ID_TO_COLOR_BGR 等）
自动生成，无需手动维护。

设计原则: 单一数据源（Single Source of Truth）—— 所有派生查找表从
CLASS_DEFINITIONS 自动计算，避免数据不一致。

模块导出的常量:
  类别相关: CLASS_DEFINITIONS, CLASS_ID_TO_NAME, CLASS_ID_TO_COLOR_BGR,
            CLASS_NAME_TO_ICON, CLASS_NAME_TO_CSS_COLOR
  阈值相关: SEVERITY, classify_severity(), severity_icon()
  图表配置: CHART_HEIGHTS
  PDF配置:  PDF_IMAGE_WIDTH/HEIGHT, PDF_MAX_IMAGES
  限制常量: MAX_IMAGE_DIMENSION, MAX_BATCH_SIZE 等
  字体路径: CJK_FONT_CANDIDATES
"""

from building_inspector.core.types import DetectionClass, SeverityThresholds

# ── 检测类别定义（9类：钢筋外露、锈迹、裂缝、脱落、泛碱、层离、阶梯裂缝、霉变、渗水）──
# 每个类别包含: ID、中文名称、emoji图标、BGR绘制颜色、CSS颜色
CLASS_DEFINITIONS: dict[int, DetectionClass] = {
    0: DetectionClass(
        id=0,
        name="钢筋外露",
        icon="🔩",
        color_bgr=(246, 130, 59),  # BGR: #3b82f6 blue
        color_css="#3b82f6",
    ),
    1: DetectionClass(
        id=1,
        name="锈迹",
        icon="🟤",
        color_bgr=(22, 115, 249),  # BGR: #f97316 orange
        color_css="#f97316",
    ),
    2: DetectionClass(
        id=2,
        name="裂缝",
        icon="🔴",
        color_bgr=(68, 68, 239),  # BGR: #ef4444 red
        color_css="#ef4444",
    ),
    3: DetectionClass(
        id=3,
        name="脱落",
        icon="🟠",
        color_bgr=(94, 197, 34),  # BGR: #22c55e green
        color_css="#22c55e",
    ),
    4: DetectionClass(
        id=4,
        name="泛碱",
        icon="⚪",
        color_bgr=(247, 85, 168),  # BGR: #a855f7 purple
        color_css="#a855f7",
    ),
    5: DetectionClass(
        id=5,
        name="层离",
        icon="🧱",
        color_bgr=(8, 179, 234),  # BGR: #eab308 yellow
        color_css="#eab308",
    ),
    6: DetectionClass(
        id=6,
        name="阶梯裂缝",
        icon="🪜",
        color_bgr=(233, 165, 14),  # BGR: #0ea5e9 sky
        color_css="#0ea5e9",
    ),
    7: DetectionClass(
        id=7,
        name="霉变",
        icon="🟢",
        color_bgr=(166, 184, 20),  # BGR: #14b8a6 teal
        color_css="#14b8a6",
    ),
    8: DetectionClass(
        id=8,
        name="渗水",
        icon="💧",
        color_bgr=(241, 102, 99),  # BGR: #6366f1 indigo
        color_css="#6366f1",
    ),
}

# 派生查找表（在 import 时自动计算，避免手动维护）
CLASS_ID_TO_NAME: dict[int, str] = {c.id: c.name for c in CLASS_DEFINITIONS.values()}
CLASS_ID_TO_COLOR_BGR: dict[int, tuple[int, int, int]] = {
    c.id: c.color_bgr for c in CLASS_DEFINITIONS.values()
}
CLASS_NAME_TO_ICON: dict[str, str] = {c.name: c.icon for c in CLASS_DEFINITIONS.values()}
CLASS_NAME_TO_CSS_COLOR: dict[str, str] = {
    c.name: c.color_css for c in CLASS_DEFINITIONS.values()
}

# ── 严重程度阈值（严重 > 20 处，一般 > 5 处，否则良好）──
SEVERITY = SeverityThresholds()


def classify_severity(total_damages: int) -> str:
    """Classify inspection severity based on total damage count.

    Args:
        total_damages: Total number of detected damages.

    Returns:
        '严重' if > SEVERITY.severe, '一般' if > SEVERITY.moderate, else '良好'.
    """
    if total_damages > SEVERITY.severe:
        return "严重"
    if total_damages > SEVERITY.moderate:
        return "一般"
    return "良好"


def severity_icon(severity: str) -> str:
    """Return an emoji icon for a given severity level."""
    return {"严重": "🔴", "一般": "🟡", "良好": "🟢"}.get(severity, "⚪")


# ── 图表配置（Plotly 图表高度，像素）──
CHART_HEIGHTS = {
    "trend": 350,
    "pie": 350,
    "line": 380,
    "donut": 380,
    "histogram": 380,
    "bar": 380,
    "confidence": 250,
}

# ── PDF 报告配置 ──
PDF_IMAGE_WIDTH = 170       # PDF 中图片宽度 (mm)
PDF_IMAGE_MAX_HEIGHT = 240  # PDF 中图片最大高度 (mm)
PDF_IMAGE_MIN_HEIGHT = 40   # PDF 中图片最小高度 (mm)
PDF_MAX_IMAGES = 15         # 单份报告最多嵌入图片数

# ── 系统限制 ──
MAX_IMAGE_DIMENSION = 2048  # 图片最大边长 (像素)，超限自动缩放
MAX_BATCH_SIZE = 50         # 批量巡检最大图片数
MAX_LIVE_DURATION_SECONDS = 3600  # 实时监控最大运行时长: 1 小时
ALERT_LOG_MAXLEN = 200      # 告警日志最大条数

# ── 中文字体路径候选列表（按平台顺序查找）──
CJK_FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",  # Microsoft YaHei (Windows)
    "C:/Windows/Fonts/simhei.ttf",  # SimHei (Windows 备用)
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",  # Noto (Linux)
    "/System/Library/Fonts/PingFang.ttc",  # PingFang (macOS)
]
