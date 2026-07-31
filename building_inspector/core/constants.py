"""Detection class definitions and visual constants.

All detection class metadata is centralized here. Adding a new detection
category requires only ONE change: add an entry to CLASS_DEFINITIONS.
"""

from building_inspector.core.types import DetectionClass, SeverityThresholds

# ── Detection Classes ──────────────────────────────────────────────────────────
CLASS_DEFINITIONS: dict[int, DetectionClass] = {
    0: DetectionClass(
        id=0,
        name="裂缝",
        icon="🔴",
        color_bgr=(246, 130, 59),  # BGR: #3b82f6 blue
        color_css="#3b82f6",
    ),
    1: DetectionClass(
        id=1,
        name="脱皮",
        icon="🟠",
        color_bgr=(22, 115, 249),  # BGR: #f97316 orange
        color_css="#f97316",
    ),
    2: DetectionClass(
        id=2,
        name="醉酒行人",
        icon="🟣",
        color_bgr=(247, 85, 168),  # BGR: #a855f7 purple
        color_css="#a855f7",
    ),
    3: DetectionClass(
        id=3,
        name="入侵人员",
        icon="🚨",
        color_bgr=(68, 68, 239),  # BGR: #ef4444 red
        color_css="#ef4444",
    ),
}

# Derived lookup tables (computed once at import)
CLASS_ID_TO_NAME: dict[int, str] = {c.id: c.name for c in CLASS_DEFINITIONS.values()}
CLASS_ID_TO_COLOR_BGR: dict[int, tuple[int, int, int]] = {
    c.id: c.color_bgr for c in CLASS_DEFINITIONS.values()
}
CLASS_NAME_TO_ICON: dict[str, str] = {c.name: c.icon for c in CLASS_DEFINITIONS.values()}
CLASS_NAME_TO_CSS_COLOR: dict[str, str] = {
    c.name: c.color_css for c in CLASS_DEFINITIONS.values()
}

# ── Severity Thresholds ────────────────────────────────────────────────────────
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


# ── Chart Configuration ────────────────────────────────────────────────────────
CHART_HEIGHTS = {
    "trend": 350,
    "pie": 350,
    "line": 380,
    "donut": 380,
    "histogram": 380,
    "bar": 380,
    "confidence": 250,
}

# ── PDF Configuration ──────────────────────────────────────────────────────────
PDF_IMAGE_WIDTH = 170
PDF_IMAGE_MAX_HEIGHT = 240
PDF_IMAGE_MIN_HEIGHT = 40
PDF_MAX_IMAGES = 15

# ── Limits ─────────────────────────────────────────────────────────────────────
MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_IMAGE_DIMENSION = 2048  # pixels
MAX_BATCH_SIZE = 50
MAX_LIVE_DURATION_SECONDS = 3600  # 1 hour
ALERT_LOG_MAXLEN = 200

# ── Font Paths ─────────────────────────────────────────────────────────────────
CJK_FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",  # Microsoft YaHei (Windows)
    "C:/Windows/Fonts/simhei.ttf",  # SimHei (Windows fallback)
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",  # Noto (Linux)
    "/System/Library/Fonts/PingFang.ttc",  # PingFang (macOS)
]
