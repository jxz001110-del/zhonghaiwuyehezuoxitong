"""Core domain logic: types, constants, model, detection, image utilities."""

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
