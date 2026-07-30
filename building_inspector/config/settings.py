"""Typed configuration management with validation.

Replaces the raw dict from config.yaml with a validated, typed configuration
object that fails fast with clear error messages.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class CameraConfig:
    source: str = "0"
    rtsp_username: str = ""
    rtsp_password: str = ""
    rtsp_host: str = ""
    rtsp_port: int = 554
    rtsp_path: str = "/stream"

    @property
    def source_identifier(self) -> int | str:
        """Parse camera source: integer index or RTSP URL string."""
        # Prefer environment variable for RTSP credentials
        user = os.environ.get("BI_RTSP_USER", self.rtsp_username)
        password = os.environ.get("BI_RTSP_PASS", self.rtsp_password)
        if self.rtsp_host and user:
            return f"rtsp://{user}:{password}@{self.rtsp_host}:{self.rtsp_port}{self.rtsp_path}"
        try:
            return int(self.source)
        except ValueError:
            return self.source


@dataclass
class ReportConfig:
    output_dir: str = "reports"
    inspector: str = "物业巡检员"
    max_age_days: int = 90
    max_total_mb: int = 500


@dataclass
class AppConfig:
    """Validated application configuration.

    Load from a YAML file via ``AppConfig.from_yaml(path)``.
    All values are validated at construction time.
    """

    model_path: str = "models/best.pt"
    device: str = "cpu"  # 'cpu', 'cuda', or a device index like '0'
    confidence: float = 0.5
    iou: float = 0.45
    classes: dict[int, str] = field(default_factory=dict)
    camera: CameraConfig = field(default_factory=CameraConfig)
    report: ReportConfig = field(default_factory=ReportConfig)

    # Runtime paths (set after loading)
    _base_dir: Path = field(default_factory=Path.cwd, repr=False)

    def __post_init__(self) -> None:
        """Validate all fields after initialization."""
        if not 0.0 < self.confidence <= 1.0:
            raise ValueError(
                f"confidence must be in (0, 1], got {self.confidence}"
            )
        if not 0.0 <= self.iou <= 1.0:
            raise ValueError(f"iou must be in [0, 1], got {self.iou}")
        if self.device not in ("cpu", "cuda") and not self.device.isdigit():
            raise ValueError(
                f"device must be 'cpu', 'cuda', or an integer index, got '{self.device}'"
            )

    @property
    def model_abs_path(self) -> Path:
        """Absolute path to the model weights file."""
        p = Path(self.model_path)
        if not p.is_absolute():
            p = self._base_dir / p
        return p

    @property
    def report_abs_dir(self) -> Path:
        """Absolute path to the report output directory."""
        p = Path(self.report.output_dir)
        if not p.is_absolute():
            p = self._base_dir / p
        return p

    @classmethod
    def from_yaml(cls, path: str | Path) -> AppConfig:
        """Load and validate configuration from a YAML file.

        Args:
            path: Path to config.yaml.

        Returns:
            A validated ``AppConfig`` instance.

        Raises:
            FileNotFoundError: If the config file does not exist.
            yaml.YAMLError: If the YAML is invalid.
            ValueError: If any config value is invalid.
        """
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_path, encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f)

        base_dir = config_path.parent.resolve()

        # Parse camera config
        cam_raw = raw.get("camera", {})
        camera = CameraConfig(
            source=str(cam_raw.get("source", "0")),
            rtsp_username=cam_raw.get("rtsp_username", ""),
            rtsp_password=cam_raw.get("rtsp_password", ""),
            rtsp_host=cam_raw.get("rtsp_host", ""),
            rtsp_port=int(cam_raw.get("rtsp_port", 554)),
            rtsp_path=cam_raw.get("rtsp_path", "/stream"),
        )

        # Parse report config
        rpt_raw = raw.get("report", {})
        report = ReportConfig(
            output_dir=rpt_raw.get("output_dir", "reports"),
            inspector=rpt_raw.get("inspector", "物业巡检员"),
            max_age_days=int(rpt_raw.get("max_age_days", 90)),
            max_total_mb=int(rpt_raw.get("max_total_mb", 500)),
        )

        # Parse classes: keys are stored as ints in YAML but may be loaded as int
        classes: dict[int, str] = {}
        for k, v in raw.get("classes", {}).items():
            classes[int(k)] = str(v)

        config = cls(
            model_path=str(raw.get("model_path", "models/best.pt")),
            device=str(raw.get("device", "cpu")),
            confidence=float(raw.get("confidence", 0.5)),
            iou=float(raw.get("iou", 0.45)),
            classes=classes,
            camera=camera,
            report=report,
        )
        config._base_dir = base_dir
        return config
