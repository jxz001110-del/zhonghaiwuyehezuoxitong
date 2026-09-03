"""类型化配置管理与校验。

将 config.yaml 的原始字典替换为校验过的、类型安全的配置对象。
采用 dataclass + __post_init__ 在构造时即行校验，提前暴露配置错误。

数据流: config.yaml → yaml.safe_load → AppConfig.from_yaml → 校验 → 全局单例
反向流: AppConfig.to_dict → yaml.safe_dump → config.yaml（API Key 不会写入文件）

核心数据类:
  CameraConfig   —— 摄像头配置，支持 RTSP 流和本地摄像头索引
  ReportConfig   —— 报告生成配置（输出目录、巡检员姓名、清理策略）
  LLMConfig      —— LLM/AI 助手配置，API Key 优先从环境变量读取
  AppConfig      —— 顶层应用配置，聚合以上所有配置
"""

from __future__ import annotations

import os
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
        """解析摄像头来源：整数索引（本地摄像头）或 RTSP URL 字符串。

        优先使用环境变量 BI_RTSP_USER / BI_RTSP_PASS 存储 RTSP 凭证，
        避免敏感信息写入配置文件。
        """
        # RTSP 凭证优先从环境变量读取（安全性）
        user = os.environ.get("BI_RTSP_USER", self.rtsp_username)
        password = os.environ.get("BI_RTSP_PASS", self.rtsp_password)
        if self.rtsp_host and user:
            return f"rtsp://{user}:{password}@{self.rtsp_host}:{self.rtsp_port}{self.rtsp_path}"
        try:
            return int(self.source)
        except ValueError:
            return self.source

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dict for YAML export.

        The ``rtsp_password`` field is intentionally excluded to match the
        security model of ``LLMConfig.to_dict()``.  Use the ``BI_RTSP_PASS``
        environment variable for persistent password storage.
        """
        return {
            "source": self.source,
            "rtsp_username": self.rtsp_username,
            "rtsp_host": self.rtsp_host,
            "rtsp_port": self.rtsp_port,
            "rtsp_path": self.rtsp_path,
        }


@dataclass
class ReportConfig:
    output_dir: str = "reports"
    inspector: str = "物业巡检员"
    max_age_days: int = 90
    max_total_mb: int = 500

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dict for YAML export."""
        return {
            "output_dir": self.output_dir,
            "inspector": self.inspector,
            "max_age_days": self.max_age_days,
            "max_total_mb": self.max_total_mb,
        }


@dataclass
class LLMConfig:
    """大语言模型 / AI 助手提供商配置。

    API Key 默认明文存储在 config.yaml 中。
    生产环境请设置环境变量 ``BI_LLM_API_KEY``，优先级高于配置文件。

    安全设计:
      - resolved_key 属性优先读取环境变量
      - to_dict() 序列化时故意排除 api_key，防止泄露到 YAML
    """

    provider: str = "openai"          # openai / deepseek / custom
    api_key: str = ""
    api_base: str = "https://api.openai.com/v1"
    model_name: str = "gpt-4o"

    @property
    def resolved_key(self) -> str:
        """Resolve API key: env var ``BI_LLM_API_KEY`` takes precedence."""
        return os.environ.get("BI_LLM_API_KEY", self.api_key)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dict for YAML export — key is never written."""
        return {
            "provider": self.provider,
            "api_base": self.api_base,
            "model_name": self.model_name,
        }


@dataclass
class AppConfig:
    """Validated application configuration.

    Load from a YAML file via ``AppConfig.from_yaml(path)``.
    All values are validated at construction time.
    """

    model_path: str = "models/best.pt"
    device: str = "cuda"  # 'cpu', 'cuda', or a device index like '0'
    confidence: float = 0.5
    iou: float = 0.45
    classes: dict[int, str] = field(default_factory=dict)
    camera: CameraConfig = field(default_factory=CameraConfig)
    report: ReportConfig = field(default_factory=ReportConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    projects_dir: str = "projects"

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

    @property
    def projects_abs_dir(self) -> Path:
        """Absolute path to the projects root directory."""
        p = Path(self.projects_dir)
        if not p.is_absolute():
            p = self._base_dir / p
        return p

    @property
    def _config_path(self) -> Path:
        """Absolute path to the backing config.yaml."""
        return self._base_dir / "config.yaml"

    # ── Serialization ────────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialize the entire config to a plain dict for YAML export.

        The ``llm.api_key`` is intentionally excluded from the output.
        """
        return {
            "model_path": self.model_path,
            "device": self.device,
            "confidence": self.confidence,
            "iou": self.iou,
            "classes": {str(k): v for k, v in self.classes.items()},
            "camera": self.camera.to_dict(),
            "report": self.report.to_dict(),
            "llm": self.llm.to_dict(),
            "projects_dir": self.projects_dir,
        }

    def write_yaml(self, path: str | Path | None = None) -> None:
        """Write the current configuration back to a YAML file.

        Args:
            path: Destination path. Defaults to ``{base_dir}/config.yaml``.

        Security note:
            The ``llm.api_key`` field is **never** serialized to YAML.
            Use the ``BI_LLM_API_KEY`` environment variable for persistent
            API key storage.
        """
        target = Path(path) if path else self._config_path
        data = self.to_dict()
        # Ensure parent directory exists
        target.parent.mkdir(parents=True, exist_ok=True)

        # Preserve original header comments from the existing config file
        # (hand-edited notes, RTSP password warnings, etc.)
        original_header_lines: list[str] = []
        if target.exists():
            for line in target.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped.startswith("#") or stripped == "":
                    original_header_lines.append(line)
                else:
                    break

        header = (
            "# 物业建筑智能检测系统 - 配置文件\n"
            "# 此文件由应用内设置页面自动生成，也可以手动编辑。\n"
            "# 安全警告：API 密钥请使用环境变量 BI_LLM_API_KEY，不要写入此文件！\n\n"
        )

        with open(target, "w", encoding="utf-8") as f:
            # If the original file had custom comments at the top, keep them
            if original_header_lines and not any(
                "此文件由应用内设置页面自动生成" in l for l in original_header_lines
            ):
                f.write("\n".join(original_header_lines) + "\n\n")
            else:
                f.write(header)
            yaml.safe_dump(data, f, allow_unicode=True, default_flow_style=False, sort_keys=False)

    # ── Factory ──────────────────────────────────────────────────────────────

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
            raw: dict[str, Any] = yaml.safe_load(f) or {}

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

        # Parse LLM config
        llm_raw = raw.get("llm", {})
        llm = LLMConfig(
            provider=str(llm_raw.get("provider", "openai")),
            api_key=os.environ.get("BI_LLM_API_KEY", llm_raw.get("api_key", "")),
            api_base=str(llm_raw.get("api_base", "https://api.openai.com/v1")),
            model_name=str(llm_raw.get("model_name", "gpt-4o")),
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
            llm=llm,
            projects_dir=str(raw.get("projects_dir", "projects")),
        )
        config._base_dir = base_dir
        return config
