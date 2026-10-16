"""PDF 巡检报告生成（含中文字体支持）。

从原始 app.py 中单体 make_pdf() 重构而来，采用关注点分离：
  FontManager     —— 负责 CJK 字体探测与注册
  ReportBuilder   —— 负责报告页面构建（封面、统计、图片页）
  get_report_builder() —— 便捷工厂函数

报告结构:
  第1页: 封面（标题、来源、日期、损伤统计、评级）
  第2页: 统计页（分类计数 + 百分比）
  第3-N页: 检测图片页（最多 PDF_MAX_IMAGES=15 张）

依赖: fpdf2 库，通过 CJK_FONT_CANDIDATES 自动探测系统可用中文字体
"""

from __future__ import annotations

import logging
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fpdf import FPDF

from building_inspector.core.types import Detection
from building_inspector.core.constants import (
    CJK_FONT_CANDIDATES,
    PDF_IMAGE_WIDTH,
    PDF_IMAGE_MIN_HEIGHT,
    PDF_IMAGE_MAX_HEIGHT,
    PDF_MAX_IMAGES,
    classify_severity,
)
from building_inspector.services.analytics import compute_class_counts

logger = logging.getLogger(__name__)


class FontManager:
    """Manages Chinese font loading for PDF generation.

    Probes system paths and falls back gracefully.
    """

    def __init__(self) -> None:
        self._font_path: Optional[str] = None
        self._loaded: bool = False

    def find_font(self) -> Optional[str]:
        """Probe known system paths for a CJK-capable font.

        Returns:
            Path to the first found font, or None.
        """
        for path in CJK_FONT_CANDIDATES:
            if os.path.exists(path):
                self._font_path = path
                logger.info("Found CJK font: %s", path)
                return path
        logger.warning("No CJK font found. PDF reports will lack Chinese character support.")
        return None

    def register(self, pdf: FPDF) -> bool:
        """Register a CJK font with an FPDF instance.

        字体注册是「每个 FPDF 实例」独立的，而 FontManager 在进程内被共享
        （见 get_report_builder）。因此每次都必须在传入的 pdf 上重新 add_font，
        不能因为之前注册过就跳过——否则第二次生成报告时 pdf 上没有 CN 字体，
        执行 set_font("CN", ...) 会抛 FPDFException: Undefined font。

        Args:
            pdf: FPDF instance to register the font with.

        Returns:
            True if a CJK font was successfully registered on this instance.
        """
        for path in CJK_FONT_CANDIDATES:
            if not os.path.exists(path):
                continue
            try:
                pdf.add_font("CN", "", path)
                pdf.add_font("CN", "B", path)
            except Exception:
                logger.warning("Font %s unusable, trying next candidate.", path)
                continue
            self._font_path = path
            self._loaded = True
            logger.info("Registered CJK font: %s", path)
            return True
        logger.warning("No usable CJK font found. PDF reports will lack Chinese character support.")
        self._loaded = False
        return False

    @property
    def available(self) -> bool:
        return self._loaded


class ReportBuilder:
    """Builds inspection PDF reports from detection results.

    Usage::

        builder = ReportBuilder(font_manager, output_dir)
        path = builder.build(detections, images, source="巡检")
    """

    def __init__(self, font_manager: FontManager, output_dir: Path) -> None:
        self.font_manager = font_manager
        self.output_dir = output_dir

    def build(
        self,
        detections: list[Detection],
        images: list[np.ndarray],
        source: str = "巡检",
    ) -> Optional[str]:
        """Generate a complete inspection PDF report.

        Args:
            detections: All detection results.
            images: Annotated images to embed.
            source: Source label for the cover page.

        Returns:
            Absolute path to the generated PDF, or None on failure.
        """
        counts = compute_class_counts(detections)
        total = len(detections)
        severity = classify_severity(total)

        pdf = FPDF()
        pdf.set_auto_page_break(True, 15)
        has_cn = self.font_manager.register(pdf)

        self._build_cover(pdf, has_cn, source, len(images), total, severity)
        self._build_statistics(pdf, has_cn, counts, total)
        self._build_image_pages(pdf, has_cn, images)

        # Write to disk
        os.makedirs(self.output_dir, exist_ok=True)
        fpath = self.output_dir / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        try:
            pdf.output(str(fpath))
            logger.info("PDF report saved to %s.", fpath)
            return str(fpath)
        except (OSError, PermissionError) as e:
            logger.exception("Failed to write PDF to %s.", fpath)
            return None

    def _build_cover(
        self,
        pdf: FPDF,
        has_cn: bool,
        source: str,
        image_count: int,
        total_damages: int,
        severity: str,
    ) -> None:
        """Render the cover page."""
        pdf.add_page()
        if has_cn:
            pdf.set_font("CN", "B", 26)
            pdf.set_text_color(30, 60, 120)
            pdf.ln(50)
            pdf.cell(0, 18, "建筑结构巡检报告", align="C")
            pdf.ln(24)
            pdf.set_font("CN", "", 13)
            pdf.set_text_color(80, 80, 80)
            pdf.cell(0, 10, f"巡检来源: {source[:100]}", align="C")
            pdf.ln(9)
            pdf.cell(
                0, 10, f"巡检日期: {datetime.now().strftime('%Y-%m-%d %H:%M')}", align="C"
            )
            pdf.ln(9)
            pdf.cell(0, 10, f"巡检图片: {image_count} 张", align="C")
            pdf.ln(9)
            pdf.cell(0, 10, f"检测损伤: {total_damages} 处 | 评级: {severity}", align="C")

    def _build_statistics(
        self,
        pdf: FPDF,
        has_cn: bool,
        counts: dict[str, int],
        total: int,
    ) -> None:
        """Render the statistics page."""
        pdf.add_page()
        font_name = "CN" if has_cn else "Helvetica"
        pdf.set_font(font_name, "B", 16)
        pdf.set_text_color(30, 60, 120)
        pdf.cell(0, 12, "检测统计", align="L")
        pdf.ln(14)
        pdf.set_font(font_name, "", 11)
        pdf.set_text_color(60, 60, 60)

        # 统计项按本次实际检出的类别动态生成，避免写死旧类别导致漏统计
        if counts:
            items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        else:
            items = [("本次未检出缺陷", 0)]
        for key, cnt in items:
            pct = f"{cnt / total * 100:.1f}%" if total else "0%"
            pdf.cell(0, 8, f"  {key}: {cnt} 处 ({pct})", align="L")
            pdf.ln(7)

        pdf.ln(6)
        pdf.set_font(font_name, "", 10)
        pdf.set_text_color(128, 128, 128)
        pdf.cell(0, 8, "Powered by Building Inspector Pro · AI-Driven Inspection", align="C")

    def _build_image_pages(
        self,
        pdf: FPDF,
        has_cn: bool,
        images: list[np.ndarray],
    ) -> None:
        """Render image pages with proper temp file cleanup."""
        for i, img in enumerate(images[:PDF_MAX_IMAGES]):
            pdf.add_page()
            if has_cn:
                pdf.set_font("CN", "B", 12)
                pdf.set_text_color(30, 60, 120)
                pdf.cell(0, 8, f"检测图片 {i + 1}")
                pdf.ln(6)

            if img is None or img.size == 0:
                continue

            tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
            try:
                cv2.imwrite(tmp.name, img)
                w = PDF_IMAGE_WIDTH
                h = max(
                    PDF_IMAGE_MIN_HEIGHT,
                    min(w * img.shape[0] / max(img.shape[1], 1), PDF_IMAGE_MAX_HEIGHT),
                )
                pdf.image(tmp.name, x=10, w=w, h=h)
            finally:
                try:
                    os.unlink(tmp.name)
                except OSError:
                    pass


# ── Convenience factory ────────────────────────────────────────────────────────
_font_manager: Optional[FontManager] = None
_builder: Optional[ReportBuilder] = None


def get_report_builder(output_dir: Path) -> ReportBuilder:
    """Get or create a shared ReportBuilder instance.

    Args:
        output_dir: Directory for generated PDFs.

    Returns:
        Configured ReportBuilder.
    """
    global _font_manager, _builder
    if _font_manager is None:
        _font_manager = FontManager()
    if _builder is None or _builder.output_dir != output_dir:
        _builder = ReportBuilder(_font_manager, output_dir)
    return _builder
