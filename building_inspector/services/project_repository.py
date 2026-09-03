"""项目仓库 —— 项目中心架构的持久化层。

以 JSON 文件 + 目录结构实现项目隔离，无数据库依赖。
每个项目对应 ``<base_dir>/<project_id>/`` 目录，内含 ``meta.json`` 与 ``reports/`` 子目录。

存储布局::

    projects/
      proj_xxxxxxxx/
        meta.json        # Project.to_dict() 序列化结果
        reports/         # 该项目的 PDF 报告（初始为空目录）

设计要点:
  - 纯 Python 实现，不依赖 Streamlit，可直接被 pytest 测试
  - 所有读写均带编码 / 异常保护：文件不存在时返回 None / []，绝不抛异常
  - ``list()`` 按 ``updated_at`` 倒序返回
"""

from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from building_inspector.core.types import Project

# 默认项目名，用于 ensure_default() 在没有项目时兜底创建
DEFAULT_PROJECT_NAME = "默认巡检项目"

# 允许通过 update(**fields) 修改的字段白名单
_UPDATABLE_FIELDS = ("name", "description", "location")


def _now_iso() -> str:
    """返回当前 UTC 时间的 ISO 格式字符串。"""
    return datetime.now(timezone.utc).isoformat()


class ProjectRepository:
    """项目数据的磁盘仓库。

    Args:
        base_dir: 项目根目录（``projects/`` 目录的绝对路径）。
    """

    def __init__(self, base_dir: Path) -> None:
        self._base_dir = Path(base_dir)
        self._base_dir.mkdir(parents=True, exist_ok=True)

    # ── 路径 ──────────────────────────────────────────────────────────────

    def project_dir(self, project_id: str) -> Path:
        """返回项目目录 ``<base_dir>/<id>/``。"""
        return self._base_dir / project_id

    def reports_dir(self, project_id: str) -> Path:
        """返回项目报告目录 ``<base_dir>/<id>/reports/``。"""
        return self.project_dir(project_id) / "reports"

    def _meta_path(self, project_id: str) -> Path:
        """返回项目元数据文件 ``<base_dir>/<id>/meta.json``。"""
        return self.project_dir(project_id) / "meta.json"

    # ── 读写内部工具 ──────────────────────────────────────────────────────

    def _read_meta(self, project_id: str) -> dict[str, Any] | None:
        """读取项目 meta.json，文件缺失或解析失败返回 None。"""
        path = self._meta_path(project_id)
        if not path.exists():
            return None
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError, TypeError):
            return None

    def _write_meta(self, project: Project) -> None:
        """将项目序列化写入 meta.json（目录不存在时自动创建）。"""
        path = self._meta_path(project.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(project.to_dict(), f, ensure_ascii=False, indent=2)

    # ── 查询 ──────────────────────────────────────────────────────────────

    def list(self) -> list[Project]:
        """返回所有项目，按 ``updated_at`` 倒序。"""
        projects: list[Project] = []
        if not self._base_dir.exists():
            return projects
        for child in self._base_dir.iterdir():
            if not child.is_dir():
                continue
            data = self._read_meta(child.name)
            if data is None:
                continue
            projects.append(Project.from_dict(data))
        projects.sort(key=lambda p: p.updated_at, reverse=True)
        return projects

    def get(self, project_id: str) -> Project | None:
        """按 ID 返回项目，不存在返回 None。"""
        data = self._read_meta(project_id)
        if data is None:
            return None
        return Project.from_dict(data)

    def exists(self, project_id: str) -> bool:
        """判断项目是否存在。"""
        return self._meta_path(project_id).exists()

    # ── 写入 ──────────────────────────────────────────────────────────────

    def create(
        self, name: str, description: str = "", location: str = ""
    ) -> Project:
        """创建一个新项目，确保项目目录和 reports/ 目录存在并写入 meta.json。

        Args:
            name: 项目名。
            description: 项目描述（可选）。
            location: 巡检对象/区域（可选）。

        Returns:
            新创建的 ``Project`` 对象。
        """
        project_id = "proj_" + uuid.uuid4().hex[:8]
        now = _now_iso()
        project = Project(
            id=project_id,
            name=name,
            description=description,
            location=location,
            created_at=now,
            updated_at=now,
        )
        self.project_dir(project_id).mkdir(parents=True, exist_ok=True)
        self.reports_dir(project_id).mkdir(parents=True, exist_ok=True)
        self._write_meta(project)
        return project

    def update(self, project_id: str, **fields: Any) -> Project | None:
        """更新项目字段（仅白名单字段），并刷新 ``updated_at``。

        Args:
            project_id: 项目 ID。
            **fields: 待更新的字段，仅 ``name`` / ``description`` / ``location`` 生效。

        Returns:
            更新后的项目；项目不存在返回 None。
        """
        project = self.get(project_id)
        if project is None:
            return None
        for key, value in fields.items():
            if key in _UPDATABLE_FIELDS:
                setattr(project, key, value)
        project.updated_at = _now_iso()
        self._write_meta(project)
        return project

    def delete(self, project_id: str) -> bool:
        """删除整个项目目录。

        Args:
            project_id: 项目 ID。

        Returns:
            是否成功删除（项目不存在返回 False）。
        """
        project_dir = self.project_dir(project_id)
        if not project_dir.exists():
            return False
        shutil.rmtree(project_dir, ignore_errors=True)
        return True

    def ensure_default(self) -> Project:
        """若无任何项目则创建一个「默认巡检项目」，返回当前第一个项目。

        用于保证项目选择器始终至少有一个可选项目。
        """
        projects = self.list()
        if projects:
            return projects[0]
        return self.create(DEFAULT_PROJECT_NAME, "系统自动创建的默认项目")
