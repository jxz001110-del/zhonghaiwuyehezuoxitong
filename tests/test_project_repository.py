"""Tests for ProjectRepository (pure Python, no Streamlit)."""

import json
import tempfile
from pathlib import Path

import pytest

from building_inspector.core.types import Project
from building_inspector.services.project_repository import (
    DEFAULT_PROJECT_NAME,
    ProjectRepository,
)


@pytest.fixture
def repo() -> ProjectRepository:
    """在临时目录上创建仓库，测试结束后自动清理。"""
    with tempfile.TemporaryDirectory() as tmp:
        yield ProjectRepository(Path(tmp))


class TestCreate:
    def test_create_makes_dirs_and_meta(self, repo: ProjectRepository) -> None:
        project = repo.create("中海物业-3号楼外墙巡检", location="3号楼外墙")
        assert project.id.startswith("proj_")
        assert project.name == "中海物业-3号楼外墙巡检"
        assert project.location == "3号楼外墙"
        assert project.created_at
        assert project.updated_at

        # 目录结构
        assert repo.project_dir(project.id).is_dir()
        assert repo.reports_dir(project.id).is_dir()

        # meta.json 内容可被读回
        meta_path = repo.project_dir(project.id) / "meta.json"
        assert meta_path.exists()
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        assert data["id"] == project.id
        assert data["name"] == project.name

    def test_create_generates_unique_ids(self, repo: ProjectRepository) -> None:
        a = repo.create("项目A")
        b = repo.create("项目B")
        assert a.id != b.id


class TestGetAndExists:
    def test_get_returns_none_when_missing(self, repo: ProjectRepository) -> None:
        assert repo.get("proj_doesnotexist") is None

    def test_exists(self, repo: ProjectRepository) -> None:
        project = repo.create("项目")
        assert repo.exists(project.id) is True
        assert repo.exists("proj_missing") is False

    def test_get_roundtrip(self, repo: ProjectRepository) -> None:
        created = repo.create("项目", description="描述", location="位置")
        fetched = repo.get(created.id)
        assert fetched is not None
        assert fetched == created


class TestList:
    def test_list_empty_initially(self, repo: ProjectRepository) -> None:
        assert repo.list() == []

    def test_list_sorted_by_updated_desc(self, repo: ProjectRepository) -> None:
        a = repo.create("项目A")
        b = repo.create("项目B")
        repo.update(a.id, name="项目A改")  # 更新 A，使 A 的 updated_at 最新
        projects = repo.list()
        assert [p.id for p in projects] == [a.id, b.id]


class TestUpdate:
    def test_update_fields(self, repo: ProjectRepository) -> None:
        project = repo.create("旧名", description="旧描述", location="旧位置")
        updated = repo.update(
            project.id, name="新名", description="新描述", location="新位置"
        )
        assert updated is not None
        assert updated.name == "新名"
        assert updated.description == "新描述"
        assert updated.location == "新位置"

    def test_update_ignores_unknown_fields(self, repo: ProjectRepository) -> None:
        project = repo.create("项目")
        updated = repo.update(project.id, id="hacked", bogus="x")
        assert updated is not None
        assert updated.id == project.id  # id 不被白名单字段覆盖
        assert not hasattr(updated, "bogus")

    def test_update_missing_returns_none(self, repo: ProjectRepository) -> None:
        assert repo.update("proj_missing", name="x") is None


class TestDelete:
    def test_delete_removes_directory(self, repo: ProjectRepository) -> None:
        project = repo.create("待删除项目")
        assert repo.exists(project.id)
        assert repo.delete(project.id) is True
        assert repo.exists(project.id) is False
        assert not repo.project_dir(project.id).exists()

    def test_delete_missing_returns_false(self, repo: ProjectRepository) -> None:
        assert repo.delete("proj_missing") is False


class TestEnsureDefault:
    def test_creates_default_when_empty(self, repo: ProjectRepository) -> None:
        project = repo.ensure_default()
        assert project.name == DEFAULT_PROJECT_NAME
        assert repo.list()[0].id == project.id

    def test_returns_existing_when_not_empty(self, repo: ProjectRepository) -> None:
        existing = repo.create("已有项目")
        default = repo.ensure_default()
        assert default.id == existing.id
        assert len(repo.list()) == 1


class TestReportsDir:
    def test_reports_dir_path(self, repo: ProjectRepository) -> None:
        project = repo.create("项目")
        reports = repo.reports_dir(project.id)
        assert reports == repo.project_dir(project.id) / "reports"
        assert reports.is_dir()


class TestProjectType:
    def test_to_from_dict_roundtrip(self) -> None:
        project = Project(
            id="proj_abcd1234",
            name="测试项目",
            description="描述",
            location="位置",
            created_at="2026-01-01T00:00:00+00:00",
            updated_at="2026-01-02T00:00:00+00:00",
        )
        restored = Project.from_dict(project.to_dict())
        assert restored == project

    def test_from_dict_missing_fields(self) -> None:
        project = Project.from_dict({"id": "proj_x", "name": "n"})
        assert project.description == ""
        assert project.location == ""
        assert project.created_at == ""
        assert project.updated_at == ""
