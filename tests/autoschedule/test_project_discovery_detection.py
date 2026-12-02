"""The project-discovery detection layer — name, repository, capabilities,
health, the file walk with its exclusions, and the incremental diff. The
baseline put this module at 56%; the whole detection surface is pure logic
over the filesystem, so every branch is directly testable on tmp_path trees.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from autoschedule.config.schema import ProjectConfig
from autoschedule.discovery.project_discovery import (
    ProjectDiscoveryConfig,
    ProjectDiscoveryEngine,
)
from autoschedule.models import Project, ProjectHealth


def _engine(**cfg) -> ProjectDiscoveryEngine:
    return ProjectDiscoveryEngine(ProjectDiscoveryConfig(**cfg))


def _pconfig(root: Path, **ov) -> ProjectConfig:
    kw = dict(path=str(root), enabled=True, priority=5, max_concurrent_jobs=1)
    kw.update(ov)
    return ProjectConfig(**kw)


def _write(root: Path, rel: str, content: str = "x") -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


# --- project name detection -------------------------------------------------------


def test_name_from_package_json(tmp_path):
    _write(tmp_path, "package.json", '{"name": "web-app"}')
    engine = _engine()

    assert engine._detect_project_name(tmp_path) == "web-app"


def test_name_from_pyproject_pep621(tmp_path):
    _write(tmp_path, "pyproject.toml", '[project]\nname = "py-app"\n')
    engine = _engine()

    assert engine._detect_project_name(tmp_path) == "py-app"


def test_name_from_pyproject_poetry(tmp_path):
    _write(tmp_path, "pyproject.toml", '[tool.poetry]\nname = "poetry-app"\n')
    engine = _engine()

    assert engine._detect_project_name(tmp_path) == "poetry-app"


def test_name_from_go_mod_takes_the_last_segment(tmp_path):
    _write(tmp_path, "go.mod", "module example.com/deep/thing\n")
    engine = _engine()

    assert engine._detect_project_name(tmp_path) == "thing"


def test_name_falls_back_to_the_directory_name(tmp_path):
    engine = _engine()
    root = tmp_path / "fallback-dir"
    root.mkdir()

    assert engine._detect_project_name(root) == "fallback-dir"


def test_name_first_source_wins_over_the_later_ones(tmp_path):
    """package.json is checked first; the pyproject name must not override it."""
    _write(tmp_path, "package.json", '{"name": "from-node"}')
    _write(tmp_path, "pyproject.toml", '[project]\nname = "from-python"\n')
    engine = _engine()

    assert engine._detect_project_name(tmp_path) == "from-node"


def test_a_corrupt_manifest_does_not_raise(tmp_path):
    """The per-source try/except: a broken package.json must fall THROUGH to
    the next source, not crash discovery."""
    _write(tmp_path, "package.json", "not json at all {")
    _write(tmp_path, "pyproject.toml", '[project]\nname = "still-found"\n')
    engine = _engine()

    assert engine._detect_project_name(tmp_path) == "still-found"


def test_a_name_without_the_field_falls_through(tmp_path):
    _write(tmp_path, "package.json", '{"version": "1.0"}')
    _write(tmp_path, "go.mod", "module only-go\n")
    engine = _engine()

    assert engine._detect_project_name(tmp_path) == "only-go"


# --- repository detection ----------------------------------------------------------


def test_repository_detection_order(tmp_path):
    engine = _engine()

    git = tmp_path / "git"
    (git / ".git").mkdir(parents=True)
    hg = tmp_path / "hg"
    (hg / ".hg").mkdir(parents=True)
    svn = tmp_path / "svn"
    (svn / ".svn").mkdir(parents=True)
    bare = tmp_path / "bare"
    bare.mkdir()

    assert engine._detect_repository(git) == "git"
    assert engine._detect_repository(hg) == "mercurial"
    assert engine._detect_repository(svn) == "svn"
    assert engine._detect_repository(bare) == "none"


# --- capabilities ---------------------------------------------------------------------


def test_language_capabilities():
    engine = _engine()

    assert set(engine._detect_capabilities(Path("/tmp"), ["python"], [])) >= {
        "backend",
        "scripting",
        "data-science",
    }
    assert set(engine._detect_capabilities(Path("/tmp"), ["rust"], [])) >= {
        "systems",
        "performance",
        "cli",
    }
    assert set(engine._detect_capabilities(Path("/tmp"), ["csharp"], [])) >= {
        "enterprise",
        "backend",
        "desktop",
    }


def test_framework_capabilities():
    engine = _engine()

    assert "ssr" in engine._detect_capabilities(Path("/tmp"), [], ["nextjs"])
    assert "api" in engine._detect_capabilities(Path("/tmp"), [], ["fastapi"])
    assert "fullstack" in engine._detect_capabilities(Path("/tmp"), [], ["rails"])


def test_marker_files_add_capabilities(tmp_path):
    engine = _engine()
    _write(tmp_path, "Dockerfile")
    _write(tmp_path, "docker-compose.yml")
    _write(tmp_path, ".github/workflows/ci.yml")
    (tmp_path / "tests").mkdir()
    (tmp_path / "docs").mkdir()

    caps = engine._detect_capabilities(tmp_path, [], [])

    for cap in (
        "containerization",
        "orchestration",
        "ci-cd",
        "testing",
        "documentation",
    ):
        assert cap in caps


def test_capabilities_are_deduplicated_and_sorted():
    """python AND typescript BOTH contribute 'backend' — one entry, sorted."""
    engine = _engine()

    caps = engine._detect_capabilities(Path("/tmp"), ["python", "typescript"], [])

    assert caps == sorted(set(caps))
    assert caps.count("backend") == 1


def test_no_languages_means_no_language_capabilities():
    engine = _engine()

    caps = engine._detect_capabilities(Path("/tmp"), [], [])

    assert caps == []


# --- health ----------------------------------------------------------------------------


def test_health_unknown_without_a_build_config(tmp_path):
    engine = _engine()

    assert engine._detect_health(tmp_path) is ProjectHealth.UNKNOWN


def test_health_needs_attention_with_a_build_config(tmp_path):
    """MEASURED, REPORTED: a project WITH a build config is NEEDS_ATTENTION by
    default — the comment says real diagnostics would run, and it does not.
    Every build-configured project reads 'needs attention' until that lands."""
    engine = _engine()
    _write(tmp_path, "pyproject.toml", '[project]\nname = "p"\n')

    assert engine._detect_health(tmp_path) is ProjectHealth.NEEDS_ATTENTION


def test_health_detects_every_build_config_kind(tmp_path):
    engine = _engine()

    for name in (
        "package.json",
        "pyproject.toml",
        "Cargo.toml",
        "go.mod",
        "pom.xml",
        "build.gradle",
    ):
        root = tmp_path / name.replace(".", "_")
        root.mkdir()
        _write(root, name, "x")
        assert engine._detect_health(root) is ProjectHealth.NEEDS_ATTENTION


# --- the file walk ------------------------------------------------------------------------


def test_walk_skips_excluded_directories(tmp_path):
    engine = _engine()
    _write(tmp_path, "src/a.py")
    _write(tmp_path, "node_modules/dep.py")
    _write(tmp_path, ".git/config")
    config = _pconfig(tmp_path, excluded_dirs=["node_modules", ".git"])

    found = {
        str(p.relative_to(tmp_path))
        for p in engine._iter_project_files(tmp_path, config)
    }

    assert found == {"src/a.py"}


def test_walk_respects_max_scan_depth(tmp_path):
    engine = _engine()
    _write(tmp_path, "shallow.py")
    _write(tmp_path, "a/b/c/deep.py")
    config = _pconfig(tmp_path, max_scan_depth=2, excluded_dirs=[])

    found = {
        str(p.relative_to(tmp_path))
        for p in engine._iter_project_files(tmp_path, config)
    }

    assert "shallow.py" in found
    assert "a/b/c/deep.py" not in found


def test_walk_skips_files_over_the_size_limit(tmp_path):
    engine = _engine()
    _write(tmp_path, "small.py", "x")
    _write(tmp_path, "big.py", "y" * 5000)
    config = _pconfig(tmp_path, file_size_limit_mb=0.001, excluded_dirs=[])

    found = {p.name for p in engine._iter_project_files(tmp_path, config)}

    assert "small.py" in found
    assert "big.py" not in found


def test_walk_honours_excluded_file_patterns(tmp_path):
    engine = _engine()
    _write(tmp_path, "keep.py")
    _write(tmp_path, "skip.min.js")
    _write(tmp_path, "other.test.py")
    config = _pconfig(
        tmp_path, excluded_dirs=[], excluded_files=["*.min.js", "*.test.py"]
    )

    found = {p.name for p in engine._iter_project_files(tmp_path, config)}

    assert found == {"keep.py"}


def test_match_pattern_supports_the_wildcard_only():
    engine = _engine()

    assert engine._match_pattern("a.min.js", "*.min.js") is True
    assert engine._match_pattern("a.py", "a.py") is True
    assert engine._match_pattern("a.py", "b.py") is False
    # A pattern without a wildcard is an EXACT match, not a substring.
    assert engine._match_pattern("xa.py", "a.py") is False


def test_match_pattern_escapes_the_dot():
    engine = _engine()

    # The escaping runs FIRST, so every dot in the pattern is literal: '*.py'
    # requires a real dot, and '*.min.js' requires both.
    assert engine._match_pattern("a.py", "*.py") is True
    assert engine._match_pattern("a.min.js", "*.min.js") is True
    # No dot at all -> no match, even though '*' can absorb any prefix.
    assert engine._match_pattern("apy", "*.py") is False
    # The escaped dot is not a wildcard: 'x' does not stand in for it.
    assert engine._match_pattern("appxpy", "*.py") is False


# --- the incremental diff --------------------------------------------------------------------


def test_compare_projects_reports_the_changed_dimensions():
    """MEASURED, REPORTED: _compare_projects compares ONLY languages,
    frameworks, detected_capabilities and health — NOT the name, NOT the
    priority, NOT the repository. A rename or a priority bump produces an
    EMPTY change list, so an operator watching the diff sees nothing."""
    engine = _engine()
    old = Project.create("same", "/tmp")
    new = Project.create("same", "/tmp")
    new.name = "renamed"

    assert engine._compare_projects(old, new) == []


def test_compare_projects_reports_a_language_change():
    engine = _engine()
    old = Project.create("same", "/tmp")
    new = Project.create("same", "/tmp")
    new.languages.append("python")

    changes = engine._compare_projects(old, new)

    assert changes == ["Languages changed: [] -> ['python']"]


def test_compare_projects_reports_each_dimension_separately():
    engine = _engine()
    old = Project.create("same", "/tmp")
    new = Project.create("same", "/tmp")
    new.frameworks.append("react")
    new.detected_capabilities.append("frontend")
    new.health = ProjectHealth.NEEDS_ATTENTION

    changes = engine._compare_projects(old, new)

    # MEASURED: the health line renders the enum REPR, not the .value —
    # "ProjectHealth.UNKNOWN" rather than "unknown".
    assert changes == [
        "Frameworks changed: [] -> ['react']",
        "Capabilities changed: [] -> ['frontend']",
        "Health changed: ProjectHealth.UNKNOWN -> ProjectHealth.NEEDS_ATTENTION",
    ]


def test_compare_projects_is_empty_for_an_identical_project():
    engine = _engine()
    old = Project.create("same", "/tmp")
    new = Project.create("same", "/tmp")

    assert engine._compare_projects(old, new) == []
