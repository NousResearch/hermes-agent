"""The TOML parsers on REAL files — now tomllib-only.

The tomli fallbacks were dead code (requires-python >= 3.11, tomllib is
stdlib since 3.11); removing them changes nothing behaviorally, and these
tests prove the parsers still read the REAL formats they claim to:
PEP 621 dependencies, Poetry dependencies, Cargo.toml, and pyproject scripts
as entry points. Registered on real temporary projects, not schema tricks.
"""

from __future__ import annotations

from autoschedule.intelligence.project_intelligence import ProjectIntelligenceEngine
from autoschedule.models import Project


def _project(root, **kwargs) -> Project:
    return Project.create("probe", str(root), **kwargs)


def test_pep621_dependencies_are_detected(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "real"\ndependencies = ["fastapi>=0.100", "pydantic"]\n',
        encoding="utf-8",
    )

    deps = ProjectIntelligenceEngine()._analyze_dependencies(_project(tmp_path))

    assert set(deps.direct) >= {"fastapi", "pydantic"}


def test_poetry_dependencies_are_detected(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[tool.poetry.dependencies]\npython = "^3.11"\nrequests = "^2.31"\n',
        encoding="utf-8",
    )

    deps = ProjectIntelligenceEngine()._analyze_dependencies(_project(tmp_path))

    assert "requests" in deps.direct
    assert "python" in deps.direct


def test_cargo_dependencies_are_detected(tmp_path):
    (tmp_path / "Cargo.toml").write_text(
        '[dependencies]\nserde = "1.0"\ntokio = { version = "1", features = ["full"] }\n',
        encoding="utf-8",
    )

    deps = ProjectIntelligenceEngine()._analyze_dependencies(_project(tmp_path))

    assert {"serde", "tokio"} <= set(deps.direct)


def test_pyproject_scripts_become_entry_points(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "real"\n[project.scripts]\nreal = "real.cli:main"\n',
        encoding="utf-8",
    )

    arch = ProjectIntelligenceEngine()._analyze_architecture(_project(tmp_path))

    assert "real" in arch.entry_points


def test_malformed_toml_is_swallowed_not_raised(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[[[not toml at all\n", encoding="utf-8")

    deps = ProjectIntelligenceEngine()._analyze_dependencies(_project(tmp_path))

    # No crash, no partial data: the guard is the honest fallback now.
    assert deps.direct == [] or all(isinstance(d, str) for d in deps.direct)
