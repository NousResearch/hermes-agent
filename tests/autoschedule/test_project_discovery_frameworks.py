"""The project-discovery FRAMEWORK detection layer — the JSON-manifest path.

Line coverage put project_discovery.py at 300/400 (75.0%) with the whole
tests/autoschedule/ directory in place — the lowest percentage in the package.
The 100 uncovered statements were mostly two clusters: the package.json and
Python-manifest branches of `_detect_languages_frameworks` (31), and
`_get_git_metadata` (20). This file covers the first cluster.

Follows test_project_discovery_detection.py conventions: real tmp_path trees,
the engine's own config objects, no source reading.

Two things make this cluster worth pinning beyond the coverage number:

  - The two manifest paths read DIFFERENT sources: package.json parses JSON and
    inspects dependencies + devDependencies, while the Python side greps the RAW
    TEXT of pyproject/requirements/setup.py. A framework named only in
    devDependencies is therefore detected by the JS path and MISSED by the
    Python one — the asymmetry is invisible in the config.
  - `"nestjs" in str(deps).lower()` is a substring test over the WHOLE
    dependency map, not a key lookup, so any dependency whose NAME contains
    "nestjs" counts. The other seven are exact key lookups. That difference is
    easy to "fix" by accident.
"""

from __future__ import annotations

from pathlib import Path

from autoschedule.config.schema import ProjectConfig
from autoschedule.discovery.project_discovery import (
    ProjectDiscoveryConfig,
    ProjectDiscoveryEngine,
)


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


def _detect(root: Path, **ov):
    engine = _engine()
    return engine._detect_languages_frameworks(root, _pconfig(root, **ov))


# --- the package.json path ------------------------------------------------------------


def test_react_is_detected_from_package_json(tmp_path):
    """MEASURED: `package.json` alone yields NO language — `.json` is not in any
    extension list — so the JS language comes from a source file next to it. The
    manifest is what names the framework; the walk is what names the language."""
    _write(
        tmp_path,
        "package.json",
        '{"dependencies": {"react": "^18.0.0", "react-dom": "^18.0.0"}}',
    )
    _write(tmp_path, "src/index.js", "console.log(1)")

    langs, frameworks = _detect(tmp_path)

    assert frameworks == ["react"]
    assert "javascript" in langs


def test_the_ui_frameworks_each_get_their_own_name(tmp_path):
    """MEASURED: five of the seven npm lookups are distinct exact keys, and each
    maps to a DIFFERENT framework name than the key itself — @angular/core ->
    angular, next -> nextjs, nuxt -> nuxt. Pinned so a rename cannot silently
    change what the operator sees."""
    cases = {
        "vue": "vue",
        "@angular/core": "angular",
        "svelte": "svelte",
        "next": "nextjs",
        "nuxt": "nuxt",
    }
    for dep, expected in cases.items():
        root = Path(tmp_path) / dep.replace("/", "_")
        root.mkdir()
        _write(root, "package.json", f'{{"dependencies": {{"{dep}": "^1.0.0"}}}}')

        _langs, frameworks = _detect(root)

        assert frameworks == [expected], dep


def test_dev_dependencies_count_as_much_as_dependencies(tmp_path):
    """MEASURED, REPORTED — the asymmetry: the JS path merges dependencies AND
    devDependencies, so a build-time framework is detected. The Python path
    below greps raw file text and cannot make that distinction. A framework that
    is only a dev dependency is found by one path and not the other, and nothing
    in the config says so."""
    _write(
        tmp_path,
        "package.json",
        '{"devDependencies": {"react": "^18.0.0"}}',
    )

    _langs, frameworks = _detect(tmp_path)

    assert frameworks == ["react"]


def test_nestjs_is_a_substring_test_over_the_whole_map(tmp_path):
    """MEASURED, REPORTED: `"nestjs" in str(deps).lower()` — a substring test over
    the stringified dependency MAP, not a key lookup. So "@nestjs/core" matches
    only because the serialized map contains the substring; a dependency named
    "nestjs-utils" would also match. The other seven lookups are exact keys."""
    _write(
        tmp_path,
        "package.json",
        '{"dependencies": {"@nestjs/core": "^10.0.0"}}',
    )

    _langs, frameworks = _detect(tmp_path)

    assert frameworks == ["nestjs"]


def test_express_and_fastify_are_detected(tmp_path):
    _write(
        tmp_path,
        "package.json",
        '{"dependencies": {"express": "^4.0.0"}, "devDependencies": {"fastify": "^4.0.0"}}',
    )

    _langs, frameworks = _detect(tmp_path)

    assert sorted(frameworks) == ["express", "fastify"]


def test_an_unknown_dependency_yields_no_frameworks(tmp_path):
    _write(
        tmp_path,
        "package.json",
        '{"dependencies": {"left-pad": "^1.0.0"}}',
    )

    _langs, frameworks = _detect(tmp_path)

    assert frameworks == []


def test_a_corrupt_package_json_yields_no_frameworks_and_no_raise(tmp_path):
    """MEASURED: the JSON branch is wrapped in `except Exception: pass`, so
    malformed JSON is a silent no-op — the language detection from extensions
    still runs, but no framework is reported and nothing raises."""
    _write(tmp_path, "package.json", '{"dependencies": { this is not json')

    # Manifest-only tree: no source file next to it, so no language either.
    _langs, frameworks = _detect(tmp_path)

    assert frameworks == []


# --- the Python-manifest path ----------------------------------------------------------


def test_the_python_manifests_are_grepped_as_raw_text(tmp_path):
    """MEASURED: the Python path reads the file as TEXT and lowercases it, so a
    framework named anywhere — including in a comment or an extras group — is
    detected. There is no parsing, so a project that merely MENTIONS fastapi
    in prose is reported as a fastapi project."""
    for name in ("pyproject.toml", "requirements.txt", "setup.py"):
        root = Path(tmp_path) / name
        root.mkdir()
        _write(root, name, "# we do not use FastAPI here\nrequests\n")

        _langs, frameworks = _detect(root)

        assert frameworks == ["fastapi"], name


def test_each_python_framework_maps_to_its_own_name(tmp_path):
    cases = {
        "django": "django",
        "flask": "flask",
        "starlette": "starlette",
        "pydantic": "pydantic",
    }
    for needle, expected in cases.items():
        root = Path(tmp_path) / needle
        root.mkdir()
        _write(root, "requirements.txt", f"{needle}==1.0.0\n")

        _langs, frameworks = _detect(root)

        assert frameworks == [expected], needle


def test_the_python_match_is_case_insensitive(tmp_path):
    _write(tmp_path, "requirements.txt", "Django==4.2\n")

    _langs, frameworks = _detect(tmp_path)

    assert frameworks == ["django"]


def test_an_unreadable_manifest_is_a_silent_no_op(tmp_path):
    """MEASURED: the Python branch is also `except Exception: pass`. A manifest
    that raises on read (here: a directory in its place) yields no frameworks
    and no error."""
    (tmp_path / "requirements.txt").mkdir()

    _langs, frameworks = _detect(tmp_path)

    assert frameworks == []
