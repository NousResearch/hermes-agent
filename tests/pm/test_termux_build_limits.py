"""Native PM children receive bounded build defaults without losing isolation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from pm.environment import PythonEnvironment
from pm.store import current_target


KEYS = ("UV_CONCURRENT_BUILDS", "UV_CONCURRENT_INSTALLS", "UV_CONCURRENT_DOWNLOADS",
        "CARGO_BUILD_JOBS", "CMAKE_BUILD_PARALLEL_LEVEL", "MAKEFLAGS",
        "UV_PROJECT_ENVIRONMENT", "UV_PYTHON")


def _child_environment(tmp_path, overrides):
    engine = PythonEnvironment(
        uv=Path(sys.executable), python=Path(sys.executable),
        destination=tmp_path / "venv", cache=tmp_path / "cache", env=overrides,
    )
    code = "import json,os; print(json.dumps({k: os.getenv(k) for k in " + repr(KEYS) + "}))"
    result = engine._run(["-c", code], cwd=tmp_path, timeout=10)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_native_child_has_build_limits_and_pm_owned_paths(tmp_path):
    observed = _child_environment(tmp_path, {
        "UV_CONCURRENT_BUILDS": "64", "UV_PROJECT_ENVIRONMENT": "/wrong-project",
        "UV_PYTHON": "/wrong-python",
    })
    assert observed["UV_PROJECT_ENVIRONMENT"] == str(tmp_path / "venv")
    assert observed["UV_PYTHON"] == sys.executable
    if current_target().endswith("-bionic"):
        assert {k: observed[k] for k in KEYS[:6]} == {
            "UV_CONCURRENT_BUILDS": "1", "UV_CONCURRENT_INSTALLS": "1",
            "UV_CONCURRENT_DOWNLOADS": "2", "CARGO_BUILD_JOBS": "1",
            "CMAKE_BUILD_PARALLEL_LEVEL": "1", "MAKEFLAGS": "-j1",
        }
    else:
        assert all(observed[k] is None for k in KEYS[:6])


def test_explicit_compiler_limits_survive_native_child_boundary(tmp_path):
    observed = _child_environment(tmp_path, {
        "CARGO_BUILD_JOBS": "2", "CMAKE_BUILD_PARALLEL_LEVEL": "2", "MAKEFLAGS": "-j2",
    })
    assert observed["CARGO_BUILD_JOBS"] == "2"
    assert observed["CMAKE_BUILD_PARALLEL_LEVEL"] == "2"
    assert observed["MAKEFLAGS"] == "-j2"
