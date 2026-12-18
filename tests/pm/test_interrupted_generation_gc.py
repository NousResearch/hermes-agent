"""A dependency build a kill interrupts is reclaimed by the next collection, not a day later (#147606)."""
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli.runtime_state import collect_generations, lease_directory
from pm import packages

REPO = Path(__file__).resolve().parents[2]


def _killed_mid_build(generation: Path) -> None:
    """Start a build's generation in another process and kill it there, as a container stop does."""
    code = ("import os, sys; from pathlib import Path; from pm.environments import mark_generation\n"
            "g = Path(sys.argv[1]); g.mkdir(parents=True); mark_generation(g, complete=False); os._exit(9)\n")
    assert subprocess.run([sys.executable, "-c", code, str(generation)], cwd=REPO, check=False).returncode == 9


def _finished(generation: Path) -> None:
    from pm.environments import mark_generation

    generation.mkdir(parents=True)
    mark_generation(generation, complete=False)
    mark_generation(generation, complete=True)


def test_collects_interrupted_build_without_retiring_recent_generations(tmp_path, monkeypatch):
    from pm import environments
    from hermes_cli import runtime_state

    state = tmp_path / "install"
    generations = state / "environments"
    candidates = {name: generations / name for name in ("selected", "recent", "interrupted", "busy")}
    for name in ("selected", "recent"):
        _finished(candidates[name])
    for name in ("interrupted", "busy"):
        _killed_mid_build(candidates[name])

    monkeypatch.setattr(runtime_state, "install_state_dir", lambda _: state)
    monkeypatch.setattr(environments, "selected_venv", lambda _: candidates["selected"] / "venv")
    release = lease_directory(candidates["busy"])
    try:
        assert collect_generations(tmp_path) == [candidates["interrupted"]]
        assert not candidates["interrupted"].exists()
        assert all(candidates[name].is_dir() for name in ("selected", "recent", "busy"))
    finally:
        release()


def test_venv_apply_marks_its_generation_incomplete_until_it_finishes(tmp_path, monkeypatch):
    """Drive the real build entry point: mid-build its generation carries the marker."""
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text('[project]\nname = "core"\nversion = "0.1.0"\n', encoding="utf-8")
    state = tmp_path / "state"
    monkeypatch.setattr("pm.environments.install_state_dir", lambda _p: state)
    monkeypatch.setattr("pm.native_build.source_build_environment", lambda _p: None)
    seen = []

    class _KilledEnv:
        python = Path("python")

        def create(self):
            (generation,) = (state / "environments").iterdir()
            seen.extend(sorted(p.name for p in generation.iterdir()))
            raise KeyboardInterrupt  # stands in for the kill the collector must outlive

    monkeypatch.setattr("pm.environment.managed_environment", lambda *a, **kw: _KilledEnv())
    monkeypatch.setattr("pm.plugins_state.enabled_plugins_ordered", lambda **kw: {})
    with pytest.raises(KeyboardInterrupt):
        packages.Venv(project).apply([], plugin_dirs=[])
    assert seen == [".build-incomplete", ".lease-managed"]
