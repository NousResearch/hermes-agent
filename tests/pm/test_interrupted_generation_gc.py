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
    # A build child that outlived its killed parent writes again while the collector removes
    # the tree: the generation keeps its markers for the next collection instead of leaking.
    interrupted = candidates["interrupted"]
    (interrupted / "venv").mkdir()
    real_rmtree = runtime_state.shutil.rmtree

    def child_still_writing(path, *args, **kwargs):
        real_rmtree(path, *args, **kwargs)
        (interrupted / "venv").mkdir(exist_ok=True)

    release = lease_directory(candidates["busy"])
    try:
        monkeypatch.setattr(runtime_state.shutil, "rmtree", child_still_writing)
        assert collect_generations(tmp_path) == []
        assert sorted(p.name for p in interrupted.iterdir()) == [".build-incomplete", ".lease-managed", "venv"]
        monkeypatch.setattr(runtime_state.shutil, "rmtree", real_rmtree)
        assert collect_generations(tmp_path) == [interrupted]
        assert not interrupted.exists()
        assert all(candidates[name].is_dir() for name in ("selected", "recent", "busy"))
    finally:
        release()


def test_write_after_final_scan_keeps_generation_marked_for_next_collection(tmp_path, monkeypatch):
    """A late child write between the emptiness scan and the marker unlink must not orphan the tree."""
    from hermes_cli import runtime_state

    state = tmp_path / "install"
    interrupted = state / "environments" / "interrupted"
    _killed_mid_build(interrupted)
    monkeypatch.setattr(runtime_state, "install_state_dir", lambda _: state)
    monkeypatch.setattr("pm.environments.selected_venv", lambda _: state / "environments" / "selected" / "venv")
    real_unlink = Path.unlink

    def late_write_then_unlink(self, *args, **kwargs):
        if self.parent == interrupted:
            (interrupted / "venv").mkdir(exist_ok=True)
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", late_write_then_unlink)
    assert collect_generations(tmp_path) == []
    monkeypatch.setattr(Path, "unlink", real_unlink)
    assert collect_generations(tmp_path) == [interrupted]
    assert not interrupted.exists()


@pytest.mark.parametrize("killed", [True, False])
def test_venv_apply_marks_its_generation_incomplete_until_it_finishes(tmp_path, monkeypatch, killed):
    """Drive the real build entry point: the marker is there mid-build and gone once it finishes."""
    from hermes_cli import runtime_state
    from pm import environments

    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text('[project]\nname = "core"\nversion = "0.1.0"\n', encoding="utf-8")
    (project / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    state = tmp_path / "state"
    monkeypatch.setattr("pm.environments.install_state_dir", lambda _p: state)
    monkeypatch.setattr(runtime_state, "install_state_dir", lambda _p: state)
    monkeypatch.setattr("pm.native_build.source_build_environment", lambda _p: None)
    seen = []

    class _Env:
        python = Path("python")

        def create(self):
            (generation,) = (state / "environments").iterdir()
            seen.extend(sorted(p.name for p in generation.iterdir()))
            if killed:
                raise KeyboardInterrupt  # stands in for the kill the collector must outlive

        def check(self, _lock):
            pass

    monkeypatch.setattr("pm.environment.managed_environment", lambda *a, **kw: _Env())
    monkeypatch.setattr("pm.plugins_state.enabled_plugins_ordered", lambda **kw: {})
    monkeypatch.setattr("pm.workspace.lock_and_sync", lambda *a, root, **kw: root.mkdir(parents=True))
    if killed:
        with pytest.raises(KeyboardInterrupt):
            packages.Venv(project).apply([], plugin_dirs=[])
        assert seen == [".build-incomplete", ".lease-managed"]
        return
    built = packages.Venv(project).apply([], plugin_dirs=[])["environment"].parent
    assert seen == [".build-incomplete", ".lease-managed"]
    assert not (built / ".build-incomplete").exists()
    # Finished and replaced, it keeps the day's grace a process started from it may still need.
    monkeypatch.setattr(environments, "selected_venv", lambda _p: tmp_path / "other" / "venv")
    assert collect_generations(project) == []
    assert built.is_dir()
