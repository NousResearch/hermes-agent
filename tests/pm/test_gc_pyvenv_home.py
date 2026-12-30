"""Regression for #169174: gc must keep store Python named by a venv's pyvenv.cfg home."""

from __future__ import annotations

from pathlib import Path

from pm import cli, environments
from pm.filesystem import native
from pm.lock import Facts
from pm.store import Store


def _store_with_python(root: Path, name: str) -> Path:
    entry = root / name
    entry.mkdir()
    (entry / "python.exe").write_bytes(b"fixture")
    (entry / "Lib").mkdir()
    (entry / "Lib" / "encodings.py").write_text("# keep\n", encoding="utf-8")
    return entry


def _write_cfg(cfg: Path, home: Path) -> None:
    """Write ``home`` the way uv does: ordinary spelling, never Store's ``\\\\?\\`` form."""
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(f"home = {native(home)}\nversion = 3.14.9\n", encoding="utf-8")


def test_gc_keeps_store_python_named_by_environment_pyvenv_home(tmp_path, monkeypatch):
    """A Python entry absent from facts but still named by installs/*/environments/*/venv
    must survive gc: deleting it bricks every venv built on it (#169174)."""
    home = tmp_path / "hermes"
    tools = home / "tools"
    tools.mkdir(parents=True)
    installs = home / "installs"
    monkeypatch.setattr(environments, "installs_root", lambda: installs)

    kept = _store_with_python(tools, "python-3.14.9+20261021-win32-x64")
    orphan = _store_with_python(tools, "python-orphan-win32-x64")
    # Windows-style home: the store entry itself (not entry/bin).
    _write_cfg(
        installs / "checkout" / "environments" / "gen-aaa" / "venv" / "pyvenv.cfg",
        kept,
    )
    Facts(tools / "facts.json")  # empty facts: no pin claims either entry

    removed, kept_count = cli._gc_store(Store(tools), Facts(tools / "facts.json"))
    assert removed == 1
    assert kept_count == 1
    assert kept.is_dir() and (kept / "Lib" / "encodings.py").is_file()
    assert not orphan.exists()


def test_gc_keeps_store_python_named_by_pm_runtime_pyvenv_home(tmp_path, monkeypatch):
    """pm-runtime generations are venvs too: their home must root the keep set."""
    home = tmp_path / "hermes"
    tools = home / "tools"
    tools.mkdir(parents=True)
    installs = home / "installs"
    monkeypatch.setattr(environments, "installs_root", lambda: installs)

    kept = _store_with_python(tools, "python-3.14.7+20260901-win32-x64")
    orphan = tools / "fetch-deadbeef"
    orphan.mkdir()
    # POSIX-style home under the entry (bin/), still names the same store entry.
    _write_cfg(
        installs / "checkout" / "pm-runtime" / "generations" / "abc123" / "pyvenv.cfg",
        kept / "bin",
    )
    (kept / "bin").mkdir()

    removed, kept_count = cli._gc_store(Store(tools), Facts(tools / "facts.json"))
    assert removed == 1
    assert kept_count == 1
    assert kept.is_dir()
    assert not orphan.exists()


def test_gc_still_reclaims_python_no_venv_references(tmp_path, monkeypatch):
    """Without a pyvenv.cfg home into the store, an unpinned entry remains garbage."""
    home = tmp_path / "hermes"
    tools = home / "tools"
    tools.mkdir(parents=True)
    installs = home / "installs"
    installs.mkdir()
    monkeypatch.setattr(environments, "installs_root", lambda: installs)

    stale = _store_with_python(tools, "python-stale-win32-x64")
    _write_cfg(
        installs / "checkout" / "environments" / "gen-bbb" / "venv" / "pyvenv.cfg",
        Path("/usr/bin"),  # external interpreter: not a store keep-root
    )

    removed, kept_count = cli._gc_store(Store(tools), Facts(tools / "facts.json"))
    assert removed == 1
    assert kept_count == 0
    assert not stale.exists()
