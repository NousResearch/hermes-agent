"""``get_python_path`` must name an interpreter that carries the runtime.

Every launcher Hermes renders (``gateway.cmd``/``.vbs``, cron runners, respawn argv) bakes this
answer in, so ``sys.executable`` is only correct when this process already runs under a venv.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_cli._launchers as launchers
import hermes_cli.gateway as gateway


def _venv_python(root: Path) -> Path:
    """An interpreter file inside a ``venv`` dir laid out for this host."""
    bin_dir = root / "venv" / ("Scripts" if sys.platform == "win32" else "bin")
    bin_dir.mkdir(parents=True)
    python = bin_dir / ("python.exe" if sys.platform == "win32" else "python")
    python.write_bytes(b"")
    return python


def test_a_committed_store_python_wins(monkeypatch, tmp_path):
    store = tmp_path / "store" / "python"
    store.parent.mkdir()
    store.write_bytes(b"")
    monkeypatch.setattr(launchers, "resolve_store_python", lambda root: store)
    assert gateway.get_python_path() == str(store)


def test_a_pm_install_names_its_managed_environment(monkeypatch, tmp_path):
    """A PM install keeps the interpreter beside the source copy (``environments/<hash>/venv``
    next to ``.../workspace``), records it in pm's manifest and nowhere the store lookup or an
    in-tree venv would find it. ``sys.executable`` there is the bare toolchain python the update
    ran under, which has no third-party wheels at all."""
    import pm.packages

    python = _venv_python(tmp_path)
    monkeypatch.setattr(launchers, "resolve_store_python", lambda root: None)
    monkeypatch.setattr(pm.packages, "Venv", lambda: SimpleNamespace(venv_dir=lambda: python.parent.parent))
    assert gateway.get_python_path() == str(python)


def test_a_checkout_venv_is_used_when_pm_has_none(monkeypatch):
    python = Path(sys.executable)
    monkeypatch.setattr(launchers, "resolve_store_python", lambda root: None)
    monkeypatch.setattr(gateway, "_managed_venv_python", lambda: None)
    monkeypatch.setattr(gateway, "_checkout_venv_python", lambda: python)
    assert gateway.get_python_path() == str(python)


def test_the_running_interpreter_is_the_last_resort(monkeypatch):
    monkeypatch.setattr(launchers, "resolve_store_python", lambda root: None)
    monkeypatch.setattr(gateway, "_managed_venv_python", lambda: None)
    monkeypatch.setattr(gateway, "_checkout_venv_python", lambda: None)
    assert gateway.get_python_path() == sys.executable


def test_a_missing_managed_venv_interpreter_is_not_claimed(monkeypatch, tmp_path):
    """``Venv().venv_dir()`` can name a directory that holds no interpreter (a half-built or
    removed environment); that must fall through instead of returning a dead path."""
    import pm.packages

    monkeypatch.setattr(launchers, "resolve_store_python", lambda root: None)
    monkeypatch.setattr(pm.packages, "Venv", lambda: SimpleNamespace(venv_dir=lambda: tmp_path / "gone"))
    monkeypatch.setattr(gateway, "_checkout_venv_python", lambda: None)
    assert gateway.get_python_path() == sys.executable