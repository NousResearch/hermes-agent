"""The symlink layouts of ``test_borrowed_home_launch.py``: a borrower whose ``installs`` (and ``tools``) link onto the owner's.

Its own module because a per-test POSIX mark cannot stack under that file's module-level ``platforms("any")``
(the conftest rejects two marks on one test). Here the gate is module-level, so the Windows lane never imports the
file and Linux/macOS run the cases -- tests/AGENTS.md, "Use the marker, never a bare ``skipif``". The helpers and
fixtures are the launch module's own.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from hermes_cli import venv_sync
from pm.environments import install_key, owning_home_root, store_root
from tests.hermes_cli.test_borrowed_home_launch import (
    _checkout,
    _home,
    _no_tool_downloads as _no_tool_downloads_fixture,
    _state,
    completion_tail as _completion_tail_fixture,
)

pytestmark = pytest.mark.platforms("posix")  # symlinks need no privilege here; the Windows lane never imports this file

# The launch module's fixtures under their pytest names (the alias keeps ruff's unused-import check quiet).
completion_tail = _completion_tail_fixture
_no_tool_downloads = _no_tool_downloads_fixture


def test_a_borrower_symlinking_the_owners_state_still_borrows(tmp_path, monkeypatch):
    """A per-task home shares the owner's whole state by symlinking installs and tools
    at it. State that resolves onto the owner's through that symlink is not ownership: the
    task root's own paths die with it, so the launch still borrows and a publication under
    it keeps binding the owner's interpreter -- never a launcher that breaks for every
    later hermes once the task home is deleted."""
    import os

    from hermes_cli import _launchers

    default = tmp_path / ".hermes"
    root = _checkout(tmp_path, monkeypatch)
    entry = default / "tools" / "python-owner"
    python = entry / ("python.exe" if os.name == "nt" else "bin/python3")
    python.parent.mkdir(parents=True)
    python.touch()
    (default / "tools" / "facts.json").write_text(json.dumps(
        {"schema": 1, "packages": {"python": {"version": "fixture", "entry": entry.name}}}), encoding="utf-8")
    _state(default, root)
    _home(monkeypatch, default)
    local = root / ".hermes" / "bin"
    published = {Path(path): Path(path).read_bytes() for path in _launchers.ensure_install_launchers(root, local)}
    assert published, "the owner published its launchers"

    task = tmp_path / "task-run" / "hermes-home"
    task.mkdir(parents=True)
    (task / "installs").symlink_to(default / "installs")
    (task / "tools").symlink_to(default / "tools")
    _home(monkeypatch, task)
    assert owning_home_root(root) == default
    assert store_root(root) == default / "tools"
    republished = {Path(path): Path(path).read_bytes() for path in _launchers.ensure_install_launchers(root, local)}
    assert republished == published, "a publication under the task home rebound the shared launcher"


def test_a_sync_into_the_owners_state_leaves_the_owner_its_tail(tmp_path, monkeypatch, completion_tail):
    """Through an ``installs`` symlink the borrower's sync makes the owner's environment current,
    so it must record the tail for the owner's next launch instead of letting it vanish."""
    import pm
    from hermes_cli import _launchers

    default = tmp_path / ".hermes"
    root = _checkout(tmp_path, monkeypatch)
    _state(default, root)
    task = tmp_path / "task"
    task.mkdir()
    (task / "installs").symlink_to(default / "installs")
    _home(monkeypatch, task)
    synced = default / "installs" / install_key(root) / "synced"
    monkeypatch.setattr(pm, "venv_is_current", lambda **kw: synced.is_file())
    monkeypatch.setattr(pm, "sync_venv", lambda *a, **kw: synced.touch())
    monkeypatch.setattr(_launchers, "resolve_store_python", lambda _: Path(sys.executable))
    monkeypatch.setattr(venv_sync, "publish_launchers", lambda *a, **kw: None)

    assert venv_sync.prepare_launch(root, []) is not None  # the borrower relaunches into its synced env
    assert completion_tail == [], "the borrower ran the checkout's tail"
    assert venv_sync.completion_pending_path(root).is_file(), "the borrower spent the owner's tail"

    _home(monkeypatch, default)
    assert venv_sync.prepare_launch(root, []) is None
    assert len(completion_tail) == 1, "the owner's tail was lost"
    assert not venv_sync.completion_pending_path(root).exists()
