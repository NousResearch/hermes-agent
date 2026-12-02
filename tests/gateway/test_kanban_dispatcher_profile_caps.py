"""The embedded dispatcher carries ``kanban.max_in_progress_per_profile`` maps intact.

Drives the real loader against a real config.yaml: the boot parse, the live
re-read, and the kwargs a board tick hands to ``dispatch_once``.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock

from gateway import kanban_watchers_dispatcher as kwd
from hermes_cli import kanban_db as kb
from hermes_cli.config import load_config
from hermes_cli.kanban_db_profile_caps import ProfileCaps

_MAP = 'kanban:\n  max_in_progress_per_profile:\n    coder: 2\n    "*": 3\n'


def _write(cfg_path, text):
    cfg_path.write_text(text, encoding="utf-8")
    st = os.stat(cfg_path)
    os.utime(cfg_path, (st.st_atime, st.st_mtime + 5))  # loaders may cache by mtime


def _dispatcher(tmp_path, monkeypatch, text):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg_path = home / "config.yaml"
    cfg_path.write_text(text, encoding="utf-8")
    settings = kwd._resolve_dispatcher_settings(load_config().get("kanban", {}), kb)
    return cfg_path, settings, kwd._KanbanDispatcher(MagicMock(), settings)


def test_a_map_reaches_dispatch_once_as_profile_caps(tmp_path, monkeypatch):
    _cfg, settings, dispatcher = _dispatcher(tmp_path, monkeypatch, _MAP)
    expected = ProfileCaps(default=3, by_profile={"coder": 2})
    assert settings.max_in_progress_per_profile == expected

    captured: dict = {}

    def fake_dispatch_once(conn, **kwargs):
        captured.update(kwargs)
        return kb.DispatchResult()

    monkeypatch.setattr(kwd._kbd(), "dispatch_once", fake_dispatch_once)
    dispatcher.tick_once_for_board(kb.DEFAULT_BOARD)
    assert captured["max_in_progress_per_profile"] == expected


def test_live_reread_applies_a_map_and_a_map_with_no_valid_entry_keeps_the_caps(tmp_path, monkeypatch):
    cfg_path, settings, dispatcher = _dispatcher(
        tmp_path, monkeypatch, "kanban:\n  max_in_progress_per_profile: 2\n",
    )
    assert settings.max_in_progress_per_profile == ProfileCaps(default=2)

    _write(cfg_path, _MAP)
    dispatcher.refresh_caps(load_config)
    assert settings.max_in_progress_per_profile == ProfileCaps(default=3, by_profile={"coder": 2})

    # Every entry invalid: lifting the caps would be a silent "unlimited".
    _write(cfg_path, "kanban:\n  max_in_progress_per_profile:\n    coder: 0\n")
    dispatcher.refresh_caps(load_config)
    assert settings.max_in_progress_per_profile == ProfileCaps(default=3, by_profile={"coder": 2})
