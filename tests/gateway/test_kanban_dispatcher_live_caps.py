"""The embedded dispatcher re-reads its concurrency caps every tick.

Editing ``kanban.max_in_progress`` (or ``max_in_progress_per_profile`` /
``max_spawn``) used to need a gateway restart, and a restart strands every
in-flight worker. These drive the real loader against a real config.yaml.
"""

from __future__ import annotations

import asyncio
import logging
import os
from unittest.mock import MagicMock

from gateway import kanban_watchers as kw
from gateway import kanban_watchers_dispatcher as kwd
from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli.config import load_config


def _write(cfg_path, text):
    cfg_path.write_text(text, encoding="utf-8")
    st = os.stat(cfg_path)
    os.utime(cfg_path, (st.st_atime, st.st_mtime + 5))  # loaders may cache by mtime


def _home(tmp_path, monkeypatch, text):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg_path = home / "config.yaml"
    cfg_path.write_text(text, encoding="utf-8")
    return cfg_path


def test_cap_edits_apply_without_a_restart_and_a_bad_read_keeps_them(tmp_path, monkeypatch):
    cfg_path = _home(tmp_path, monkeypatch, "kanban:\n  max_in_progress: 3\n  max_in_progress_per_profile: 2\n")
    settings = kwd._resolve_dispatcher_settings(load_config().get("kanban", {}), kb)
    dispatcher = kwd._KanbanDispatcher(MagicMock(), settings)

    _write(cfg_path, "kanban:\n  max_in_progress: 12\n  max_in_progress_per_profile: 5\n  max_spawn: 4\n")
    dispatcher.refresh_caps(load_config)
    assert (settings.max_in_progress, settings.max_in_progress_per_profile, settings.max_spawn) == (12, 5, 4)

    # Tightening obeys too, and dropping a key returns it to its boot meaning.
    _write(cfg_path, "kanban:\n  max_in_progress: 1\n")
    dispatcher.refresh_caps(load_config)
    assert (settings.max_in_progress, settings.max_in_progress_per_profile, settings.max_spawn) == (1, None, None)

    def boom():
        raise RuntimeError("config.yaml is mid-write")

    dispatcher.refresh_caps(boom)
    assert settings.max_in_progress == 1


def test_default_assignee_edits_apply_without_a_restart(tmp_path, monkeypatch):
    """A ``kanban.default_assignee`` set after boot must route unassigned ready
    cards on the next tick, not park them silently until a restart."""
    cfg_path = _home(tmp_path, monkeypatch, "kanban:\n  max_in_progress: 1\n")
    settings = kwd._resolve_dispatcher_settings(load_config().get("kanban", {}), kb)
    assert settings.default_assignee is None
    dispatcher = kwd._KanbanDispatcher(MagicMock(), settings)

    _write(cfg_path, "kanban:\n  max_in_progress: 1\n  default_assignee: worker\n")
    dispatcher.refresh_caps(load_config)
    assert settings.default_assignee == "worker"

    # Removing the key returns to the boot meaning: skip unassigned cards.
    _write(cfg_path, "kanban:\n  max_in_progress: 1\n")
    dispatcher.refresh_caps(load_config)
    assert settings.default_assignee is None

    # A typo'd (non-string) value keeps the last good value instead of raising
    # out of the tick; blank means the same as absent.
    _write(cfg_path, "kanban:\n  max_in_progress: 1\n  default_assignee: worker\n")
    dispatcher.refresh_caps(load_config)
    _write(cfg_path, "kanban:\n  max_in_progress: 1\n  default_assignee: 42\n")
    dispatcher.refresh_caps(load_config)
    assert settings.default_assignee == "worker"
    _write(cfg_path, "kanban:\n  max_in_progress: 1\n  default_assignee: '  '\n")
    dispatcher.refresh_caps(load_config)
    assert settings.default_assignee is None


def test_a_typod_default_assignee_does_not_block_a_pause(tmp_path, monkeypatch):
    cfg_path = _home(tmp_path, monkeypatch, "kanban:\n  default_assignee: worker\n")
    settings = kwd._resolve_dispatcher_settings(load_config().get("kanban", {}), kb)
    dispatcher = kwd._KanbanDispatcher(MagicMock(), settings)

    _write(cfg_path, "kanban:\n  max_spawn: 0\n  default_assignee: [worker]\n")
    dispatcher.refresh_caps(load_config)
    assert (settings.max_spawn, settings.default_assignee) == (0, "worker")


def test_a_paused_board_stays_paused_through_a_half_saved_or_typod_config(tmp_path, monkeypatch):
    """An editor mid-save leaves an empty or cut-off file; the loader's defaults must not lift a pause."""
    paused = "kanban:\n  max_spawn: 0\n  max_in_progress: 1\n  max_in_progress_per_profile: 1\n"
    cfg_path = _home(tmp_path, monkeypatch, paused)
    settings = kwd._resolve_dispatcher_settings(load_config().get("kanban", {}), kb)
    dispatcher = kwd._KanbanDispatcher(MagicMock(), settings)
    caps = lambda: (settings.max_spawn, settings.max_in_progress, settings.max_in_progress_per_profile)

    for untrusted in ("", "kanban:\n", paused.replace("max_spawn: 0", "max_spawn: zero"),
                      paused.replace("max_in_progress: 1\n", "max_in_progress: one\n")):
        _write(cfg_path, untrusted)
        dispatcher.refresh_caps(load_config)
        assert caps() == (0, 1, 1), untrusted

    # A save that lands while the tick is reading: the caps read the empty file, the file is whole again after.
    _write(cfg_path, paused)

    def load_during_a_save():
        _write(cfg_path, "")
        cfg = load_config()
        _write(cfg_path, paused)
        return cfg

    dispatcher.refresh_caps(load_during_a_save)
    assert caps() == (0, 1, 1)

    # The restored file can carry the signature it had before the save (same bytes, and the
    # kernel's coarse timestamp clock gives both writes one mtime/ctime), so the read itself
    # must notice it paired a truncated load with the whole file.
    from hermes_cli import config_backend
    with monkeypatch.context() as same_tick:
        same_tick.setattr(config_backend, "config_cache_version_or_none", lambda _path: ("same-tick",))
        dispatcher.refresh_caps(load_during_a_save)
    assert caps() == (0, 1, 1)

    # The next good save applies as usual.
    _write(cfg_path, "kanban:\n  max_spawn: 2\n  max_in_progress: 4\n")
    dispatcher.refresh_caps(load_config)
    assert caps() == (2, 4, None)


def test_the_gateway_loop_applies_a_cap_edit_and_stays_quiet_otherwise(tmp_path, monkeypatch, caplog):
    """Drives the real watcher loop; a method the loop never calls would fail here."""
    cfg_path = _home(tmp_path, monkeypatch, "kanban:\n  max_in_progress: 3\n")
    kanban_cfg = load_config().get("kanban", {})
    seen: dict = {"caps": []}

    class _RecordingDispatcher(kwd._KanbanDispatcher):
        def auto_decompose_tick(self, auto_decompose_per_tick):
            return 0

        def ready_nonempty(self):
            return False

        def tick_once(self):
            seen["caps"].append(self.settings.max_in_progress)
            if len(seen["caps"]) == 1:
                _write(cfg_path, "kanban:\n  max_in_progress: 9\n")
            if len(seen["caps"]) >= 3:
                runner._running = False
            return []

    monkeypatch.setattr(kw, "_KanbanDispatcher", _RecordingDispatcher)
    monkeypatch.setattr(kw, "_kanban_dispatch_allowed", lambda: True)
    monkeypatch.setattr(kw, "_resolve_auto_decompose_settings", lambda _lc: (False, 3))
    monkeypatch.setattr(kw, "_log_spawn_results", lambda _results: True)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(kw.asyncio, "sleep", lambda _s: real_sleep(0))

    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner._kanban_dispatcher_boot = lambda: (load_config, kb, kanban_cfg)
    runner._release_kanban_dispatcher_lock = lambda: None

    async def _no_wait(interval):
        return None

    runner._sleep_between_ticks = _no_wait
    caplog.set_level(logging.INFO, logger=kwd.logger.name)

    asyncio.run(runner._kanban_dispatcher_watcher())

    assert seen["caps"] == [3, 9, 9]
    cap_lines = [r.getMessage() for r in caplog.records if "max_in_progress" in r.getMessage()]
    # One boot line and one change line; unchanged ticks log nothing.
    assert cap_lines == [
        "kanban dispatcher: max_in_progress=3",
        "kanban dispatcher: max_in_progress 3 -> 9 (config changed; applies without a restart)",
    ]


def test_a_managed_null_override_does_not_block_a_later_pause(tmp_path, monkeypatch):
    """A managed ``max_in_progress: null`` legitimately replaces the file's value; reading that as
    a half-saved load would reject every later refresh, so a new ``max_spawn: 0`` pause never lands."""
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("kanban:\n  max_in_progress: null\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    cfg_path = _home(tmp_path, monkeypatch, "kanban:\n  max_in_progress: 3\n")
    settings = kwd._resolve_dispatcher_settings(load_config().get("kanban", {}), kb)
    dispatcher = kwd._KanbanDispatcher(MagicMock(), settings)

    _write(cfg_path, "kanban:\n  max_in_progress: 3\n  max_spawn: 0\n")
    dispatcher.refresh_caps(load_config)
    assert settings.max_spawn == 0
