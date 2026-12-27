"""The embedded dispatcher re-reads its concurrency caps every tick.

Editing ``kanban.max_in_progress`` (or ``max_in_progress_per_profile`` /
``max_spawn``) used to need a gateway restart, and a restart strands every
in-flight worker. These drive the real loader against a real config.yaml.
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gateway import kanban_watchers as kw
from gateway import kanban_watchers_dispatcher as kwd
from gateway.restart_when_idle import cancel_update_pause
from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_decompose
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


@pytest.mark.parametrize("when", ["pending", "refresh", "decompose", "cleanup", "guard", "draining", "external"])
def test_restart_holds_ready_card_but_keeps_reaping(tmp_path, monkeypatch, caplog, when):
    """A restart may arrive while the watcher is off the event loop (#176560). Time limits stay
    enforced: a hung card nobody ends would hold up the very restart that waits for it."""
    _home(tmp_path, monkeypatch, "kanban:\n  auto_decompose: true\n")
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_HOME", raising=False)
    kb.init_db()
    with closing(kbc.connect()) as conn:
        card = kb.create_task(conn, title="Next report", assignee="default")
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner._restart_requested = when == "pending"
    runner._draining = when == "draining"
    runner._external_drain_active = when == "external"
    runner._kanban_dispatcher_boot = lambda: (load_config, kb, load_config()["kanban"])
    runner._serving_state = lambda: "running"
    runner._scale_to_zero_status = lambda *_: None
    tick = 1
    reaped, limits_enforced, decomposed, spawned = set(), set(), [], []
    dispatch = kbd.dispatch_once

    def spawn(task, _workspace, **kwargs):
        spawned.append((tick, task.id))
        return os.getpid()

    class Dispatcher(kwd._KanbanDispatcher):
        def refresh_caps(self, load):
            if when == "refresh" and tick == 1:
                runner._restart_requested = True

    def decompose(tid, **kwargs):
        decomposed.append(tick)
        if when == "decompose" and tick == 1:
            runner._restart_requested = True
        return SimpleNamespace(ok=True, fanout=False)

    def enforce(conn):
        limits_enforced.add(tick)
        if when == "cleanup" and tick == 1:
            runner._restart_requested = True
        return []

    guard = kbd.check_respawn_guard

    def check_guard(*args, **kwargs):
        if when == "guard" and tick == 1:
            runner._restart_requested = True
        return guard(*args, **kwargs)

    monkeypatch.setattr(kanban_decompose, "list_triage_ids", lambda: ["t1", "t2"] if tick == 1 else ["t2"])
    monkeypatch.setattr(kanban_decompose, "decompose_task", decompose)
    monkeypatch.setattr(kbd, "check_respawn_guard", check_guard)
    monkeypatch.setattr(kw, "_KanbanDispatcher", Dispatcher)
    monkeypatch.setattr(kw, "_kanban_dispatch_allowed", lambda: True)
    monkeypatch.setattr(kbd, "reap_worker_zombies", lambda: reaped.add(tick) or [])
    monkeypatch.setattr(kbd, "enforce_max_runtime", enforce)
    monkeypatch.setattr(kbd, "dispatch_once", lambda conn, **kw: dispatch(conn, spawn_fn=spawn, **kw))
    real_sleep = asyncio.sleep
    monkeypatch.setattr(kw.asyncio, "sleep", lambda _: real_sleep(0))

    async def advance(interval):
        nonlocal tick
        if tick == kw._HEALTH_WINDOW:
            with closing(kbc.connect()) as conn:
                assert kb.get_task(conn, card).status == "ready"
            if runner._draining:
                runner._running = False
            elif runner._external_drain_active:
                runner._external_drain_active = False
            else:
                assert cancel_update_pause(runner)["cancelled"]
        elif tick > kw._HEALTH_WINDOW:
            runner._running = False
        tick += 1

    runner._sleep_between_ticks = advance
    caplog.set_level(logging.WARNING, logger=kw.logger.name)
    asyncio.run(runner._kanban_dispatcher_watcher())
    resumed = [] if when == "draining" else [kw._HEALTH_WINDOW + 1]
    assert reaped == limits_enforced == set(range(1, kw._HEALTH_WINDOW + 1 + len(resumed)))
    assert decomposed == {"decompose": [1], "cleanup": [1, 1], "guard": [1, 1]}.get(when, []) + resumed
    assert spawned == [(tick, card) for tick in resumed]
    assert "kanban dispatcher stuck" not in caplog.text
