"""Kanban dispatcher pause lease, stuck-queue self-heal/alert, and doctor.

A pause used to be ``kanban.max_spawn: 0`` — persistent shared config with no
expiry and no owner. A script that crashed between pause and resume left the
ready queue frozen with only a log warning. These tests cover the lease, the
watchdog's one-shot restore + alert, and ``hermes kanban doctor``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from gateway import kanban_watchers as kw
from gateway import kanban_watchers_dispatcher as kwd
from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.kanban_db_dispatch import DispatchResult
from hermes_cli import kanban_doctor as doctor
from hermes_cli import kanban_pause as pause
from hermes_cli.config import load_config


def _home(tmp_path, monkeypatch, text="kanban:\n  max_spawn: 6\n"):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    cfg_path = home / "config.yaml"
    cfg_path.write_text(text, encoding="utf-8")
    return home, cfg_path


def _settings(max_spawn=6):
    return kwd._DispatcherSettings(60.0, max_spawn, None, 2, 0, True, None, None)


# --- lease lifecycle -------------------------------------------------------

def test_lease_is_active_until_expiry_and_never_touches_config(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch, "kanban:\n  max_spawn: 6\n")
    lease = pause.acquire_lease(reason="restart window", ttl_seconds=120, by="tester")
    assert pause.active_lease(now=lease["until"] - 1)["reason"] == "restart window"
    state = pause.lease_state(now=lease["until"] + 1)
    assert state["present"] and not state["active"] and state["expired"]
    assert load_config()["kanban"]["max_spawn"] == 6  # the lease never edits config
    assert pause.release_lease() is True
    assert pause.read_lease() is None


def test_corrupt_lease_is_not_a_permanent_pause(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    pause.pause_path().parent.mkdir(parents=True, exist_ok=True)
    pause.pause_path().write_text("{not json", encoding="utf-8")
    assert pause.active_lease() is None
    pause.pause_path().write_text(json.dumps({"until": "soon"}), encoding="utf-8")
    state = pause.lease_state()
    assert state["present"] and not state["active"] and state["corrupt"]


# --- dispatcher integration ------------------------------------------------

def test_expired_lease_is_dropped_by_the_dispatcher_and_spawns_resume(tmp_path, monkeypatch, caplog):
    _home(tmp_path, monkeypatch)
    dispatcher = kwd._KanbanDispatcher(kb, _settings(max_spawn=6))
    pause.acquire_lease(reason="restart window", ttl_seconds=60, by="tester",
                        now=time.time() - 3600)
    caplog.set_level(logging.INFO, logger=kwd.logger.name)
    state = dispatcher.refresh_pause_lease()
    assert not state["active"] and not state["present"]
    assert not dispatcher.paused_by_lease
    assert pause.read_lease() is None
    assert any("pause lease expired" in r.getMessage() for r in caplog.records)


def test_active_lease_holds_spawns_with_max_spawn_zero_for_the_tick(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    kb.init_db()
    seen: dict = {}

    class _FakeKbd:
        def dispatch_once(self, conn, board=None, **kwargs):
            seen.update(kwargs)
            return DispatchResult()

    class _FakeKbc:
        def connect(self, board=None):
            conn = MagicMock()
            return conn

    monkeypatch.setattr(kwd, "_kbd", lambda: _FakeKbd())
    monkeypatch.setattr(kwd, "_kbc", lambda: _FakeKbc())
    dispatcher = kwd._KanbanDispatcher(kb, _settings(max_spawn=6))
    pause.acquire_lease(reason="restart window", ttl_seconds=300, by="tester")
    dispatcher.refresh_pause_lease()
    assert dispatcher.paused_by_lease
    dispatcher.tick_once_for_board("default")
    assert seen["max_spawn"] == 0  # held for this tick ...
    assert dispatcher.settings.max_spawn == 6  # ... while the configured cap is untouched

    pause.release_lease()
    dispatcher.refresh_pause_lease()
    dispatcher.tick_once_for_board("default")
    assert seen["max_spawn"] == 6


def test_a_lease_held_by_the_owner_is_not_a_stuck_queue(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch)
    pause.acquire_lease(reason="maintenance", ttl_seconds=600, by="tester")
    dispatcher = kwd._KanbanDispatcher(kb, _settings(max_spawn=6))
    dispatcher.refresh_pause_lease()
    assert dispatcher.paused_by_lease
    assert kw._heal_frozen_max_spawn(dispatcher, bad_ticks=12) is None


# --- watchdog: self-heal + one-shot alert ---------------------------------

def _run_watcher(tmp_path, monkeypatch, *, config_text, ticks, ready=True, spawned=False):
    _home(tmp_path, monkeypatch, config_text)
    kb.init_db()
    kanban_cfg = load_config().get("kanban", {})
    alerts: list[str] = []

    class _TickingDispatcher(kwd._KanbanDispatcher):
        def auto_decompose_tick(self, auto_decompose_per_tick):
            return 0

        def ready_nonempty(self):
            return ready

        def tick_once(self):
            if seen["ticks"] >= ticks:
                runner._running = False
            seen["ticks"] += 1
            return [("default", DispatchResult(spawned=[("t", "w", "p")] if spawned else []))]

    seen = {"ticks": 0}
    monkeypatch.setattr(kw, "_KanbanDispatcher", _TickingDispatcher)
    monkeypatch.setattr(kw, "_kanban_dispatch_allowed", lambda: True)
    monkeypatch.setattr(kw, "_resolve_auto_decompose_settings", lambda _lc: (False, 3))

    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner._kanban_dispatcher_boot = lambda: (load_config, kb, kanban_cfg)
    runner._release_kanban_dispatcher_lock = lambda: None

    async def _no_wait(interval):
        return None

    runner._sleep_between_ticks = _no_wait

    async def _alert(message):
        alerts.append(message)

    runner._kanban_alert_stuck = _alert
    asyncio.run(runner._kanban_dispatcher_watcher())
    return alerts


def test_frozen_max_spawn_is_self_healed_once_and_the_owner_alerted_once(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger=kw.logger.name)
    alerts = _run_watcher(tmp_path, monkeypatch, config_text="kanban:\n  max_spawn: 0\n", ticks=14)
    cfg = load_config()["kanban"]
    assert cfg["max_spawn"] == pause.DEFAULT_RECOVERED_MAX_SPAWN  # 0 -> last good (none seen) -> default
    assert len(alerts) == 1, alerts
    assert "Kanban queue stuck" in alerts[0] and "restored" in alerts[0]
    assert len([r for r in caplog.records if "self-heal" in r.getMessage()]) == 1


def test_self_heal_restores_the_last_good_value_the_dispatcher_saw(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch, "kanban:\n  max_spawn: 12\n")
    dispatcher = kwd._KanbanDispatcher(kb, _settings(max_spawn=12))
    assert dispatcher.last_good_max_spawn == 12
    # Config flipped to 0 by a script that died; the settings follow on the next tick.
    pause.set_max_spawn(0)
    dispatcher.refresh_caps(load_config)
    assert dispatcher.settings.max_spawn == 0 and dispatcher.last_good_max_spawn == 12
    note = kw._heal_frozen_max_spawn(dispatcher, bad_ticks=10)
    assert "12" in note
    assert load_config()["kanban"]["max_spawn"] == 12


def test_a_healthy_queue_never_alerts(tmp_path, monkeypatch):
    alerts = _run_watcher(tmp_path, monkeypatch, config_text="kanban:\n  max_spawn: 6\n", ticks=14, spawned=True)
    assert alerts == []


def test_stuck_message_is_one_concise_notice():
    msg = kw._kanban_stuck_message(bad_ticks=10, interval=60.0, max_spawn=0)
    assert msg.startswith("Kanban queue stuck")
    assert "10 dispatcher ticks" in msg and "kanban.max_spawn is 0" in msg
    assert "hermes kanban doctor" in msg
    assert kw._kanban_stuck_message(bad_ticks=10, interval=60.0, max_spawn=6,
                                    healed="kanban.max_spawn = 12").count("restored") == 1


# --- hermes kanban doctor --------------------------------------------------

def test_doctor_reports_a_frozen_queue_and_fixes_it(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch, "kanban:\n  max_spawn: 0\n")
    kb.init_db()
    conn = kbc.connect()
    tid = kb.create_task(conn, title="ready work", assignee="worker")
    conn.execute("UPDATE tasks SET status='ready', assignee='worker' WHERE id=?", (tid,))
    old = int(time.time()) - 48 * 3600
    stale_id = kb.create_task(conn, title="stale triage card")
    conn.execute("UPDATE tasks SET status='triage', assignee='worker', created_at=? WHERE id=?", (old, stale_id))
    conn.commit()
    conn.close()

    pause.write_status(last_good_max_spawn=12, bad_ticks=10, paused_by_lease=False)
    pause.acquire_lease(reason="old restart", ttl_seconds=60, now=time.time() - 3600)

    report = doctor.collect()
    assert report["stuck"] is True and report["healthy"] is False
    assert report["boards"]["default"]["ready"] == 1
    assert any(t["id"] == stale_id for t in report["triage_stale"])
    text = doctor.render(report)
    assert "STUCK" in text and "kanban.max_spawn" in text and "expired" in text.lower()
    assert stale_id in text

    fixed = doctor.apply_fixes(report)
    assert any("pause lease" in f for f in fixed) and any("12" in f for f in fixed)
    assert load_config()["kanban"]["max_spawn"] == 12
    assert pause.read_lease() is None

    after = doctor.collect()
    assert after["max_spawn"] == 12
    assert after["pause_lease"]["present"] is False
    assert any("max_spawn is 0" not in f for f in after["findings"])
    # Once the dispatcher's next tick spawns, the stuck telemetry clears too.
    pause.write_status(last_good_max_spawn=12, bad_ticks=0, spawned=True)
    assert doctor.collect()["stuck"] is False


def test_doctor_leave_triage_alone_even_with_fix(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch, "kanban:\n  max_spawn: 6\n")
    kb.init_db()
    conn = kbc.connect()
    stale_id = kb.create_task(conn, title="stale triage card")
    conn.execute("UPDATE tasks SET status='triage', created_at=? WHERE id=?",
                 (int(time.time()) - 48 * 3600, stale_id))
    conn.commit()
    conn.close()
    report = doctor.collect()
    assert any(t["id"] == stale_id for t in report["triage_stale"])
    doctor.apply_fixes(report)
    conn = kbc.connect()
    assert conn.execute("SELECT status FROM tasks WHERE id=?", (stale_id,)).fetchone()[0] == "triage"
    conn.close()
