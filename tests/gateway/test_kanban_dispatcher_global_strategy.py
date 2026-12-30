"""The embedded dispatcher honors ``kanban.dispatch_strategy``.

Settings resolution (default ``"board"``, opt-in ``"global_priority"``,
invalid → warn + legacy), the ``tick_once`` branch to the one cross-board
sweep, and the legacy per-board path staying byte-identical.
"""

from __future__ import annotations

import contextlib
import logging
from unittest.mock import MagicMock

from gateway import kanban_watchers_dispatcher as kwd
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_global_dispatch as kgd


def _settings(**over):
    base = dict(
        interval=60.0, max_spawn=None, max_in_progress=None, failure_limit=2,
        stale_timeout_seconds=0, reconcile_orphans=True, default_assignee=None,
        max_in_progress_per_profile=None,
    )
    base.update(over)
    return kwd._DispatcherSettings(**base)


def test_resolve_settings_default_strategy():
    assert kwd._resolve_dispatcher_settings({}, kb).dispatch_strategy == "board"


def test_resolve_settings_global_priority():
    settings = kwd._resolve_dispatcher_settings({"dispatch_strategy": "global_priority"}, kb)
    assert settings.dispatch_strategy == "global_priority"


def test_resolve_settings_invalid_warns_and_falls_back(caplog):
    with caplog.at_level(logging.WARNING):
        settings = kwd._resolve_dispatcher_settings({"dispatch_strategy": "nope"}, kb)
    assert settings.dispatch_strategy == "board"
    assert any("dispatch_strategy" in r.getMessage() for r in caplog.records)


def test_strategy_is_boot_resolved_not_live_refreshed():
    """Like the other non-cap settings, the strategy applies on restart; the
    live cap re-read must not touch it."""
    assert "dispatch_strategy" not in kwd._LIVE_CAP_PARSERS


def test_tick_once_branches_to_global_sweep(monkeypatch):
    captured: dict = {}
    sentinel = object()

    def fake_all_once(**kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(kgd, "dispatch_all_once", fake_all_once)
    settings = _settings(dispatch_strategy="global_priority", max_in_progress=3, max_spawn=2)
    dispatcher = kwd._KanbanDispatcher(MagicMock(), settings)
    assert dispatcher.tick_once() == [(None, sentinel)]
    assert captured["max_in_progress"] == 3
    assert captured["max_spawn"] == 2
    assert "interval" not in captured
    assert "dispatch_strategy" not in captured


def test_tick_once_legacy_path_unchanged(monkeypatch):
    """Default strategy: one tick per board in enumeration order, untouched."""
    sentinel = object()
    seen: list = []
    dispatcher = kwd._KanbanDispatcher(MagicMock(), _settings(dispatch_strategy="board"))
    monkeypatch.setattr(dispatcher, "_board_slugs", lambda: ["default", "second"])
    monkeypatch.setattr(
        dispatcher, "tick_once_for_board",
        lambda slug: seen.append(slug) or sentinel,
    )
    assert dispatcher.tick_once() == [("default", sentinel), ("second", sentinel)]
    assert seen == ["default", "second"]


def test_tick_once_sweep_failure_is_recorded_not_raised(monkeypatch):
    def boom(**kwargs):
        raise RuntimeError("sweep exploded")

    monkeypatch.setattr(kgd, "dispatch_all_once", boom)
    dispatcher = kwd._KanbanDispatcher(MagicMock(), _settings(dispatch_strategy="global_priority"))
    assert dispatcher.tick_once() == [(None, None)]


def test_tick_once_for_board_does_not_pass_strategy_kwarg(monkeypatch, tmp_path):
    """``dispatch_once`` has no ``dispatch_strategy`` parameter: the per-board
    kwargs filter must drop it (the legacy path stays callable)."""
    captured: dict = {}
    fake_kbd = MagicMock()
    fake_kbd.dispatch_once.side_effect = lambda conn, **kw: captured.update(kw) or MagicMock()
    monkeypatch.setattr(kwd, "_kbd", lambda: fake_kbd)
    monkeypatch.setattr(kwd, "_kbc", lambda: MagicMock())
    monkeypatch.setattr(kwd, "_default_profile_secret_scope", contextlib.nullcontext)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setattr(kb, "init_db", lambda *a, **k: None)
    dispatcher = kwd._KanbanDispatcher(kb, _settings(dispatch_strategy="global_priority"))
    monkeypatch.setattr(dispatcher, "_quarantine_lifted", lambda slug, fp: True)
    dispatcher.tick_once_for_board("default")
    assert "dispatch_strategy" not in captured
    assert "interval" not in captured


def test_log_spawn_results_handles_aggregated_result():
    """The gateway logger must not crash on the ``(None, result)`` pair the
    global sweep reports."""
    res = MagicMock()
    res.spawned = [("t1", "alice", "/w")]
    res.reclaimed = 0
    res.crashed = []
    res.timed_out = []
    res.promoted = 0
    res.auto_blocked = []
    assert kwd._log_spawn_results([(None, res)]) is True
    assert kwd._log_spawn_results([(None, None)]) is False