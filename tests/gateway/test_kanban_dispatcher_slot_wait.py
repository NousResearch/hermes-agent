"""The gateway dispatcher must surface a cap-full board without pretending
it is broken.

The wait line lives in the watcher, not in ``_log_spawn_results``: the watcher
runs on every tick and would log an unthrottled line per tick, drowning the
log. The watcher logs it once per throttle window instead, naming the cap that
is full.
"""
from __future__ import annotations

import logging

from gateway import kanban_watchers_dispatcher as kwd
from hermes_cli import kanban_db_dispatch as kbd


def test_log_spawn_results_does_not_log_the_wait(caplog):
    """The per-tick spawn summary stays quiet about a capped board.

    It runs on every tick; the watcher logs the wait once per throttle window.
    An unthrottled line here would out-shout the throttled one it duplicates.
    """
    caplog.set_level(logging.INFO, logger="gateway.run")
    results = [("default", kbd.DispatchResult(slot_wait="max_in_progress:3/running:3"))]

    assert kwd._log_spawn_results(results) is False

    messages = [r.getMessage() for r in caplog.records]
    assert not any("waiting for a" in m for m in messages)


def test_log_spawn_results_still_reports_a_spawn(caplog):
    """The spawn summary is unchanged: a board that spawned still logs."""
    caplog.set_level(logging.INFO, logger="gateway.run")
    results = [("default", kbd.DispatchResult(spawned=[("t1", "a", "/tmp")]))]

    assert kwd._log_spawn_results(results) is True

    messages = [r.getMessage() for r in caplog.records]
    assert any("spawned=1" in m for m in messages)


def test_log_spawn_results_silent_when_nothing_happened(caplog):
    """A plain idle board stays silent (existing behaviour preserved)."""
    caplog.set_level(logging.INFO, logger="gateway.run")
    kwd._log_spawn_results([("default", kbd.DispatchResult())])
    messages = [r.getMessage() for r in caplog.records]
    assert not any("waiting for a" in m for m in messages)
