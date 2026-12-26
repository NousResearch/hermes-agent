"""A busy background job never authorizes reuse of an old turn's fit decision."""
import asyncio
import dataclasses

import pytest

from agent.compaction.compression_lock_attestation import deferred_session
from gateway.run_compression_hold import CompressionLockRead
from tests.gateway.test_session_hygiene_turnhold_adoption import (
    _drain_deferred, _hygiene_agent, _make_event, _make_history, _setup,
)


def _start(monkeypatch, tmp_path):
    holder = "active-local"
    cls = _hygiene_agent(fenced=True, commits=True, holder=holder)
    cls.max_tokens = 200
    _, runner, _ = _setup(monkeypatch, tmp_path, cls)
    monkeypatch.setattr("agent.model_metadata.get_model_context_length", lambda *a, **k: 100000)
    (tmp_path / "config.yaml").write_text("compression:\n  hygiene_hard_message_limit: 6\n")
    ev = cls.events
    seen = []

    async def probe(_key):
        active = ev.started.is_set() and not ev.done.is_set()
        return CompressionLockRead(active, holder if active else None)

    async def observe(**kwargs):
        marker = deferred_session.get()
        seen.append((marker, marker is not None and marker.active(), len(kwargs["history"])))
        return runner._run_agent.return_value

    async def in_flight(key):
        return (await probe(key)).active

    monkeypatch.setattr(runner, "_read_compression_lock", probe)
    monkeypatch.setattr(runner, "_session_has_compression_in_flight", in_flight)
    runner._run_agent.side_effect = observe
    return runner, ev, seen


def _hold(monkeypatch, runner, ev, *, release, rows):
    reached = asyncio.Event()

    async def hold(*args):
        reached.set()
        if release:
            ev.release.set()
            await _drain_deferred(runner)
        runner.session_store.load_transcript.return_value = _make_history(rows)
        return True

    monkeypatch.setattr("gateway.run_turn_hygiene.hold_for_inflight_compression", hold)
    return reached


@pytest.mark.asyncio
async def test_default_rechecks_growing_history(monkeypatch, tmp_path):
    runner, ev, seen = _start(monkeypatch, tmp_path)
    try:
        for _ in range(2):
            assert await asyncio.wait_for(runner._handle_message(_make_event()), timeout=5) == "ok"
            assert not ev.done.is_set()
            assert deferred_session.get() is None
        marker = seen[0][0]
        # Both turns share the detached attempt's one marker while that attempt is live.
        assert [(m is marker, live, n) for m, live, n in seen] == [(True, True, 6)] * 2
        assert marker.session_id == "sess-97963" and marker.holder == "active-local"
        runner.session_store.load_transcript.return_value = _make_history(8)
        _hold(monkeypatch, runner, ev, release=False, rows=8)
        # Still active and over the limit: refused, never clipped.
        assert await runner._handle_message(_make_event()) != "ok"
        assert len(seen) == 2
        reached = _hold(monkeypatch, runner, ev, release=True, rows=2)
        assert await asyncio.wait_for(runner._handle_message(_make_event()), timeout=5) == "ok"
        assert reached.is_set() and ev.committed.is_set()
        # The hold ended because the compression finished: no marker, and the old one is inert.
        assert seen[-1] == (None, False, 2)
        assert not marker.active() and not vars(runner)["_detached_hygiene"]
    finally:
        ev.release.set()
        await _drain_deferred(runner)


@pytest.mark.asyncio
async def test_clear_lock_over_limit_takes_normal_hygiene(monkeypatch, tmp_path):
    runner, ev, seen = _start(monkeypatch, tmp_path)
    try:
        assert await asyncio.wait_for(runner._handle_message(_make_event()), timeout=5) == "ok"
        (tmp_path / "config.yaml").write_text(
            "compression:\n  enabled: false\n  hygiene_hard_message_limit: 6\n")
        _hold(monkeypatch, runner, ev, release=True, rows=8)
        # The compression ended without shrinking the history: answered on the normal bound.
        assert await asyncio.wait_for(runner._handle_message(_make_event()), timeout=5) == "ok"
        assert seen[-1] == (None, False, 6)
    finally:
        ev.release.set()
        await _drain_deferred(runner)


@pytest.mark.asyncio
async def test_other_route_holds_and_stays_unmarked(monkeypatch, tmp_path):
    runner, ev, seen = _start(monkeypatch, tmp_path)
    try:
        assert await asyncio.wait_for(runner._handle_message(_make_event()), timeout=5) == "ok"
        jobs = vars(runner)["_detached_hygiene"]
        (key, job), = jobs.items()
        jobs[key] = dataclasses.replace(job, route=("other/model", None, None))
        reached = _hold(monkeypatch, runner, ev, release=False, rows=6)
        assert await asyncio.wait_for(runner._handle_message(_make_event()), timeout=5) == "ok"
        assert reached.is_set() and not ev.done.is_set()
        # No known reservation for this route: the turn held and was never marked.
        assert seen[-1] == (None, False, 6)
    finally:
        ev.release.set()
        await _drain_deferred(runner)
