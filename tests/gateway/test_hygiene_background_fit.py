"""A busy background job never authorizes reuse of an old turn's fit decision."""
import asyncio

import pytest

from agent.compression_lock_attestation import deferred_session
from gateway.run_compression_hold import CompressionLockRead
from tests.gateway.test_session_hygiene_turnhold_adoption import (
    _drain_deferred, _hygiene_agent, _make_event, _make_history, _setup,
)


@pytest.mark.asyncio
async def test_default_rechecks_growing_history(monkeypatch, tmp_path):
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
        seen.append((deferred_session.get(), len(kwargs["history"])))
        return runner._run_agent.return_value

    monkeypatch.setattr(runner, "_read_compression_lock", probe)
    runner._run_agent.side_effect = observe
    try:
        for _ in range(2):
            assert await asyncio.wait_for(runner._handle_message(_make_event()), timeout=5) == "ok"
            assert not ev.done.is_set()
            assert deferred_session.get() is None
        assert seen == [("sess-97963", 6)] * 2
        runner.session_store.load_transcript.return_value = _make_history(8)
        reached = asyncio.Event()

        async def expired(*args):
            return True

        monkeypatch.setattr("gateway.run_turn_hygiene.hold_for_inflight_compression", expired)
        assert await runner._handle_message(_make_event()) != "ok"
        assert len(seen) == 2

        async def hold(*args):
            reached.set()
            ev.release.set()
            await _drain_deferred(runner)
            runner.session_store.load_transcript.return_value = _make_history(2)
            return True

        monkeypatch.setattr("gateway.run_turn_hygiene.hold_for_inflight_compression", hold)
        assert await asyncio.wait_for(runner._handle_message(_make_event()), timeout=5) == "ok"
        assert reached.is_set() and ev.committed.is_set()
        assert seen[-1] == ("sess-97963", 2)
    finally:
        ev.release.set()
        await _drain_deferred(runner)
