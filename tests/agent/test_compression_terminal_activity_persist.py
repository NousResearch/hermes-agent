"""Terminal compression activity stamps must reach the DURABLE activity projection.

Symptom (production, sanitized): a session whose compression attempt was interrupted/stalled kept
``last_activity_description='context compression in progress'`` with
``last_activity_provenance='agent.compression'`` in ``sessions`` forever, while a
``compression_failure_error``/cooldown row proved the attempt had already terminated. Surfaces that
read the durable row (chat lists, session listings, reconnect, stall watchdog) showed a permanently
"stuck / compressing" chat with no turn running.

Mechanism: ``_CompressionActivityHeartbeat`` persists ``context compression in progress`` through the
rate-limited durable heartbeat (``SESSION_ACTIVITY_HEARTBEAT_MIN_INTERVAL_SECONDS``), and every
TERMINAL stamp written by the host / gateway (`compression timed out`, cooldown blocks, hygiene
turn-hold / timeout / abort) calls ``_touch_activity`` WITHOUT ``force_persist``. When the terminal
stamp lands inside the open persist window — the normal case, because the heartbeat just wrote — the
durable row keeps the mid-compression label while in-memory state is already terminal.

``agent/session_activity.py`` already documents the intended contract for that rate limit:
"force_persist (terminal stamps) is the only bypass". These tests pin it.
"""

from __future__ import annotations

import os
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.session_activity import ActivityProvenance
from persistence_assembly import open_persistence_reader, store_location
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def _agent_with_db(db, session_id: str):
    """Real ``AIAgent`` wired to ``db`` and pinned to ``session_id`` (no network, no LLM)."""
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            quiet_mode=True,
            persistence=db,
            session_id=session_id,
            skip_context_files=True,
            skip_memory=True,
        )
    agent.context_compressor = MagicMock()
    return agent


def _mid_compression_durable_stamp(agent, db, session_id: str) -> None:
    """Drive one heartbeat tick through the real durable path, as a long compression does."""
    from agent.conversation_compression import _CompressionActivityHeartbeat

    heartbeat = _CompressionActivityHeartbeat(agent, interval_seconds=3600.0)
    # Open the persist window so the tick writes through, exactly like a >60s compression.
    agent._session_activity_last_persist_mono = 0.0
    heartbeat._touch("context compression in progress")
    row = session_row(db, session_id)
    assert row["last_activity_description"] == "context compression in progress"
    assert row["last_activity_provenance"] == ActivityProvenance.AGENT_COMPRESSION.value
    # Close the window again: the terminal stamp now lands inside the rate limit (the real race).
    agent._session_activity_last_persist_mono = time.monotonic()


@pytest.fixture()
def session(tmp_path):
    db = storage_handle(tmp_path)
    session_id = "COMPRESSION_TERMINAL_ACTIVITY"
    seed_session(db, session_id, "test")
    agent = _agent_with_db(db, session_id)
    return SimpleNamespace(db=db, session_id=session_id, agent=agent)


def test_host_timeout_stamp_is_durable_inside_persist_window(session):
    """Host compression timeout must not leave 'in progress' in the durable projection."""
    from agent.compression_facade import _report_compression_timeout

    _mid_compression_durable_stamp(session.agent, session.db, session.session_id)

    _report_compression_timeout(
        session.agent, idle=30.0, waited=30.0, since_progress=30.0, total_ceiling=60.0,
        total_exhausted=False, progress_observed=False,
    )

    row = session_row(session.db, session.session_id)
    assert row["last_activity_description"] != "context compression in progress"
    assert row["last_activity_provenance"] == ActivityProvenance.AGENT_COMPRESSION_TIMEOUT.value


def test_stall_interrupted_cooldown_stamp_is_durable_inside_persist_window(session):
    """A stall-interrupted attempt that falls back to the cooldown block must clear 'in progress'.

    This is the exact production shape: ``compression_failure_error='…stall_interrupted…'`` plus a
    cooldown timestamp, while the durable activity label still advertised compression in progress.
    """
    _mid_compression_durable_stamp(session.agent, session.db, session.session_id)

    session.agent._warn_context_overflow_blocked("cooldown:42s", 144_323, 128_000)

    row = session_row(session.db, session.session_id)
    assert row["last_activity_description"] != "context compression in progress"
    assert row["last_activity_provenance"] == ActivityProvenance.AGENT_COMPRESSION_COOLDOWN.value


@pytest.mark.parametrize(
    "provenance_name, desc",
    [
        ("AGENT_COMPRESSION_TIMEOUT", "session hygiene compression timed out"),
        ("AGENT_COMPRESSION_TURNHOLD", "session hygiene compression turn-hold"),
        ("AGENT_COMPRESSION_COOLDOWN", "session hygiene compression aborted"),
    ],
)
def test_gateway_hygiene_terminal_stamps_are_durable(session, provenance_name, desc):
    """Every gateway-hygiene terminal transition must converge the durable row too."""
    from gateway.run import _stamp_hygiene_compression_provenance

    _mid_compression_durable_stamp(session.agent, session.db, session.session_id)

    _stamp_hygiene_compression_provenance(
        session.agent, desc, getattr(ActivityProvenance, provenance_name), "test stamp failed",
    )

    row = session_row(session.db, session.session_id)
    assert row["last_activity_description"] == desc
    assert row["last_activity_provenance"] == getattr(ActivityProvenance, provenance_name).value


def test_reconnect_reader_sees_terminal_state_not_in_progress(session):
    """A fresh reader (reconnect / another process) must observe the truthful terminal state."""
    from agent.compression_facade import _report_compression_timeout

    _mid_compression_durable_stamp(session.agent, session.db, session.session_id)
    _report_compression_timeout(
        session.agent, idle=30.0, waited=90.0, since_progress=30.0, total_ceiling=90.0,
        total_exhausted=True, progress_observed=False,
    )

    with open_persistence_reader(store_location(session.db.scope)) as reconnected:
        row = session_row(reconnected, session.session_id)
    assert row["last_activity_description"] != "context compression in progress"
    assert row["last_activity_provenance"] == ActivityProvenance.AGENT_COMPRESSION_TIMEOUT.value


def test_orphan_reap_converges_terminated_compression_row(session):
    """Orphan reaping a session left by a dead host must end a row that is no longer 'in progress'."""
    from agent.compression_facade import _report_compression_timeout

    _mid_compression_durable_stamp(session.agent, session.db, session.session_id)
    _report_compression_timeout(
        session.agent, idle=30.0, waited=30.0, since_progress=30.0, total_ceiling=60.0,
        total_exhausted=False, progress_observed=False,
    )
    # Age the row past the sweep window (the host process is gone; nothing will clear labels).
    old = time.time() - 86_400
    raw_holder(session.db)._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET source = 'tui', started_at = ?, last_activity_at = ? WHERE id = ?",
        (old, old, session.session_id),
    ))

    reaped = session.db.maintenance.sweep_orphaned_sessions(
        max_idle_seconds=3600, sources=("tui",), respect_gateway_heartbeats=False,
    )

    assert session.session_id in reaped
    row = session_row(session.db, session.session_id)
    assert row["ended_at"] is not None
    assert row["last_activity_description"] != "context compression in progress"


def _seed_aged_conversation(db, session_id: str, *, base_ts: float, read_at: float, turns: int = 8) -> list[dict]:
    """Seed *session_id* with timestamped turns, aged ``last_activity_at``, and ``last_read_at``."""
    from tests.fixtures.storage_seed import seed_messages

    seed_session(db, session_id, "local")
    filler = " ".join(["context"] * 60)
    history: list[dict] = []
    for idx in range(turns):
        history.append({"role": "user", "content": f"user turn {idx} {filler}", "timestamp": base_ts + idx * 2})
        history.append({"role": "assistant", "content": f"assistant reply {idx} {filler}", "timestamp": base_ts + idx * 2 + 1})
    seed_messages(db, session_id, *history)
    last_msg_ts = history[-1]["timestamp"]
    raw_holder(db)._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET started_at = ?, last_activity_at = ?, last_read_at = ? WHERE id = ?",
        (base_ts, last_msg_ts, read_at, session_id),
    ))
    return history


def _attach_real_compressor(agent, monkeypatch):
    """Real ``ContextCompressor`` with a fast stubbed summary (no network) and in-place compaction."""
    from agent.context_compressor import ContextCompressor

    with patch("agent.context_compressor.get_model_context_length", return_value=100_000):
        compressor = ContextCompressor(
            model="test/model", provider="test", threshold_percent=0.50, protect_first_n=3, protect_last_n=4,
            quiet_mode=True, config_context_length=100_000,
        )
    compressor.tail_token_budget = 10
    monkeypatch.setattr(compressor, "_generate_summary", lambda *_a, **_kw: "Summary of earlier turns.")
    agent.context_compressor = compressor
    agent._compression_feasibility_checked = True
    agent.compression_in_place = True
    agent._cached_system_prompt = "system prompt"
    return compressor


@pytest.mark.parametrize("trigger", ["cache_expiry", "idle"])
def test_background_compaction_preserves_idle_recency_ordering_and_read_state(tmp_path, monkeypatch, trigger):
    """Regression for #166359: background cache_expiry / idle compaction keeps the in-memory
    liveness heartbeat alive, but must not bump durable ``last_activity_at``, ``last_active``,
    ``unread``, or sidebar ordering above an actively used conversation."""
    from agent.conversation_compression import compress_context
    from persistence.sqlite.conversation._store.sessions import list_sessions_rich, session_unread

    db = storage_handle(tmp_path)
    now = time.time()
    idle_history = _seed_aged_conversation(db, "IDLE_CHAT", base_ts=now - 3650, read_at=now - 3600)
    _seed_aged_conversation(db, "ACTIVE_CHAT", base_ts=now - 180, read_at=now - 100, turns=2)
    idle_last_ts = idle_history[-1]["timestamp"]

    agent = _agent_with_db(db, "IDLE_CHAT")
    _attach_real_compressor(agent, monkeypatch)
    before_run = time.time()

    compressed, _ = compress_context(agent, idle_history, "system prompt", approx_tokens=60_000, trigger=trigger)
    assert len(compressed) < len(idle_history)

    # In-memory watchdog/liveness heartbeat still advances during compression.
    assert agent._last_activity_ts >= before_run
    assert agent._last_activity_provenance is ActivityProvenance.AGENT_COMPRESSION

    # Durable recency, sidebar ordering, and unread watermark stay anchored to the last real turn.
    row = session_row(db, "IDLE_CHAT")
    assert row["last_activity_at"] == pytest.approx(idle_last_ts, abs=1e-3)
    assert row["last_activity_provenance"] != ActivityProvenance.AGENT_COMPRESSION.value

    listing = list_sessions_rich(raw_holder(db), limit=10)
    assert [entry["id"] for entry in listing] == ["ACTIVE_CHAT", "IDLE_CHAT"]
    idle_entry = next(entry for entry in listing if entry["id"] == "IDLE_CHAT")
    assert idle_entry["last_active"] == pytest.approx(idle_last_ts, abs=1e-3)
    assert session_unread(idle_entry) is False


@pytest.mark.parametrize(
    "trigger, force, turn_lease",
    [
        ("manual", True, None),
        ("idle", False, "live-turn-holder"),
    ],
)
def test_foreground_and_in_turn_idle_compaction_still_persist_activity(tmp_path, monkeypatch, trigger, force, turn_lease):
    """User-initiated ``/compress`` and in-turn ``idle`` compaction still persist durable activity."""
    from agent.conversation_compression import compress_context

    db = storage_handle(tmp_path)
    now = time.time()
    history = _seed_aged_conversation(db, "FG_CHAT", base_ts=now - 3650, read_at=now - 3600)
    agent = _agent_with_db(db, "FG_CHAT")
    agent._active_session_turn_lease_holder = turn_lease
    _attach_real_compressor(agent, monkeypatch)
    before_run = time.time()

    compress_context(agent, history, "system prompt", approx_tokens=60_000, force=force, trigger=trigger)

    row = session_row(db, "FG_CHAT")
    assert row["last_activity_at"] >= before_run
    assert row["last_activity_provenance"] == ActivityProvenance.AGENT_COMPRESSION.value
    assert row["last_activity_description"] == "context compression completed"


def test_background_compaction_timeout_does_not_bump_last_activity_at(tmp_path, monkeypatch):
    """A host progress timeout on background cache_expiry compaction updates in-memory provenance
    without bumping durable ``sessions.last_activity_at``."""
    db = storage_handle(tmp_path)
    now = time.time()
    history = _seed_aged_conversation(db, "TIMEOUT_BG_CHAT", base_ts=now - 3650, read_at=now - 3600, turns=2)
    idle_last_ts = history[-1]["timestamp"]
    agent = _agent_with_db(db, "TIMEOUT_BG_CHAT")
    agent._cached_system_prompt = "system prompt"

    def _fake_timeout_runner(*, messages, system_prompt_fallback, on_timeout, **_kwargs):
        on_timeout(30.0, 30.0, 30.0)
        return messages, system_prompt_fallback()

    monkeypatch.setattr("agent.conversation_compression.resolve_context_compression_timeouts", lambda: (30.0, 60.0))
    monkeypatch.setattr("agent.conversation_compression.run_compress_context_with_progress_timeout", _fake_timeout_runner)

    agent._compress_context(history, "system prompt", approx_tokens=60_000, trigger="cache_expiry")

    assert agent._last_activity_provenance is ActivityProvenance.AGENT_COMPRESSION_TIMEOUT
    row = session_row(db, "TIMEOUT_BG_CHAT")
    assert row["last_activity_at"] == pytest.approx(idle_last_ts, abs=1e-3)
    assert row["last_activity_provenance"] != ActivityProvenance.AGENT_COMPRESSION_TIMEOUT.value
