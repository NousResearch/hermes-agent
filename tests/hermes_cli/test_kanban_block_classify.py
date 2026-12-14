"""O3 — every block write lands typed.

The breaker (:func:`kanban_db_dispatch._record_task_failure`) parks cards
``blocked`` with a DEDUCED ``block_kind`` — a trip is a system block and must
never be silent:

* an exhausted unified retry budget (timeout/crash/failure) is ``transient``:
  unblock + retry may clear it;
* a forced trip whose payload names a dead terminal provider (credential
  revoked / model gone) is a ``capability`` wall;
* a forced trip from the caller's own bounded policy (protocol-violation
  budget, systemic wave) asks an operator decision: ``needs_input``.

The O2 in-place classification path is kept for LEGACY parks: a pre-O3
``blocked`` card with ``block_kind IS NULL`` and no live run still accepts one
typed supervisor decision. New trips carry their type already, so that path
now only targets pre-O3 rows.
"""
import os
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.kanban_db_dispatch import deduce_trip_block_kind

_RO_ACTION_FIELDS = ("ro_action", "summary_simple", "options",
                     "recommendation", "consequence_if_delayed")


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _time_out_once(conn, tid: str) -> None:
    kb.claim_task(conn, tid)
    kbd._set_worker_pid(conn, tid, os.getpid())
    started = int(time.time()) - 30
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET started_at = ? WHERE id = ?", (started, tid))
        conn.execute(
            "UPDATE task_runs SET started_at = ? "
            "WHERE id = (SELECT current_run_id FROM tasks WHERE id = ?)",
            (started, tid),
        )
    assert tid in kbd.enforce_max_runtime(conn, signal_fn=lambda pid, sig: None)


def test_breaker_trip_lands_typed_transient(kanban_home, monkeypatch):
    """O3: an exhausted retry budget parks the card typed — no silent block.
    The non-sticky gave_up keeps the #40c1decb auto-recovery semantics."""
    monkeypatch.setattr(kb, "_pid_alive", lambda pid: False)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="ceiling", assignee="worker", max_runtime_seconds=1)
        _time_out_once(conn, tid)
        assert kb.get_task(conn, tid).status == "ready"
        _time_out_once(conn, tid)
        parked = kb.get_task(conn, tid)
        # Unified-budget exhaustion is transient: unblock + retry may clear.
        assert (parked.status, parked.block_kind, parked.block_recurrences) == ("blocked", "transient", 0)
        # The gave_up event carries the type and stays technical: no Ro action.
        gave_up = [e for e in kb.list_events(conn, tid) if e.kind == "gave_up"]
        assert len(gave_up) == 1
        assert gave_up[0].payload["block_kind"] == "transient"
        for field in _RO_ACTION_FIELDS:
            assert field not in gave_up[0].payload, field
        # No worker-originated blocked event: the breaker is the supervisor.
        assert [e.kind for e in kb.list_events(conn, tid)].count("blocked") == 0
        # A typed card no longer accepts in-place re-typing.
        assert kb.block_task(conn, tid, reason="needs a human decision", kind="needs_input") is False
        assert kb.get_task(conn, tid).block_kind == "transient"


def test_typed_block_still_refuses_typed_or_live_blocked_cards(kanban_home, monkeypatch):
    monkeypatch.setattr(kb, "_pid_alive", lambda pid: False)
    with kbc.connect() as conn:
        parked = kb.create_task(conn, title="parked", assignee="worker", max_runtime_seconds=1)
        _time_out_once(conn, parked)
        _time_out_once(conn, parked)
        assert kb.get_task(conn, parked).status == "blocked"
        stale_run_id = conn.execute(
            "SELECT MAX(id) FROM task_runs WHERE task_id = ?", (parked,)).fetchone()[0]
        assert stale_run_id is not None
        # A worker asserting ownership of its (ended) run cannot classify a parked card.
        assert kb.block_task(conn, parked, reason="mine", kind="needs_input",
                             expected_run_id=stale_run_id) is False
        # O3: the trip left the card typed — the legacy in-place path refuses it.
        assert kb.get_task(conn, parked).block_kind == "transient"

        typed = kb.create_task(conn, title="typed once", assignee="worker")
        kb.claim_task(conn, typed)
        assert kb.block_task(conn, typed, reason="decision", kind="needs_input") is True
        assert kb.block_task(conn, typed, reason="again", kind="capability") is False
        assert kb.get_task(conn, typed).block_kind == "needs_input"

        live = kb.create_task(conn, title="live run", assignee="worker")
        kb.claim_task(conn, live)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'blocked' WHERE id = ?", (live,))
        assert kb.block_task(conn, live, reason="race", kind="needs_input") is False
        assert kb.block_task(conn, live, reason="no kind") is False
        assert kb.get_task(conn, live).block_kind is None


def test_legacy_null_park_still_classifies_in_place(kanban_home, monkeypatch):
    """O2 contract kept for pre-O3 rows: a parked card with
    ``block_kind IS NULL`` and no live run accepts one typed in-place
    classification. New trips land typed, so this now targets a synthesized
    legacy park."""
    monkeypatch.setattr(kb, "_pid_alive", lambda pid: False)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="legacy", assignee="worker", max_runtime_seconds=1)
        _time_out_once(conn, tid)
        _time_out_once(conn, tid)
        assert kb.get_task(conn, tid).status == "blocked"
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET block_kind = NULL WHERE id = ?", (tid,))
        runs_before = len(kb.list_runs(conn, tid))
        assert kb.block_task(conn, tid, reason="which provider should we use", kind="capability") is True
        after = kb.get_task(conn, tid)
        assert (after.status, after.block_kind, after.block_recurrences) == ("blocked", "capability", 1)
        assert after.current_run_id is None
        assert len(kb.list_runs(conn, tid)) == runs_before  # no synthetic run
        blocked = [e for e in kb.list_events(conn, tid) if e.kind == "blocked"]
        assert len(blocked) == 1
        assert blocked[0].payload["kind"] == "capability"
        assert blocked[0].payload["classified_in_place"] is True
        for field in _RO_ACTION_FIELDS:
            assert field in blocked[0].payload, field
        # One decision per card: re-typing is refused.
        assert kb.block_task(conn, tid, kind="needs_input") is False
        assert kb.get_task(conn, tid).block_kind == "capability"


def test_terminal_provider_trip_lands_capability_with_ro_action(kanban_home):
    """O3: a forced trip naming a dead terminal provider is a capability wall
    — the gave_up event carries the structured Ro action, secrets redacted."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="provider", assignee="worker")
        kb.claim_task(conn, tid)
        raw_secret = "sk-" + "x" * 32
        tripped = kbd._record_task_failure(
            conn, tid,
            error=f"terminal provider error: credential revoked ({raw_secret})",
            outcome="crashed",
            force_trip=True,
            event_payload_extra={"terminal_provider": True},
        )
        assert tripped is True
        task = kb.get_task(conn, tid)
        assert (task.status, task.block_kind) == ("blocked", "capability")
        gave_up = [e for e in kb.list_events(conn, tid) if e.kind == "gave_up"]
        assert len(gave_up) == 1
        payload = gave_up[0].payload
        assert payload["block_kind"] == "capability"
        assert payload["sticky"] is True
        assert payload["terminal_provider"] is True
        for field in _RO_ACTION_FIELDS:
            assert field in payload, field
        assert payload["summary_simple"]
        assert raw_secret not in payload["summary_simple"]
        assert payload["recommendation"] in payload["options"]


def test_forced_policy_trip_lands_needs_input_with_ro_action(kanban_home):
    """O3: a forced trip from the caller's own bounded policy (protocol
    violations, systemic wave) asks an operator decision — needs_input with
    the structured Ro action attached."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="protocol", assignee="worker")
        kb.claim_task(conn, tid)
        tripped = kbd._record_task_failure(
            conn, tid,
            error="worker exceeded the protocol-violation budget",
            outcome="crashed",
            force_trip=True,
            event_payload_extra={"protocol_violations": 3},
        )
        assert tripped is True
        task = kb.get_task(conn, tid)
        assert (task.status, task.block_kind) == ("blocked", "needs_input")
        gave_up = [e for e in kb.list_events(conn, tid) if e.kind == "gave_up"]
        assert len(gave_up) == 1
        payload = gave_up[0].payload
        assert payload["block_kind"] == "needs_input"
        assert payload["sticky"] is True
        assert payload["protocol_violations"] == 3
        for field in _RO_ACTION_FIELDS:
            assert field in payload, field


def test_deduce_trip_block_kind_is_deterministic():
    assert deduce_trip_block_kind(
        outcome="crashed", error="provider dead", force_trip=True,
        event_payload_extra={"terminal_provider": True},
    ) == "capability"
    assert deduce_trip_block_kind(
        outcome="crashed", error="protocol violations", force_trip=True,
        event_payload_extra={"protocol_violations": 2},
    ) == "needs_input"
    assert deduce_trip_block_kind(
        outcome="timed_out", error="elapsed 30s > limit 1s", force_trip=False,
        event_payload_extra={"pid": 1},
    ) == "transient"
    assert deduce_trip_block_kind(
        outcome="crashed", error="segfault", force_trip=False,
    ) == "transient"
    # The terminal-provider signal wins over force_trip: a forced trip that
    # names a dead provider is still a capability wall.
    assert deduce_trip_block_kind(
        outcome="crashed", error="provider dead", force_trip=True,
        event_payload_extra={"terminal_provider": True, "sticky": True},
    ) == "capability"
