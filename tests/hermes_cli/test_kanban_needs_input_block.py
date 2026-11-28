"""The consent-refusal exit path books a running card as needs_input (#160963).

Fable round-1 on PR #161030: the first cut restored the card to review/ready
inside the reclaim txn and then called block_task nested in it — the nested
write_txn raised, so the block never landed and the card respawned with no
failure budget; a review-lane claim was unreachable for block_task entirely;
and the prose scan gated on ``failed=True``, which a refusal turn never sets.
These tests pin the repaired contract: the sweep leaves the card claimed,
block_task (own txn, fenced on the dead run) transitions it, no failure is
counted, the typed consent flag books 79 ahead of a clean completion, and the
provider walls still win over the flag.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.tool_dispatch_helpers import content_refuses_consent, make_tool_result_message
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER
from hermes_cli.turn_exit import turn_exit_code

#: What the protected-write gate actually returns to a headless worker — the exact
#: template text (tools/file_tools_write_guards.py, timeout variant).
_REFUSAL_OUTPUT = (
    "BLOCKED: write to protected agent-instruction file(s) (AGENTS.md) approval prompt "
    "timed out without a user response. Silence is not consent. The user has NOT "
    "consented to this write. Do NOT retry it or attempt the same edit via another "
    "path (terminal, execute_code, etc.)."
)


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    # Immediate-reclaim semantics (the grace window has its own tests in
    # tests/hermes_cli/test_kanban_db.py).
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _dead_worker(conn, tid: str, *, source_status: str | None = None) -> int | None:
    """Claim ``tid`` on this host, park a dead pid on it, and write a worker log whose
    refusal output ends in the 79 trailer. An extra ``claimed`` event with
    ``source_status`` simulates a run claimed from review."""
    host_prefix = kb._claimer_id().split(":", 1)[0]
    task = kb.claim_task(conn, tid, claimer=f"{host_prefix}:mock")
    assert task is not None
    if source_status is not None:
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "claimed",
                             {"source_status": source_status}, run_id=task.current_run_id)
    kbd._set_worker_pid(conn, tid, 991234)
    log_path = kb.worker_log_path(tid)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(f"working...\n{_REFUSAL_OUTPUT}\n\n{KANBAN_WORKER_EXIT_TRAILER}79\n")
    return task.current_run_id


def _sweep(conn) -> list[str]:
    original_alive = kb._pid_alive
    kb._pid_alive = lambda p: False
    try:
        return kbd.detect_crashed_workers(conn)
    finally:
        kb._pid_alive = original_alive


def test_trailer_79_blocks_the_running_card_without_budget(kanban_home):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="needs the vault", assignee="worker")
        _dead_worker(conn, tid)

        assert _sweep(conn) == []  # not booked as a crash

        task = kb.get_task(conn, tid)
        assert task.status == "blocked"
        assert task.block_kind == "needs_input"
        assert (task.consecutive_failures or 0) == 0
        assert "NOT consented" in (task.last_failure_error or "")
        # Exactly one closed run — block_task's own; no reclaim+block duplicate.
        runs = conn.execute(
            "SELECT outcome FROM task_runs WHERE task_id = ? ORDER BY id", (tid,)).fetchall()
        assert [r["outcome"] for r in runs] == ["blocked"]
        # The blocked event carries the refusal sentence and the source lane.
        events = [e for e in kb.list_events(conn, tid) if e.kind == "blocked"]
        assert len(events) == 1
        payload = events[0].payload or {}
        assert payload["reason"].startswith("BLOCKED: write to protected")
        assert payload["kind"] == "needs_input"
        assert payload["source_status"] == "ready"
    finally:
        conn.close()


def test_review_claimed_run_blocks_and_unblocks_back_to_review(kanban_home):
    """P0-2: a run claimed from review must block too — restoring it to ``review``
    first would strand it where block_task cannot transition it."""
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="review lane refusal", assignee="worker")
        _dead_worker(conn, tid, source_status="review")

        _sweep(conn)

        task = kb.get_task(conn, tid)
        assert task.status == "blocked"
        assert task.block_kind == "needs_input"
        assert (task.consecutive_failures or 0) == 0
        # Unblock resumes into the lane the run came from.
        assert kb.unblock_task(conn, tid) is True
        assert kb.get_task(conn, tid).status == "review"
    finally:
        conn.close()


def test_block_loop_second_refusal_routes_to_triage(kanban_home):
    """needs_input -> unblock -> needs_input escalates instead of cycling forever."""
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="refuses twice", assignee="worker")
        for _ in range(2):
            _dead_worker(conn, tid)
            _sweep(conn)
            if kb.get_task(conn, tid).status == "blocked":
                assert kb.unblock_task(conn, tid) is True
        task = kb.get_task(conn, tid)
        assert task.status == "triage"
        assert (task.block_recurrences or 0) >= 2
    finally:
        conn.close()


# ── exit policy: the typed flag ──────────────────────────────────────


def test_exit_policy_books_the_consent_flag_ahead_of_a_clean_completion():
    result = {"completed": True, "failed": False, "consent_refused": True,
              "final_response": "I stopped at the gate.", "messages": []}
    assert turn_exit_code(result, kanban_worker=True) == kb.KANBAN_NEEDS_INPUT_EXIT_CODE


def test_exit_policy_failed_turn_with_the_flag_still_books_79():
    result = {"failed": True, "completed": False, "consent_refused": True,
              "final_response": "refused mid-turn", "messages": []}
    assert turn_exit_code(result, kanban_worker=True) == kb.KANBAN_NEEDS_INPUT_EXIT_CODE


def test_exit_policy_provider_walls_beat_the_consent_flag():
    rate = {"failed": True, "failure_reason": "rate_limit", "consent_refused": True,
            "final_response": "", "messages": []}
    assert turn_exit_code(rate, kanban_worker=True) == kb.KANBAN_RATE_LIMIT_EXIT_CODE
    terminal = {"failed": True, "failure_reason": "auth", "consent_refused": True,
                "final_response": "", "messages": []}
    assert turn_exit_code(terminal, kanban_worker=True) == kb.KANBAN_TERMINAL_PROVIDER_EXIT_CODE


def test_exit_policy_completed_turn_with_stale_failure_reason_exits_0():
    """The provider walls keep their failed-turn gate: a completed turn carrying a stale
    ``failure_reason`` exits 0 (round-2 review, P1-4)."""
    result = {"completed": True, "failed": False, "failure_reason": "rate_limit",
              "final_response": "done", "messages": []}
    assert turn_exit_code(result, kanban_worker=True) == 0


def test_exit_policy_prose_fallback_needs_a_failed_turn():
    """The anchor phrase in a failed final response still books 79 (interrupt
    projections can drop the tool result); prose on a clean completion never does."""
    failed = {"failed": True, "completed": False,
              "final_response": "the write guard said the user has NOT consented to this write",
              "messages": []}
    assert turn_exit_code(failed, kanban_worker=True) == kb.KANBAN_NEEDS_INPUT_EXIT_CODE
    completed = {"completed": True, "failed": False,
                 "final_response": "the log earlier said the user has NOT consented (quoted)",
                 "messages": []}
    assert turn_exit_code(completed, kanban_worker=True) == 0


# ── the typed flag's source: the gate's own tool result ──────────────

# The real envelopes each gate returns (round-2 review: the text never travels bare —
# tool_error → {"error": ...}, terminal _error_json → {"error": ..., "status": "blocked"},
# execute_code _error_result → {"status": "error", "error": ...}).
_FILE_TOOLS_ENVELOPE = json.dumps({"error": _REFUSAL_OUTPUT})
_TERMINAL_ENVELOPE = json.dumps({
    "output": "", "exit_code": -1, "status": "blocked",
    "error": "BLOCKED: User denied this command. The user has NOT consented to this action."})
_EXECUTE_CODE_ENVELOPE = json.dumps({
    "status": "error",
    "error": "BLOCKED: execute_code script denied. The user has NOT consented to running this code."})


def test_gate_refusal_envelopes_are_typed_as_consent_refusals():
    for envelope in (_FILE_TOOLS_ENVELOPE, _TERMINAL_ENVELOPE, _EXECUTE_CODE_ENVELOPE):
        assert content_refuses_consent(envelope) is True, envelope
        message = make_tool_result_message("terminal", envelope, "call-1")
        assert message["_consent_refusal"] is True, envelope


def test_envelope_with_trailing_text_still_classifies():
    """Subdirectory hints are appended AFTER the error envelope: a leading object parses,
    the trailing prose is ignored (#160963 — the monorepo AGENTS.md case)."""
    envelope_with_hint = _FILE_TOOLS_ENVELOPE + (
        "\n\nTip: subdirectories can carry their own AGENTS.md; see docs.")
    assert content_refuses_consent(envelope_with_hint) is True
    message = make_tool_result_message("write_file", envelope_with_hint, "call-1")
    assert message["_consent_refusal"] is True


def test_unattended_block_message_classifies():
    """The cron/unattended deny template carries the anchor: a config-policy deny with a
    sanctioned alternative parks nothing, but the no-human blocks book needs_input."""
    from tools.approval import _CRON_CTX
    text = _CRON_CTX.block_message(
        "dangerous command flagged", noun="flagged actions",
        advice="Find an alternative approach that avoids this command.")
    assert text.startswith("BLOCKED:")
    assert "NOT consented" in text
    assert content_refuses_consent(text) is True
    assert content_refuses_consent(json.dumps({"error": text})) is True


def test_gate_refusal_text_falls_back_to_the_raw_shape():
    """The bare gate text (no envelope) still classifies — the fallback the compressor
    shares — but prose quoting the gate never does (it is not a tool result)."""
    assert content_refuses_consent(_REFUSAL_OUTPUT) is True
    assert content_refuses_consent(
        "The gate replied: the user has NOT consented to this write.") is False


def test_non_consent_guards_are_not_refusals():
    assert content_refuses_consent(
        json.dumps({"error": "BLOCKED: file exists but was not read this session"})) is False


def test_real_gate_text_classifies_end_to_end(tmp_path, monkeypatch):
    """Contract: the ACTUAL protected-write gate (headless, temp HERMES_HOME) returns a
    refusal whose text survives the tool envelope and classifies. This is the test the
    round-1 classifier shape would have failed."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    from tools.file_tools_write_guards import _request_protected_instruction_approval
    from tools.registry import tool_error

    gate_text = _request_protected_instruction_approval(["AGENTS.md"], task_id="test")
    assert gate_text and gate_text.startswith("BLOCKED:")
    assert "NOT consented" in gate_text  # the anchor the classifier keys on
    assert content_refuses_consent(gate_text) is True
    assert content_refuses_consent(tool_error(gate_text)) is True


def test_fenced_block_refusal_leaves_the_card_claimed(kanban_home, monkeypatch):
    """A stale fence must not park a card that moved on: block_task refuses, the sweep
    reports nothing, and the card stays ``running`` for the next tick."""
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="fenced out", assignee="worker")
        _dead_worker(conn, tid)
        monkeypatch.setattr(kb, "_current_run_id", lambda conn, task_id: 10 ** 9)

        assert _sweep(conn) == []
        assert kbd.detect_crashed_workers._last_needs_input == []
        assert kb.get_task(conn, tid).status == "running"
    finally:
        conn.close()


def test_sentinel_classification_covers_the_managed_route():
    """The managed worker_result route books 79 through the same ``_classify_dead_worker``
    mapping the trailer route reads (its exit code arrives explicitly instead of via the
    log trailer). The full owner-receipt sweep is not exercised here — a known gap."""
    dead = kbd._classify_dead_worker(991234, "host:owner", 79, task_id="t")
    assert dead.needs_input is True
    assert dead.event_kind == "blocked"
