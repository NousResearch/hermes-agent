"""Shared Kanban archive policy: protect exactly ``ready``/``running``/``review``.

Policy: do not refuse unknown statuses, only protect the known ones. A direct
archive must succeed for every status outside the protected
set — legacy/unrecognized raw values such as ``completed`` included — and must
fail without a single mutation for the protected ones, telling the caller to
block/stop the task first. This file exercises the operator CLI surface and the
block-first / fence / verified-stop contracts the shared DB lifecycle enforces
for every caller (CLI, dashboard, agent tool).
"""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from tools import kanban_tools as kt


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    return home


PROTECTED = ("ready", "running", "review")
# Representative known non-protected statuses + a legacy raw value + an
# arbitrary unrecognized one ("don't refuse unknown").
UNPROTECTED = ("triage", "todo", "scheduled", "blocked", "done", "completed", "wibble")


def _set_status(conn, task_id, status):
    conn.execute("UPDATE tasks SET status = ? WHERE id = ?", (status, task_id))
    conn.commit()


def _event_kinds(conn, task_id):
    return [r["kind"] for r in conn.execute(
        "SELECT kind FROM task_events WHERE task_id = ? ORDER BY id", (task_id,))]


# ---------------------------------------------------------------------------
# 1. Boundary: what archives directly, what is refused
# ---------------------------------------------------------------------------


def test_cli_archive_refuses_protected_statuses_and_names_the_way_out(kanban_home):
    """No legacy CLI bypass: the operator command quotes the shared instruction
    and leaves the card, its runs and its events untouched."""
    for status in PROTECTED:
        with kbc.connect() as conn:
            tid = kb.create_task(conn, title=f"cli {status}", assignee="a")
            _set_status(conn, tid, status)
            before_kinds = _event_kinds(conn, tid)

        out = kc.run_slash(f"archive {tid}")

        assert f"cannot archive {tid}" in out, out
        assert "block" in out and "Nothing changed" in out, out
        with kbc.connect() as conn:
            row = kb.get_task(conn, tid)
            assert row is not None and row.status == status
            assert row.block_kind is None, "a refusal must never park the card"
            assert _event_kinds(conn, tid) == before_kinds, "a refusal must not write events"


def test_cli_archive_allows_every_non_protected_status(kanban_home):
    for status in UNPROTECTED:
        with kbc.connect() as conn:
            tid = kb.create_task(conn, title=f"cli {status}", assignee="a", triage=True)
            _set_status(conn, tid, status)

        out = kc.run_slash(f"archive {tid}")

        assert f"Archived {tid}" in out, out
        with kbc.connect() as conn:
            task = kb.get_task(conn, tid)
            assert task is not None and task.status == "archived"
            assert _event_kinds(conn, tid).count("archived") == 1


def test_cli_block_then_archive_is_the_supported_path(kanban_home):
    """The instruction a refusal gives is one that actually works."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="two-step", assignee="a")
        assert kb.get_task(conn, tid).status == "ready"

    refused = kc.run_slash(f"archive {tid}")
    assert f"cannot archive {tid}" in refused

    blocked = kc.run_slash(f"block {tid} waiting on credentials")
    assert f"Blocked {tid}" in blocked, blocked

    archived = kc.run_slash(f"archive {tid}")
    assert f"Archived {tid}" in archived, archived
    with kbc.connect() as conn:
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "archived"


# ---------------------------------------------------------------------------
# 2. Block-first: ready fencing, review path, verified worker stop
# ---------------------------------------------------------------------------


def test_archive_loses_to_a_dispatcher_claim_that_lands_before_the_write(kanban_home, monkeypatch):
    """The archive's status pre-read passes, then the dispatcher promotes the
    card to ``ready`` and claims it before the archive writes: the claim wins
    and the archive changes nothing (races fail closed), so a ``ready`` card is
    never archived out from under a worker."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="racer", assignee="a")
        # Archivable now, so the diagnostic pre-read passes; the dispatcher's
        # promote + claim land after it.
        _set_status(conn, tid, "blocked")
        parked = kb.get_task(conn, tid)
        assert parked is not None and parked.status == "blocked"

    real_pre_read = kb._archive_row
    seen = {"n": 0}

    def _claiming_pre_read(conn, task_id):
        # The diagnostic pre-read returns the archivable snapshot, then the
        # dispatcher's promote + claim land on the SAME connection before
        # archive_task's guarded UPDATE.
        row = real_pre_read(conn, task_id)
        if seen["n"] == 0 and task_id == tid:
            conn.execute(
                "UPDATE tasks SET status = 'ready' WHERE id = ? AND status = 'blocked'", (tid,))
            conn.execute(
                "UPDATE tasks SET status = 'running', claim_lock = 'peer:1', claim_expires = 0 "
                "WHERE id = ? AND status = 'ready' AND claim_lock IS NULL", (tid,))
        seen["n"] += 1
        return row

    monkeypatch.setattr(kb, "_archive_row", _claiming_pre_read)
    with kbc.connect() as conn:
        ok, why = kb.archive_task(conn, tid, with_reason=True)
    monkeypatch.setattr(kb, "_archive_row", real_pre_read)

    assert seen["n"] >= 1, "the stale pre-read never happened"
    assert ok is False and "changed concurrently" in why, why
    with kbc.connect() as conn:
        row = kb.get_task(conn, tid)
        assert row is not None and row.status == "running", "the claim must win"
        assert _event_kinds(conn, tid).count("archived") == 0

    # The other order: archive first, then the claim has nothing left to take.
    with kbc.connect() as conn:
        other = kb.create_task(conn, title="archive first", assignee="a", triage=True)
        assert kb.archive_task(conn, other) is True
        assert kb.claim_task(conn, other) is None
        task = kb.get_task(conn, other)
        assert task is not None and task.status == "archived"


def test_running_is_archivable_only_after_the_worker_is_stopped_and_verified(kanban_home, monkeypatch):
    """``running`` never archives directly; the block path stops the worker with
    its canonical identity (pid + start fingerprint), closes the run truthfully
    and only then lets the archive through."""
    import signal as signal_mod

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="live", assignee="a")
        host = kb._claimer_id().split(":", 1)[0]
        assert kb.claim_task(conn, tid, claimer=f"{host}:worker") is not None
        monkeypatch.setattr(kbd, "_process_fingerprint", lambda _pid: "boot:1|777")
        kbd._set_worker_pid(conn, tid, 4242)

        ok, why = kb.archive_task(conn, tid, with_reason=True)
        assert ok is False and "'running'" in why
        assert kb.get_task(conn, tid).status == "running"

        signalled = []
        assert kb.block_task(
            conn, tid, reason="operator stop", stop_worker=True,
            signal_fn=lambda pid, sig: signalled.append((pid, sig)), with_reason=True,
        ) == (True, None)
        assert signalled and signalled[0] == (4242, signal_mod.SIGTERM)
        run = kb.latest_run(conn, tid)
        assert run is not None and run.outcome == "blocked", "run must close truthfully"
        blocked = kb.get_task(conn, tid)
        assert blocked is not None and blocked.worker_pid is None

    with kbc.connect() as conn:
        assert kb.archive_task(conn, tid) is True


def test_review_card_reaches_archive_only_through_its_own_block_lane(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="subject", assignee="builder")
        assert kb.request_review(conn, tid, summary="ready", reviewer="reviewer") is True

        refused = kb.archive_task(conn, tid, with_reason=True)
        assert refused[0] is False and "stop the review" in refused[1]

        assert kb.block_task(conn, tid, reason="waiting on decision") is True
        events = [e for e in kb.list_events(conn, tid) if e.kind == "blocked"]
        assert events[-1].payload["source_status"] == "review"
        assert kb.unblock_task(conn, tid) is True
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "review", "review history must survive"

        assert kb.block_task(conn, tid, reason="still waiting") is True
        assert kb.archive_task(conn, tid) is True


def test_cli_block_surfaces_a_worker_that_could_not_be_stopped(kanban_home, monkeypatch):
    """The operator sees the stop blocker at block time, and the later archive
    refuses for exactly that reason until the process is gone."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="wedged", assignee="a")
        host = kb._claimer_id().split(":", 1)[0]
        assert kb.claim_task(conn, tid, claimer=f"{host}:worker") is not None
        monkeypatch.setattr(kbd, "_process_fingerprint", lambda _pid: "boot:1|777")
        kbd._set_worker_pid(conn, tid, 4242)
        monkeypatch.setattr(kb, "_pid_alive", lambda _pid: True)
        monkeypatch.setattr(kbd, "_poll_worker_exit", lambda *a, **k: False)

    out = kc.run_slash(f"block {tid} operator stop")
    assert f"Blocked {tid}" in out and "[!]" in out and "cannot be proven stopped" in out, out

    with kbc.connect() as conn:
        row = kb.get_task(conn, tid)
        assert row is not None and row.status == "blocked"
        assert row.worker_pid == 4242, "the identity must survive an unproven stop"
        refused = kb.archive_task(conn, tid, with_reason=True)
        assert refused[0] is False and "live worker (pid 4242)" in refused[1]


# ---------------------------------------------------------------------------
# 2. The shared DB lifecycle
# ---------------------------------------------------------------------------


def test_archive_running_task_is_refused_and_block_stops_the_worker(kanban_home, monkeypatch):
    """``running`` is protected: a direct archive is refused with no mutation
    and signals nothing. The supported path is block-first, and the block may
    only clear the worker identity once the process is PROVEN gone (pid +
    start fingerprint) — otherwise #76196 returns (a worker outliving its own
    archive and pushing work against a task nothing tracks)."""
    import json
    import signal as signal_mod

    with kbc.connect() as conn:
        t = kb.create_task(conn, title="x", assignee="a")
        host = kb._claimer_id().split(":", 1)[0]
        kb.claim_task(conn, t, claimer=f"{host}:worker")
        # A verified spawn: an uncaptured fingerprint would (correctly) refuse the signal.
        monkeypatch.setattr(kbd, "_process_fingerprint", lambda _pid: "boot:1|777")
        kbd._set_worker_pid(conn, t, 54321)
        monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)

        signalled = []
        ok, why = kb.archive_task(conn, t, with_reason=True)
        assert ok is False
        assert "'running'" in why and "stop the worker" in why
        assert signalled == [], "a refused archive must not signal anything"
        row = conn.execute(
            "SELECT status, worker_pid FROM tasks WHERE id = ?", (t,)).fetchone()
        assert (row["status"], row["worker_pid"]) == ("running", 54321)
        assert conn.execute(
            "SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = 'archived'",
            (t,),).fetchone()[0] == 0

        # Block-first: the worker is signalled with the canonical identity and
        # reaped, and only then is the identity cleared.
        assert kb.block_task(
            conn, t, reason="operator stop", signal_fn=lambda pid, sig: signalled.append((pid, sig)),
            with_reason=True, stop_worker=True,
        ) == (True, None)
        assert signalled and signalled[0] == (54321, signal_mod.SIGTERM)
        row = conn.execute(
            "SELECT status, worker_pid, worker_started_at FROM tasks WHERE id = ?", (t,)).fetchone()
        assert row["status"] == "blocked"
        assert (row["worker_pid"], row["worker_started_at"]) == (None, None)
        assert kb.latest_run(conn, t).outcome == "blocked", "the run must close truthfully"
        payload = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'block_worker_termination'",
            (t,),).fetchone()["payload"])
        assert payload["prev_pid"] == 54321
        assert payload["stopped"] is True
        assert payload["terminated"] is True

        # Now the archive is allowed: no live worker, status not protected.
        assert kb.archive_task(conn, t) is True
        assert kb.get_task(conn, t).status == "archived"


def _dashboard_block(tid):
    plugin = Path(__file__).resolve().parents[2] / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
    spec = importlib.util.spec_from_file_location("kanban_dashboard_block_test", plugin)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    with kbc.connect() as conn:
        module._STATUS_HANDLERS["blocked"](conn, tid, SimpleNamespace(block_reason="stop"))


@pytest.mark.parametrize("block", [
    lambda tid: kc.run_slash(f"block {tid} stop"),
    lambda tid: kt._handle_block({"task_id": tid, "reason": "stop"}),
    _dashboard_block,
], ids=["cli", "tool", "dashboard"])
def test_an_operator_block_stops_the_worker(kanban_home, monkeypatch, block):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="x", assignee="a")
        assert kb.claim_task(conn, tid) is not None
        monkeypatch.setattr(kbd, "_process_fingerprint", lambda _pid: "boot:1|777")
        kbd._set_worker_pid(conn, tid, 54321)
    stopped = []
    monkeypatch.setattr(kb, "_terminate_reclaimed_worker", lambda pid, *a, **k: stopped.append(pid) or {})
    monkeypatch.setattr(kb, "_worker_alive", lambda *a: False)

    block(tid)

    with kbc.connect() as conn:
        assert kb.get_task(conn, tid).status == "blocked"
    assert stopped == [54321]


def test_a_worker_blocking_its_own_card_is_not_signalled(kanban_home, monkeypatch):
    """The block tool can run outside the recorded pid (MCP bridge, gateway-hosted
    worker). A block that names the caller's own run must never stop that worker."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="x", assignee="a")
        host = kb._claimer_id().split(":", 1)[0]
        assert kb.claim_task(conn, tid, claimer=f"{host}:worker") is not None
        monkeypatch.setattr(kbd, "_process_fingerprint", lambda _pid: "boot:1|777")
        kbd._set_worker_pid(conn, tid, 54321)
        monkeypatch.setattr(kb, "_pid_alive", lambda _pid: True)
        monkeypatch.setattr(kbd, "_poll_worker_exit", lambda *a, **k: False)

        signalled = []
        ok, why = kb.block_task(
            conn, tid, reason="need a decision", expected_run_id=kb.get_task(conn, tid).current_run_id, stop_worker=True,
            signal_fn=lambda pid, sig: signalled.append((pid, sig)), with_reason=True,
        )
        assert (ok, why) == (True, None)
        assert signalled == []
        blocked = kb.get_task(conn, tid)
        assert (blocked.status, blocked.worker_pid) == ("blocked", None)


def test_archive_surviving_worker_blocks_the_archive_until_it_is_gone(kanban_home, monkeypatch):
    """A worker that cannot be stopped keeps its identity on the card: the block
    still lands (and reports the blocker), but the archive refuses with the
    precise reason until the process is actually gone."""
    import json

    with kbc.connect() as conn:
        t = kb.create_task(conn, title="x", assignee="a")
        host = kb._claimer_id().split(":", 1)[0]
        kb.claim_task(conn, t, claimer=f"{host}:worker")
        monkeypatch.setattr(kbd, "_process_fingerprint", lambda _pid: "boot:1|777")
        kbd._set_worker_pid(conn, t, 54321)
        monkeypatch.setattr(kb, "_pid_alive", lambda _pid: True)
        monkeypatch.setattr(kbd, "_poll_worker_exit", lambda *a, **k: False)

        signalled = []
        ok, why = kb.block_task(
            conn, t, reason="operator stop", stop_worker=True,
            signal_fn=lambda pid, sig: signalled.append((pid, sig)), with_reason=True,
        )
        assert ok is True and why and "cannot be proven stopped" in why
        assert signalled, "the stop must at least be attempted"
        row = conn.execute(
            "SELECT status, worker_pid FROM tasks WHERE id = ?", (t,)).fetchone()
        assert row["status"] == "blocked"
        assert row["worker_pid"] == 54321, "an unproven stop must not lose the identity"
        payload = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'block_worker_termination'",
            (t,),).fetchone()["payload"])
        assert payload["stopped"] is False
        assert payload["blocker"]

        ok, why = kb.archive_task(conn, t, with_reason=True)
        assert ok is False and "live worker (pid 54321)" in why
        assert kb.get_task(conn, t).status == "blocked", "nothing may change on refusal"

        # The process finally exits: the same card archives without any rewrite
        # of history (the identity is cleared by the archive that used it).
        monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
        assert kb.archive_task(conn, t) is True
        assert kb.get_task(conn, t).status == "archived"


def test_archive_non_running_task_does_not_attempt_termination(kanban_home):
    """A finished (``done``) card has no live worker: ``archive_task`` must not
    signal anything, and records no worker-termination event — that bookkeeping
    belongs to the block path, because ``running`` can no longer be archived."""
    with kbc.connect() as conn:
        t = kb.create_task(conn, title="x", assignee="a")
        conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (t,))
        conn.commit()
        assert kb.archive_task(conn, t) is True
        row = conn.execute(
            "SELECT 1 FROM task_events WHERE task_id = ? "
            "AND kind IN ('block_worker_termination', 'archive_worker_termination')",
            (t,),).fetchone()
        assert row is None
        assert kb.get_task(conn, t).status == "archived"


# --------------------------------------------------------------------------- Shared archive policy
# Protect exactly ready/running/review; every other status (including legacy
# raw values such as `completed`) archives directly — "don't refuse unknown."


def test_archive_task_protects_work_in_flight_only(kanban_home):
    """Boundary of the shared policy: known non-protected statuses, raw
    ``completed`` and an arbitrary unrecognized status all archive directly,
    while ``ready``/``running``/``review`` are refused with NO mutation."""
    allowed = ["triage", "todo", "scheduled", "blocked", "done", "completed", "wibble"]
    for status in allowed:
        with kbc.connect() as conn:
            tid = kb.create_task(conn, title=f"card {status}", assignee="a", triage=True)
            conn.execute("UPDATE tasks SET status = ? WHERE id = ?", (status, tid))
            conn.commit()
            events_before = conn.execute(
                "SELECT COUNT(*) FROM task_events WHERE task_id = ?", (tid,)).fetchone()[0]
            ok, why = kb.archive_task(conn, tid, with_reason=True)
            assert ok is True, f"{status!r} must archive directly, got: {why}"
            assert why is None
            assert kb.get_task(conn, tid).status == "archived"
            assert conn.execute(
                "SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = 'archived'",
                (tid,),).fetchone()[0] == 1
            assert conn.execute(
                "SELECT COUNT(*) FROM task_events WHERE task_id = ?", (tid,)).fetchone()[0] == events_before + 1

    for status in ("ready", "running", "review"):
        with kbc.connect() as conn:
            tid = kb.create_task(conn, title=f"flight {status}", assignee="a")
            conn.execute("UPDATE tasks SET status = ? WHERE id = ?", (status, tid))
            conn.commit()
            before = [dict(r) for r in conn.execute(
                "SELECT status, block_kind, claim_lock, worker_pid, current_run_id "
                "FROM tasks WHERE id = ?", (tid,))]
            ok, why = kb.archive_task(conn, tid, with_reason=True)
            assert ok is False, f"{status!r} must be protected"
            assert f"{tid!r}" in why or tid in why
            assert "block" in why
            assert kb.get_task(conn, tid).status == status, "refusal must not mutate"
            assert [dict(r) for r in conn.execute(
                "SELECT status, block_kind, claim_lock, worker_pid, current_run_id "
                "FROM tasks WHERE id = ?", (tid,))] == before
            assert conn.execute(
                "SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = 'archived'",
                (tid,),).fetchone()[0] == 0
            # Refusing must never park the card either (this tool never blocks
            # on the caller's behalf).
            assert kb.get_task(conn, tid).block_kind is None


def test_archive_of_an_already_archived_task_writes_no_second_event(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="once", assignee="a", triage=True)
        assert kb.archive_task(conn, tid) is True
        ok, why = kb.archive_task(conn, tid, with_reason=True)
        assert ok is False and "already archived" in why
        assert conn.execute(
            "SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = 'archived'",
            (tid,),).fetchone()[0] == 1
        # Archive is not deletion: the row and its history survive.
        assert kb.get_task(conn, tid) is not None


def test_archive_event_payload_is_opt_in(kanban_home):
    """``archive_task`` keeps its historical payload-less ``archived`` event for
    every existing caller (operator CLI, dashboard): the payload is opt-in, and
    only the agent tool supplies one. A refusal — payload supplied or not —
    writes no event at all, and a malformed payload is rejected before the
    write so nothing half-recorded can land."""
    provenance = {"source": "kanban_archive", "actor": "test-profile", "reason": "duplicate"}
    with kbc.connect() as conn:
        plain = kb.create_task(conn, title="cli-style", assignee="a", triage=True)
        assert kb.archive_task(conn, plain) is True
        assert kb.archive_task(conn, plain, with_reason=True) == (
            False, f"{plain} is already archived; nothing changed")

        agent = kb.create_task(conn, title="agent-style", assignee="a", triage=True)
        assert kb.archive_task(
            conn, agent, with_reason=True, event_payload=provenance) == (True, None)

        # Refused with a payload in hand: still no event, still no mutation.
        in_flight = kb.create_task(conn, title="in flight", assignee="a")
        assert in_flight and kb.get_task(conn, in_flight).status == "ready"
        refused = kb.archive_task(
            conn, in_flight, with_reason=True, event_payload=provenance)
        assert refused[0] is False and "block" in refused[1]

        # Malformed payload: rejected before any archive write happens.
        malformed = kb.create_task(conn, title="malformed", assignee="a", triage=True)
        with pytest.raises(ValueError, match="event_payload"):
            kb.archive_task(conn, malformed, event_payload=["not", "a", "dict"])
        assert kb.get_task(conn, malformed).status == "triage"

        payload_by_task = dict(conn.execute(
            "SELECT task_id, payload FROM task_events WHERE kind = 'archived'").fetchall())
        assert payload_by_task == {plain: None, agent: json.dumps(
            provenance, ensure_ascii=False)}
        assert in_flight not in payload_by_task
        assert malformed not in payload_by_task


def test_review_to_block_is_supported_and_resumes_the_review_lane(kanban_home):
    """``review`` has its own auditable stop-first path: block, then unblock
    returns the card to the review lane (never to a fresh implementation run)."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="under review", assignee="builder")
        assert kb.request_review(conn, tid, summary="ready", reviewer="reviewer") is True
        assert kb.get_task(conn, tid).status == "review"

        ok, why = kb.archive_task(conn, tid, with_reason=True)
        assert ok is False and "'review'" in why and "stop the review" in why
        assert kb.get_task(conn, tid).status == "review"

        assert kb.block_task(
            conn, tid, reason="needs_input: maintainer decision", kind="needs_input",
            with_reason=True,
        ) == (True, None)
        blocked = kb.get_task(conn, tid)
        assert blocked.status == "blocked"
        events = [e for e in kb.list_events(conn, tid) if e.kind == "blocked"]
        assert events and events[-1].payload["source_status"] == "review"

        assert kb.unblock_task(conn, tid) is True
        assert kb.get_task(conn, tid).status == "review"
        # Second stop, then the archive goes through.
        assert kb.block_task(conn, tid, reason="still waiting") is True
        assert kb.archive_task(conn, tid) is True
        assert kb.get_task(conn, tid).status == "archived"


def test_review_association_identifies_the_same_card_reviewer_run(kanban_home):
    """The default review lane is same-card: the reviewer run is this card's own
    run, identified by claimed ``source_status=review`` provenance."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="subject", assignee="builder")
        assert kb.request_review(conn, tid, summary="ready", reviewer="reviewer") is True
        assoc = kb.review_association(conn, tid)
        assert assoc["found"] is True
        assert assoc["lane"] == "same_card"
        assert assoc["reviewer"] == "reviewer"
        assert "reviewer_cards" not in assoc, "no reviewer card is inferred from the graph"
        assert assoc["active_review_run"] is None, "nobody has claimed the review yet"

        review = kb.claim_review_task(conn, tid, claimer="reviewer:1")
        assert review is not None
        assoc = kb.review_association(conn, tid)
        assert assoc["active_review_run"] is not None
        assert assoc["active_review_run"]["id"] == review.current_run_id
        assert len(assoc["review_runs"]) == 1


def test_archive_task_guarded_update_beats_a_stale_pre_read(kanban_home):
    """The diagnostic pre-read inside ``archive_task`` is allowed to be stale:
    it reports an ALLOWED status after a concurrent transition already moved the
    row into the protected set. The guard lives in the UPDATE predicate itself,
    so the archive loses that race and changes nothing."""
    with kbc.connect() as conn:
        t = kb.create_task(conn, title="racer", assignee="a")
        assert kb.get_task(conn, t).status == "ready"

        class _LyingCursor:
            def __init__(self, real):
                self._real = real

            def fetchone(self):
                return {"status": "blocked", "worker_pid": None, "worker_started_at": None}

            def __getattr__(self, name):
                return getattr(self._real, name)

        class _StaleConn:
            """Connection proxy whose ONLY lie is the archive status pre-read."""

            _PRE_READ = (
                "SELECT status, worker_pid, worker_started_at FROM tasks WHERE id = ?"
            )

            def __init__(self, real):
                self._real = real
                self.pre_read_served = False

            def execute(self, sql, params=()):
                cur = self._real.execute(sql) if not params else self._real.execute(sql, params)
                if not self.pre_read_served and sql.strip() == self._PRE_READ:
                    self.pre_read_served = True
                    return _LyingCursor(cur)
                return cur

            def __getattr__(self, name):
                return getattr(self._real, name)

        lying = _StaleConn(conn)
        assert kb.archive_task(cast(sqlite3.Connection, lying), t) is False
        assert lying.pre_read_served, "the stale pre-read never happened"
        # The guarded UPDATE saw the real status and archived nothing.
        assert kb.get_task(conn, t).status == "ready", "lost the race but archived anyway"
        assert conn.execute(
            "SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = 'archived'",
            (t,),
        ).fetchone()[0] == 0
