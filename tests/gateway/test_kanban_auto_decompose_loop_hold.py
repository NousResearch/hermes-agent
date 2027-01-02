"""Composed block-loop recovery contracts for #75444 and #79728.

Only auxiliary inference and worker spawning are stubbed. The board, repeated
block fixture, gateway tick, promotion writes and dispatch claims are real.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from gateway import kanban_watchers_dispatcher as watchers
from gateway.kanban_watchers_common import _resolve_auto_decompose_settings
from hermes_cli import kanban as cli
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as dispatch
from hermes_cli import kanban_decompose as decompose
from hermes_cli import kanban_specify as specify
from tests.hermes_cli.test_kanban_block_kinds import _make_running_again, _running_task


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.create_board("loop-test")
    monkeypatch.setattr(watchers, "_board_slugs", lambda _kb: ["loop-test"])
    monkeypatch.setattr(decompose.profiles_mod, "profile_exists", lambda _: True)
    monkeypatch.setattr(dispatch, "_profile_exists_fn", lambda: lambda _: True)
    monkeypatch.setattr(decompose, "_build_roster", lambda: (
        [{"name": "worker", "description": "bounded worker", "has_description": True}], {"worker"},
    ))
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {
        "kanban": {"auto_decompose": True, "default_assignee": "worker"},
    })
    settings = watchers._DispatcherSettings(60, None, None, 2, 0, True, None, None)
    with kb.scoped_current_board("loop-test"):
        yield watchers._KanbanDispatcher(kb, settings)


def _park(conn, kind="capability"):
    tid = _running_task(conn, title="waiting for a prerequisite")
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET body='original operator scope' WHERE id=?", (tid,))
    for recurrence in range(kb.BLOCK_RECURRENCE_LIMIT):
        if recurrence:
            assert kb.unblock_task(conn, tid)
            _make_running_again(conn, tid)
        assert kb.block_task(conn, tid, reason="prerequisite unchanged", kind=kind)
    task = kb.get_task(conn, tid)
    # The breaker no longer routes to triage: the card stays ``blocked`` with the
    # loop event; reaching triage is an explicit router/human decision from here.
    assert task is not None and task.status == "blocked"
    assert any(e.kind == "block_loop_detected" for e in kb.list_events(conn, tid))
    # Model the router's explicit triage routing. No release event is appended:
    # the hold surface below is exercised exactly as the pre-fix triage-parked state was.
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status='triage' WHERE id=?", (tid,))
    return tid


def _reply(fanout=False):
    return json.dumps({
        "fanout": True,
        "tasks": [{"title": "bounded child", "body": "child spec", "assignee": "worker"}],
    } if fanout else {
        "fanout": False, "title": "tightened task", "body": "new spec", "assignee": "worker",
    })


def _stub_aux(monkeypatch, fanout=False, before_reply=None):
    calls = []

    def aux(verb, task_id, **kwargs):
        calls.append(task_id)
        if before_reply:
            before_reply(task_id)
        return _reply(fanout), ""

    monkeypatch.setattr(decompose, "_call_aux", aux)
    monkeypatch.setattr(specify, "_call_aux", aux)
    return calls


def _tick(board, limit=5):
    enabled, _ = _resolve_auto_decompose_settings(lambda: {"kanban": {"auto_decompose": True}})
    assert enabled
    return board.auto_decompose_tick(limit)


def _dispatch(conn):
    spawned = []

    def spawn(task, workspace, board=None):
        spawned.append(task.id)
        return 424242

    result = dispatch.dispatch_once(conn, spawn_fn=spawn, max_spawn=10, max_in_progress=10)
    assert {tid for tid, *_ in result.spawned} == set(spawned)
    return spawned


@pytest.mark.parametrize("fanout", [False, True], ids=["single", "fanout"])
@pytest.mark.parametrize("kind", ["capability", None], ids=["typed", "untyped"])
def test_tick_and_dispatch_preserve_escalation(board, monkeypatch, fanout, kind):
    calls = _stub_aux(monkeypatch, fanout)
    with kbc.connect_closing() as conn:
        parked = _park(conn, kind)
        original = kb.get_task(conn, parked)
        assert original is not None
        initial_claims = sum(e.kind == "claimed" for e in kb.list_events(conn, parked))
        control = kb.create_task(conn, title="fresh intake", triage=True, assignee="worker")
        assert _tick(board) == 1
        assert calls == [control], "only fresh intake may reach auxiliary inference"
        after = kb.get_task(conn, parked)
        assert after is not None
        assert (after.title, after.body, after.status, after.assignee, after.workspace_path) == (
            original.title, original.body, "triage", original.assignee, original.workspace_path,
        )
        assert parked not in _dispatch(conn)
        assert sum(e.kind == "claimed" for e in kb.list_events(conn, parked)) == initial_claims
        assert _tick(board) == 0
        assert calls == [control]
        assert kb.get_task(conn, parked).status == "triage"


@pytest.mark.parametrize("entry", ["decompose", "specify"])
def test_direct_automatic_entry_refuses_before_aux(board, monkeypatch, entry):
    calls = _stub_aux(monkeypatch)
    with kbc.connect_closing() as conn:
        parked = _park(conn)
    run = decompose.decompose_task if entry == "decompose" else specify.specify_task
    assert not run(parked, author="auto-decomposer").ok
    assert calls == []


@pytest.mark.parametrize("entry", ["single", "fanout", "specify"])
def test_escalation_during_inference_cannot_be_promoted(board, monkeypatch, entry):
    with kbc.connect_closing() as conn:
        tid = _running_task(conn)
        assert kb.block_task(conn, tid, reason="prerequisite", kind="capability")
        assert kb.unblock_task(conn, tid)
        # Begin inference on fresh triage, then the existing worker escalates
        # during the slow auxiliary request. Promotion must recheck in its txn.
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='triage' WHERE id=?", (tid,))

    def escalate(task_id):
        with kbc.connect_closing() as conn:
            _make_running_again(conn, task_id)
            assert kb.block_task(conn, task_id, reason="prerequisite", kind="capability")

    calls = _stub_aux(monkeypatch, entry == "fanout", before_reply=escalate)
    run = specify.specify_task if entry == "specify" else decompose.decompose_task
    outcome = run(tid, author="auto-decomposer")
    assert calls == [tid]
    assert not outcome.ok, "an in-flight auxiliary reply cannot release a newer escalation"
    with kbc.connect_closing() as conn:
        task = kb.get_task(conn, tid)
        assert task is not None
        # The escalation stands as a loop-parked BLOCKED card (the breaker no
        # longer routes to triage); the promotion still could not release it.
        assert (task.status, task.body) == ("blocked", None)
        assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 1
        assert tid not in _dispatch(conn)


def test_explicit_specify_releases_without_permanent_history_exclusion(board, monkeypatch):
    calls = _stub_aux(monkeypatch)
    with kbc.connect_closing() as conn:
        tid = _park(conn)
    # Existing operator verb, deliberately targeted, not an automatic sweep.
    args = argparse.Namespace(task_id=tid, all=False, tenant=None, json=True, force=True)
    assert cli._cmd_specify(args) == 0
    assert calls == [tid]
    with kbc.connect_closing() as conn:
        assert kb.get_task(conn, tid).status == "ready"
        assert tid in _dispatch(conn)
        assert kb.complete_task(conn, tid, result="prerequisite resolved")
        # Re-triage the same card: its historical escalation must not poison
        # later intake. No newer release event is inserted by this fixture.
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='triage' WHERE id=?", (tid,))
        assert _tick(board) == 1
        assert calls == [tid, tid]
        assert kb.get_task(conn, tid).status == "ready"


@pytest.mark.parametrize("fanout", [False, True], ids=["single", "fanout"])
def test_parked_rows_do_not_starve_fresh_intake_at_page_cap(board, monkeypatch, fanout):
    calls = _stub_aux(monkeypatch, fanout)
    with kbc.connect_closing() as conn:
        # More than list_triage_ids' 1,000-row cap, each through the real breaker.
        for _ in range(1001):
            tid = _park(conn)
            with kb.write_txn(conn):
                conn.execute("UPDATE tasks SET priority=10 WHERE id=?", (tid,))
        fresh = kb.create_task(conn, title="fresh behind parked page", triage=True, assignee="worker")
    assert _tick(board, limit=1) == 1, "filter escalations before the triage page cap"
    assert calls == [fresh]


@pytest.mark.parametrize("event", ["specified", "decomposed", "promoted"])
def test_automatic_promotion_events_do_not_release_escalation(board, monkeypatch, event):
    calls = _stub_aux(monkeypatch)
    with kbc.connect_closing() as conn:
        tid = _park(conn)
        # A pre-fix automatic rewrite may be newer than the escalation, but
        # it is not evidence that an operator resolved the prerequisite.
        with kb.write_txn(conn):
            kb._append_event(conn, tid, event, None)
    assert _tick(board) == 0
    assert calls == []


@pytest.mark.parametrize("entry", ["specify", "decompose"])
@pytest.mark.parametrize("raw", [None, "", '{"fanout":false}'])
def test_failed_explicit_recovery_keeps_hold(board, monkeypatch, entry, raw):
    with kbc.connect_closing() as conn:
        tid = _park(conn)
    monkeypatch.setattr(specify, "_call_aux", lambda *a, **k: (raw, "aux unavailable"))
    monkeypatch.setattr(decompose, "_call_aux", lambda *a, **k: (raw, "aux unavailable"))
    args = argparse.Namespace(task_id=tid, all_triage=False, tenant=None, json=True, force=True)
    command = cli._cmd_specify if entry == "specify" else cli._cmd_decompose
    assert command(args) == 1
    calls = _stub_aux(monkeypatch)
    assert _tick(board) == 0
    assert calls == []
    with kbc.connect_closing() as conn:
        task = kb.get_task(conn, tid)
        assert task is not None
        assert (task.status, task.body) == ("triage", "original operator scope")
        assert not any(e.kind == "triage_escalation_recovered" for e in kb.list_events(conn, tid))


@pytest.mark.parametrize("fanout", [False, True], ids=["single", "fanout"])
def test_forced_decompose_releases_only_after_success(board, monkeypatch, fanout):
    calls = _stub_aux(monkeypatch, fanout)
    with kbc.connect_closing() as conn:
        tid = _park(conn)
    args = argparse.Namespace(task_id=tid, all_triage=False, tenant=None, json=True, force=True)
    assert cli._cmd_decompose(args) == 0
    assert calls == [tid]
    with kbc.connect_closing() as conn:
        task = kb.get_task(conn, tid)
        assert task is not None and task.status != "triage"
        assert task.block_recurrences == 0
        assert task.block_kind is None
        assert any(e.kind == "triage_escalation_recovered" for e in kb.list_events(conn, tid))
        spawned = _dispatch(conn)
        if fanout:
            assert tid not in spawned
            assert spawned
            for child in spawned:
                assert kb.complete_task(conn, child, result="child complete")
            assert tid in _dispatch(conn)
        else:
            assert tid in spawned
        assert kb.block_task(conn, tid, reason="new prerequisite", kind="capability")
        assert kb.get_task(conn, tid).status == "blocked", "successful recovery earns a fresh block budget"


def test_bulk_force_does_not_release_unselected_parked_cards(board, monkeypatch):
    calls = _stub_aux(monkeypatch)
    with kbc.connect_closing() as conn:
        parked = _park(conn)
        fresh = kb.create_task(conn, title="fresh", triage=True, assignee="worker")
    args = argparse.Namespace(task_id=None, all_triage=True, tenant=None, json=True, force=True)
    assert cli._cmd_specify(args) == 0
    assert calls == [fresh]
    with kbc.connect_closing() as conn:
        assert kb.get_task(conn, parked).status == "triage"


def test_operator_status_move_releases_past_escalation(board, monkeypatch):
    calls = _stub_aux(monkeypatch)
    with kbc.connect_closing() as conn:
        tid = _park(conn)
        # Existing dashboard status-move audit shape; no new recovery API.
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "status", {"status": "triage", "requested_status": "triage"})
    assert _tick(board) == 1
    assert calls == [tid]


def test_triage_selection_preserves_tenant_and_priority(board):
    with kbc.connect_closing() as conn:
        low = kb.create_task(conn, title="lower", triage=True, assignee="worker", tenant="selected", priority=1)
        high = kb.create_task(conn, title="higher", triage=True, assignee="worker", tenant="selected", priority=2)
        kb.create_task(conn, title="other tenant", triage=True, assignee="worker", tenant="other", priority=3)
    assert decompose.list_triage_ids(tenant="selected") == [high, low]
    assert specify.list_triage_ids(tenant="selected") == [high, low]


@pytest.fixture
def old_writer_board(board):
    # Captured after a separate pinned-main process ran the real breaker and
    # gateway tick, then backed up and closed its DB. These are persisted data,
    # not a ready row fabricated by this reader or a forced recovery call.
    data = json.loads((Path(__file__).parents[1] / "fixtures/kanban/loop_hold_old_writer.json").read_text())
    with kbc.connect_closing() as conn:
        with kb.write_txn(conn):
            for table, rows in data.items():
                for row in rows:
                    columns = ", ".join(row)
                    placeholders = ", ".join("?" for _ in row)
                    conn.execute(f"INSERT INTO {table} ({columns}) VALUES ({placeholders})", tuple(row.values()))
        held = next(t.id for t in kb.list_tasks(conn) if kb.is_loop_parked(conn, t.id))
        fresh = next(t.id for t in kb.list_tasks(conn) if not kb.is_loop_parked(conn, t.id))
        assert kb.get_task(conn, held).status == kb.get_task(conn, fresh).status == "ready"
    return held, fresh


def test_ready_restart_does_not_claim_old_writer_hold(old_writer_board):
    held, fresh = old_writer_board
    with kbc.connect_closing() as conn:
        runs = len(kb.list_runs(conn, held))
        events = kb.list_events(conn, held)
        assert fresh in (spawned := _dispatch(conn))
        assert held not in spawned
        assert kb.get_task(conn, held).status == "triage"
        assert kb.is_loop_parked(conn, held)
        assert len(kb.list_runs(conn, held)) == runs
        assert kb.list_events(conn, held) == events


def test_ancestor_cascade_is_not_targeted_release(old_writer_board):
    held, _ = old_writer_board
    with kbc.connect_closing() as conn:
        parent = kb.create_task(conn, title="earlier milestone", assignee="worker")
        assert kb.complete_task(conn, parent, result="milestone delivered")
        kb.link_tasks(conn, parent, held)
        affected = kb.invalidate_descendants_for_parent_reopen(conn, parent, author="operator")
        assert held in [row["id"] for row in affected["invalidated"]]
        assert kb.is_loop_parked(conn, held)
        kb.recompute_ready(conn)
        assert kb.get_task(conn, held).status == "triage"
        assert held not in _dispatch(conn)


def test_scheduled_timer_is_not_targeted_release(old_writer_board):
    held, _ = old_writer_board
    with kbc.connect_closing() as conn:
        assert kb.schedule_task(conn, held, reason="wait until deadline", until="2020-01-01T00:00:00Z")
        assert kb.is_loop_parked(conn, held)
        kb.recompute_ready(conn)
        assert kb.is_loop_parked(conn, held)
        assert kb.get_task(conn, held).status == "triage"
        assert held not in _dispatch(conn)


@pytest.mark.parametrize("verb", [specify, decompose], ids=["specify", "decompose"])
def test_bulk_force_rechecks_hold_after_listing(board, monkeypatch, verb):
    with kbc.connect_closing() as conn:
        tid = _running_task(conn)
        assert kb.block_task(conn, tid, reason="same", kind="capability")
        assert kb.unblock_task(conn, tid)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='triage' WHERE id=?", (tid,))
    select = verb.list_triage_ids

    def list_then_park(**kwargs):
        ids = select(**kwargs)
        assert ids == [tid]
        with kbc.connect_closing() as conn:
            _make_running_again(conn, tid)
            assert kb.block_task(conn, tid, reason="same", kind="capability")
            assert kb.is_loop_parked(conn, tid)
        return ids

    monkeypatch.setattr(verb, "list_triage_ids", list_then_park)
    calls = _stub_aux(monkeypatch)
    args = argparse.Namespace(task_id=None, all_triage=True, force=True, json=True, tenant=None)
    command = cli._cmd_specify if verb is specify else cli._cmd_decompose
    assert command(args) == 1
    with kbc.connect_closing() as conn:
        # The recheck caught the mid-listing escalation: no aux calls, and the
        # card stays loop-parked blocked (the breaker no longer routes to triage).
        assert (calls, kb.get_task(conn, tid).status, kb.is_loop_parked(conn, tid)) == ([], "blocked", True)


@pytest.mark.parametrize("source", ["ready", "review"])
@pytest.mark.parametrize("released", [False, True], ids=["held", "released"])
def test_claim_transaction_rechecks_hold(board, source, released):
    with kbc.connect_closing() as conn:
        tid = _park(conn)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status=? WHERE id=?", (source, tid))
            if released:
                kb._append_event(conn, tid, "status", {"status": source})
        runs = len(kb.list_runs(conn, tid))
        events = kb.list_events(conn, tid)
        claim = kb.claim_task if source == "ready" else kb.claim_review_task
        claimed = claim(conn, tid, claimer="worker")
        assert (claimed is not None) == released
        assert kb.get_task(conn, tid).status == ("running" if released else "triage")
        assert len(kb.list_runs(conn, tid)) == runs + int(released)
        if not released:
            assert kb.is_loop_parked(conn, tid)
            assert kb.list_events(conn, tid) == events


@pytest.mark.parametrize("source", ["todo"])
def test_recompute_restores_recoverable_triage(board, monkeypatch, source):
    # A loop-parked card that leaked into an active lane (``todo``) is pulled back
    # to triage. A card the new breaker just left ``blocked`` is deliberately NOT
    # restored: its ``block_loop_detected`` carries ``triage_requires=router_decision``,
    # so it stays ``blocked`` for a router/human decision instead of being
    # auto-routed. That corrected landing is covered by
    # test_kanban_block_kinds.py::test_cap_hit_card_stays_blocked_across_dispatch_tick_and_claim.
    with kbc.connect_closing() as conn:
        tid = _park(conn)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status=? WHERE id=?", (source, tid))
        assert kb.recompute_ready(conn) == 0
        assert kb.get_task(conn, tid).status == "triage"
        assert kb.is_loop_parked(conn, tid)
    calls = _stub_aux(monkeypatch)
    args = argparse.Namespace(task_id=tid, all_triage=False, tenant=None, json=True, force=True)
    assert cli._cmd_specify(args) == 0
    assert calls == [tid]
    with kbc.connect_closing() as conn:
        assert tid in _dispatch(conn)


@pytest.mark.parametrize(("kind", "payload", "release"), [
    ("status", {"status": "ready", "requested_status": "ready"}, True),
    ("status", {"status": "ready"}, True),
    ("status", {"status": "todo", "reason": "ancestor_reopened", "parent": "earlier"}, False),
    ("status", {"status": "ready", "automatic": True}, False),
    ("status", None, False),
    ("status", {}, False),
    ("status", "malformed", False),
    ("status", "null", False),
    ("unblocked", None, True),
    ("unblocked", {}, True),
    ("unblocked", {"status": "review", "resume_status": "review"}, True),
    ("unblocked", {"deadline": 1, "status": "ready"}, False),
    ("unblocked", {"deadline": None, "status": "ready"}, False),
    ("unblocked", {"automatic": True}, False),
    ("unblocked", "malformed", False),
    ("unblocked", "null", False),
    ("promoted_manual", None, True),
    ("triage_escalation_recovered", None, True),
    ("completed", None, True),
    ("review_requested", {"summary": "ready"}, True),
    ("decomposed", {"child_ids": ["child"]}, True),
    ("decomposed", {"child_ids": []}, False),
    ("decomposed", "malformed", False),
    ("dependency_wait", {"kind": "dependency", "source_status": "ready"}, True),
    ("dependency_wait", {"reason": "parent_not_done", "parent": "earlier"}, False),
    ("reclaimed", {"manual": True}, True),
    ("reclaimed", {"reason": "orphaned_running"}, False),
    ("specified", {"changed_fields": ["body"]}, False),
])
def test_legacy_release_payload_classification(board, kind, payload, release):
    with kbc.connect_closing() as conn:
        tid = _park(conn)
        with kb.write_txn(conn):
            kb._append_event(conn, tid, kind, None if isinstance(payload, str) else payload)
            if isinstance(payload, str):
                conn.execute("UPDATE task_events SET payload=? WHERE id=(SELECT MAX(id) FROM task_events)", (payload,))
        assert kb.is_loop_parked(conn, tid) == (not release)
        assert (tid in decompose.list_triage_ids()) == release
        assert (tid in specify.list_triage_ids()) == release


def test_explicit_unblock_still_releases_hold(board):
    with kbc.connect_closing() as conn:
        tid = _park(conn)
        # An upgraded board can still contain the old blocked landing. The
        # explicit API must work before automatic reconciliation as well.
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='blocked' WHERE id=?", (tid,))
        assert not kb.unblock_task(conn, tid)
        assert kb.unblock_task(conn, tid, allow_loop_parked=True)
        assert not kb.is_loop_parked(conn, tid)
        assert tid in _dispatch(conn)


def test_dashboard_move_still_releases_hold(board):
    from plugins.kanban.dashboard.plugin_api import _set_status_direct

    with kbc.connect_closing() as conn:
        tid = _park(conn)
        assert _set_status_direct(conn, tid, "ready")
        assert not kb.is_loop_parked(conn, tid)
        assert tid in _dispatch(conn)


@pytest.mark.parametrize(("kind", "payload"), [
    ("status", {"status": "todo", "reason": "ancestor_reopened"}),
    ("unblocked", {"deadline": 1}),
])
def test_synthetic_event_does_not_replace_an_explicit_release(board, kind, payload):
    with kbc.connect_closing() as conn:
        tid = _park(conn)
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "promoted_manual", None)
            kb._append_event(conn, tid, kind, payload)
        assert not kb.is_loop_parked(conn, tid)
        assert tid in decompose.list_triage_ids()
