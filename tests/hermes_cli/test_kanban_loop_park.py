"""Regression tests for the kanban block-loop-park fix.

Incident: on the jarvis-local board a reviewer worker re-filed the same HOLD
(``block_task(kind='needs_input')``) in a loop. ``_route_block`` correctly
routes the task to ``triage`` with a ``block_loop_detected`` event at
``BLOCK_RECURRENCE_LIMIT``, but triage doubles as the auto-decomposer/specifier
input queue: ``specify_triage_task`` / ``decompose_triage_task`` promoted the
parked card back to ``todo`` unconditionally, ``recompute_ready`` promoted it
to ``ready``, and the dispatcher respawned the worker — which filed the same
HOLD again. Loop.

The fix adds a loop-park gate:

* ``kanban_db.is_loop_parked(conn, task_id)`` — newest lifecycle event
  (``block_loop_detected``/``unblocked``/``status``/``specified``/
  ``decomposed``/``promoted_manual``) is ``block_loop_detected``.
* ``specify_triage_task(..., allow_loop_parked=False)`` refuses parked roots.
* ``kanban_db_graph.decompose_triage_task(..., allow_loop_parked=False)``
  refuses parked roots.
* ``recompute_ready`` skips loop-parked ``todo`` rows.
* ``kanban_specify.list_triage_ids`` / ``kanban_decompose.list_triage_ids``
  exclude loop-parked tasks from sweep candidates.

Human release paths keep working: a ``status`` event (dashboard drag), or an
explicit ``allow_loop_parked=True`` (CLI ``--force``).

No LLM calls: only DB-layer functions are exercised (``decompose_task`` /
``specify_task`` module-level entrypoints call an aux LLM and are avoided).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time

import pytest


@pytest.fixture()
def isolated_kanban_home(monkeypatch):
    """Spin up a fresh HERMES_HOME with kanban DB + alpha/default profiles.

    The kanban DB layer resolves ``HERMES_HOME`` at connect time, so no
    ``sys.modules`` purge is needed (purging would orphan collection-time
    module references that later test files patch — see the pre-existing
    ``test_kanban_per_profile_cap`` pollution pattern). Profile identity
    dirs + the memory-sample neutralizer are kept for parity with that
    file's host-pressure immunity.
    """
    test_home = tempfile.mkdtemp(prefix="kanban_loop_park_test_")
    for prof in ("alpha", "default"):
        os.makedirs(os.path.join(test_home, "profiles", prof), exist_ok=True)
        with open(os.path.join(test_home, "profiles", prof, "config.yaml"), "w") as fh:
            fh.write("{}\n")  # identity marker: a bare dir is not a profile
    monkeypatch.setenv("HERMES_HOME", test_home)
    from hermes_cli import kanban_db
    from hermes_cli import kanban_db_dispatch
    # The module purge above discards the conftest's memory-sample neutralizer;
    # re-apply it so the host's live memory pressure cannot interfere.
    monkeypatch.setattr(kanban_db_dispatch, "_system_memory_sample", dict)
    yield kanban_db


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _row(conn, task_id):
    return conn.execute(
        "SELECT id, title, body, status, block_kind, block_recurrences "
        "FROM tasks WHERE id = ?", (task_id,),
    ).fetchone()


def _event_kinds(conn, task_id):
    rows = conn.execute(
        "SELECT kind FROM task_events WHERE task_id = ? ORDER BY id", (task_id,),
    ).fetchall()
    return [r["kind"] for r in rows]


def _event_count(conn, task_id, kind):
    return conn.execute(
        "SELECT COUNT(*) AS n FROM task_events WHERE task_id = ? AND kind = ?",
        (task_id, kind),
    ).fetchone()["n"]


def _park_task(kb, conn, title="looping reviewer card"):
    """Drive a task through the REAL block_task loop-breaker path.

    Uses the production transitions only (no SQL simulation): create -> ready,
    ``block_task(kind='needs_input')`` -> blocked (recurrences=1),
    ``unblock_task`` -> ready, ``block_task`` same kind again -> the breaker
    trips at ``BLOCK_RECURRENCE_LIMIT``: status ``triage`` plus a
    ``block_loop_detected`` event. This is exactly the reviewer-worker pattern
    from the incident (card t_5c07c48e re-promoted 48x in ~4h).
    """
    tid = kb.create_task(conn, title=title, assignee="alpha")
    assert _row(conn, tid)["status"] == "ready"
    assert kb.block_task(conn, tid, kind="needs_input",
                         reason="HOLD: waiting on reporter for repro steps") is True
    row = _row(conn, tid)
    assert row["status"] == "blocked"
    assert row["block_kind"] == "needs_input"
    assert int(row["block_recurrences"]) == 1
    assert kb.unblock_task(conn, tid) is True
    assert _row(conn, tid)["status"] == "ready"
    assert kb.block_task(conn, tid, kind="needs_input",
                         reason="HOLD: waiting on reporter for repro steps") is True
    return tid


def _insert_status_event(conn, task_id, status="triage"):
    """Insert a ``status`` event with the exact payload shape
    ``plugins/kanban/dashboard/plugin_api.py::_set_status_direct`` writes."""
    from hermes_cli import kanban_db
    with kanban_db.write_txn(conn):
        conn.execute(
            "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) "
            "VALUES (?, NULL, 'status', ?, ?)",
            (task_id, json.dumps({"status": status, "requested_status": status}),
             int(time.time())),
        )


# ---------------------------------------------------------------------------
# 1. Park detection
# ---------------------------------------------------------------------------

def test_loop_parked_detection(isolated_kanban_home):
    """After the real park sequence ``is_loop_parked`` is True; a task with no
    block history is False."""
    kb = isolated_kanban_home
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        tid = _park_task(kb, conn)
        # Park state must actually be triage + block_loop_detected.
        row = _row(conn, tid)
        assert row["status"] == "triage"
        assert "block_loop_detected" in _event_kinds(conn, tid)
        assert kb.is_loop_parked(conn, tid) is True

        clean = kb.create_task(conn, title="never blocked", assignee="alpha")
        assert kb.is_loop_parked(conn, clean) is False


# ---------------------------------------------------------------------------
# 2. specify_triage_task refuses a parked root
# ---------------------------------------------------------------------------

def test_specify_refuses_parked(isolated_kanban_home):
    """specify_triage_task on a loop-parked card returns False without
    promoting: status stays ``triage``, no ``specified`` event, title/body
    unchanged."""
    kb = isolated_kanban_home
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        tid = _park_task(kb, conn)
        before = _row(conn, tid)
        ok = kb.specify_triage_task(
            conn, tid, title="Renamed title", body="Renamed body", author="tester",
        )
        assert ok is False
        after = _row(conn, tid)
        assert after["status"] == "triage"
        assert after["title"] == before["title"]
        assert after["body"] == before["body"]
        assert _event_count(conn, tid, "specified") == 0
        # The park is still in force.
        assert kb.is_loop_parked(conn, tid) is True


# ---------------------------------------------------------------------------
# 3. recompute_ready skips parked todos (eligible path preserved separately)
# ---------------------------------------------------------------------------

def test_recompute_promotes_normal_todo_sibling(isolated_kanban_home):
    """Eligible-path preservation: a normal ``todo`` task with no block
    history is still promoted by recompute_ready (existing behavior)."""
    kb = isolated_kanban_home
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        tid = kb.create_task(conn, title="plain todo", assignee="alpha")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'todo' WHERE id = ?", (tid,))
        assert kb.recompute_ready(conn) >= 1
        assert _row(conn, tid)["status"] == "ready"
        assert _event_count(conn, tid, "promoted") == 1


def test_recompute_skips_parked_todo(isolated_kanban_home):
    """A loop-parked task whose status was stray-promoted to ``todo`` is NOT
    promoted back to ``ready`` by recompute_ready (no ``promoted`` event,
    status unchanged), while a sibling non-parked todo IS promoted."""
    kb = isolated_kanban_home
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        parked = _park_task(kb, conn)
        # Simulate a stray promotion (the pre-fix auto-promoter) landing the
        # parked card in todo.
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'todo' WHERE id = ?", (parked,))
        sibling = kb.create_task(conn, title="plain todo", assignee="alpha")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'todo' WHERE id = ?", (sibling,))
        kb.recompute_ready(conn)
        assert _row(conn, parked)["status"] == "todo"
        assert _event_count(conn, parked, "promoted") == 0
        # Sibling untouched by the park takes the eligible path.
        assert _row(conn, sibling)["status"] == "ready"
        assert _event_count(conn, sibling, "promoted") == 1


# ---------------------------------------------------------------------------
# 4. list_triage_ids excludes parked tasks
# ---------------------------------------------------------------------------

def test_list_triage_ids_excludes_parked(isolated_kanban_home):
    """With one parked and one normal triage task, both sweep surfaces
    (kanban_specify and kanban_decompose) list only the normal one."""
    kb = isolated_kanban_home
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        parked = _park_task(kb, conn, title="parked triage card")
        normal = kb.create_task(conn, title="normal triage card", assignee="alpha",
                                triage=True)
        assert _row(conn, normal)["status"] == "triage"

    from hermes_cli import kanban_specify
    from hermes_cli import kanban_decompose
    specify_ids = kanban_specify.list_triage_ids()
    decompose_ids = kanban_decompose.list_triage_ids()
    assert parked in specify_ids or normal in specify_ids  # sanity: sweep sees triage at all
    assert parked not in specify_ids
    assert normal in specify_ids
    assert parked not in decompose_ids
    assert normal in decompose_ids


# ---------------------------------------------------------------------------
# 5. allow_loop_parked=True force-promotes
# ---------------------------------------------------------------------------

def test_allow_loop_parked_promotes(isolated_kanban_home):
    """specify_triage_task(..., allow_loop_parked=True) promotes the parked
    card out of triage, and the ``specified`` event then releases the park
    (is_loop_parked -> False afterwards)."""
    kb = isolated_kanban_home
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        tid = _park_task(kb, conn)
        ok = kb.specify_triage_task(
            conn, tid, title="Force-specified", author="operator",
            allow_loop_parked=True,
        )
        assert ok is True
        # Lands in todo (or ready if recompute_ready re-promotes it — the
        # 'specified' event released the park). Either way it left triage.
        assert _row(conn, tid)["status"] in ("todo", "ready")
        assert _event_count(conn, tid, "specified") == 1
        assert kb.is_loop_parked(conn, tid) is False


# ---------------------------------------------------------------------------
# 6. status event (dashboard drag) releases the park
# ---------------------------------------------------------------------------

def test_status_event_releases_park(isolated_kanban_home):
    """A ``status`` event — same payload shape ``_set_status_direct`` writes —
    releases the park: is_loop_parked -> False."""
    kb = isolated_kanban_home
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        tid = _park_task(kb, conn)
        assert kb.is_loop_parked(conn, tid) is True
        _insert_status_event(conn, tid, status="triage")
        assert kb.is_loop_parked(conn, tid) is False


def test_specify_promotes_after_status_event(isolated_kanban_home):
    """After a ``status`` event releases the park, a normal
    specify_triage_task promotes the card (no force flag needed)."""
    kb = isolated_kanban_home
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        tid = _park_task(kb, conn)
        _insert_status_event(conn, tid, status="triage")
        ok = kb.specify_triage_task(conn, tid, title="Human-specified", author="operator")
        assert ok is True
        assert _row(conn, tid)["status"] in ("todo", "ready")


# ---------------------------------------------------------------------------
# 7. decompose_triage_task refuses a parked root
# ---------------------------------------------------------------------------

def test_decompose_refuses_parked_root(isolated_kanban_home):
    """decompose_triage_task on a loop-parked root returns None and creates
    no children."""
    kb = isolated_kanban_home
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_graph
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        tid = _park_task(kb, conn)
        result = kanban_db_graph.decompose_triage_task(
            conn, tid, root_assignee="alpha",
            children=[{"title": "child one", "body": "c1"}],
            author="decomposer",
        )
        assert result is None
        assert _row(conn, tid)["status"] == "triage"
        assert _event_count(conn, tid, "decomposed") == 0
        children = conn.execute(
            "SELECT COUNT(*) AS n FROM tasks WHERE title = 'child one'",
        ).fetchone()["n"]
        assert children == 0


def test_decompose_allows_parked_root_with_flag(isolated_kanban_home):
    """decompose_triage_task(..., allow_loop_parked=True) fans out even for a
    parked root, and the ``decomposed`` event releases the park."""
    kb = isolated_kanban_home
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_graph
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        tid = _park_task(kb, conn)
        child_ids = kanban_db_graph.decompose_triage_task(
            conn, tid, root_assignee="alpha",
            children=[{"title": "forced child", "body": "fc"}],
            author="operator",
            allow_loop_parked=True,
        )
        assert child_ids and len(child_ids) == 1
        assert _row(conn, tid)["status"] in ("todo", "ready")
        assert kb.is_loop_parked(conn, tid) is False


# ---------------------------------------------------------------------------
# 8. Incident-pattern replay: the breaker itself still routes to triage
# ---------------------------------------------------------------------------

def test_reblock_same_kind_routes_to_triage(isolated_kanban_home):
    """Real-path replay of the incident: two same-kind blocks with an unblock
    between them trip the breaker — status ``triage`` plus a
    ``block_loop_detected`` event with recurrences >= BLOCK_RECURRENCE_LIMIT.
    This pins the behavior the park fix relies on."""
    kb = isolated_kanban_home
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        tid = kb.create_task(conn, title="incident replay", assignee="alpha")
        assert kb.block_task(conn, tid, kind="needs_input", reason="HOLD first") is True
        assert kb.unblock_task(conn, tid) is True
        assert kb.block_task(conn, tid, kind="needs_input", reason="HOLD again") is True
        row = _row(conn, tid)
        assert row["status"] == "triage"
        assert row["block_kind"] == "needs_input"
        assert int(row["block_recurrences"]) >= kb.BLOCK_RECURRENCE_LIMIT
        events = conn.execute(
            "SELECT kind, payload FROM task_events WHERE task_id = ? "
            "AND kind = 'block_loop_detected' ORDER BY id", (tid,),
        ).fetchall()
        assert len(events) >= 1
        payload = json.loads(events[-1]["payload"] or "{}")
        assert int(payload.get("recurrences", 0)) >= kb.BLOCK_RECURRENCE_LIMIT
        assert payload.get("kind") == "needs_input"

    # And the routing table itself (defense in depth, no DB needed).
    new_status, event_kind, _set_sql, _params, payload = kb._route_block(
        "needs_input", "HOLD", "ready", prev_kind="needs_input", prev_recurrences=1,
    )
    assert new_status == "triage"
    assert event_kind == "block_loop_detected"
    assert int(payload["recurrences"]) >= kb.BLOCK_RECURRENCE_LIMIT

# ---------------------------------------------------------------------------
# 9. Module entrypoints refuse a parked card before any aux-LLM spend
# ---------------------------------------------------------------------------

def test_module_entrypoints_refuse_parked_before_llm(isolated_kanban_home):
    """kanban_specify.specify_task / kanban_decompose.decompose_task refuse a
    loop-parked card with an explicit loop-parked reason BEFORE the aux-LLM
    call (the temp home has no aux client configured, so a refusal reason of
    anything other than the park would mean the gate fired late or not at
    all). The card stays in triage."""
    kb = isolated_kanban_home
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_specify, kanban_decompose
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        tid = _park_task(kb, conn)

    sp = kanban_specify.specify_task(tid, author="tester")
    assert sp.ok is False
    assert "loop-parked" in sp.reason
    dc = kanban_decompose.decompose_task(tid, author="tester")
    assert dc.ok is False
    assert "loop-parked" in dc.reason

    with kbc.connect_closing() as conn:
        assert _row(conn, tid)["status"] == "triage"
        assert _event_count(conn, tid, "specified") == 0
        assert _event_count(conn, tid, "decomposed") == 0
