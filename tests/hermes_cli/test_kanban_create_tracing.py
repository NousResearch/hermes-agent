"""Identity trace on the card-creation path (ALPHA-LOT, incident t_c3fc6fe8).

A raw CLI/API create used to land with creator '-' and nothing to attribute it
to — the alpha-waiting lots survived an incident with no author, no session, no
process. ``create_task`` (and the decompose fan-out, which writes its own
``created`` events) now stamp a ``trace`` on every ``created`` event:
transport, actor, hostname, pid.

These tests create a card through each surface — CLI, dashboard/API (plugin
host), agent API, explicit transport, decompose — and assert the trace fields
exist, that a card with no known session is still attributable through its
host/pid/transport, and that the payload carries no credential.
"""

from __future__ import annotations

import json
import os
import socket
import sys
from pathlib import Path

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.kanban_db_graph import decompose_triage_task
from hermes_cli.kanban_db_trace import CREATION_TRANSPORTS, creator_trace

# The trace keys every 'created' event must carry (a superset is allowed only
# by future fields; these are the contract this ticket verifies).
_TRACE_FIELDS = {"transport", "actor", "hostname", "pid", "label"}


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def clean_transport_env(monkeypatch):
    """Strip every transport signal, so inference is never inherited."""
    for name in ("HERMES_PLUGIN_HOST_PROCESS", "HERMES_KANBAN_TASK", "HERMES_SESSION_ID"):
        monkeypatch.delenv(name, raising=False)
    # pytest's own argv is not a `hermes kanban` invocation.
    monkeypatch.setattr(sys, "argv", ["pytest", "tests/hermes_cli/test_kanban_create_tracing.py"])
    return monkeypatch


def _created_event(conn, task_id: str) -> dict:
    events = [e for e in kb.list_events(conn, task_id) if e.kind == "created"]
    assert events, f"no 'created' event for {task_id}"
    return events[-1].payload or {}


def _assert_trace(payload: dict, expected_transport: str) -> dict:
    trace = payload.get("trace")
    assert isinstance(trace, dict), f"'created' payload carries no trace: {payload!r}"
    assert _TRACE_FIELDS <= set(trace), f"trace missing fields: {sorted(trace)}"
    assert trace["transport"] == expected_transport, trace
    assert trace["transport"] in CREATION_TRANSPORTS
    assert trace["label"] == f"{trace['transport']}:{trace['hostname']}:{trace['pid']}"
    assert trace["hostname"] and isinstance(trace["hostname"], str)
    assert isinstance(trace["pid"], int) and trace["pid"] > 0
    return trace


# ---------------------------------------------------------------------------
# Per-surface creation
# ---------------------------------------------------------------------------


def test_cli_create_stamps_transport_cli(kanban_home, clean_transport_env):
    """`hermes kanban create` attributes the card to the CLI process that ran it."""
    clean_transport_env.setattr(sys, "argv", ["hermes", "kanban", "create", "--json"])
    raw = kc.run_slash("create 'traced from the cli' --assignee libry --json")
    payload = json.loads(raw)
    task_id = payload["id"] if isinstance(payload, dict) else payload["task_id"]
    with kbc.connect() as conn:
        trace = _assert_trace(_created_event(conn, task_id), "cli")
    assert trace["hostname"] == socket.gethostname()
    assert trace["pid"] == os.getpid()


def test_dashboard_create_stamps_transport_ui(kanban_home, clean_transport_env):
    """The dashboard/desktop REST door runs in the plugin host: transport 'ui'.

    ``plugins/kanban/dashboard/plugin_api.create_task`` funnels into the same
    ``kanban_db.create_task`` with ``created_by='dashboard'``; the plugin-host
    child env (``HERMES_PLUGIN_HOST_PROCESS=1``) is what marks it as the UI.
    """
    clean_transport_env.setenv("HERMES_PLUGIN_HOST_PROCESS", "1")
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="traced from the dashboard", assignee="libry",
                             created_by="dashboard")
        trace = _assert_trace(_created_event(conn, tid), "ui")
    assert trace["actor"]["creator"] == "dashboard"


def test_agent_api_create_stamps_transport_api(kanban_home, clean_transport_env):
    """The agent toolset (kanban_create) runs inside a dispatched worker."""
    clean_transport_env.setenv("HERMES_KANBAN_TASK", "t_parent")
    clean_transport_env.setenv("HERMES_SESSION_ID", "local-abc123")
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="traced from the api", assignee="libry",
                             created_by="worker", session_id="local-abc123")
        trace = _assert_trace(_created_event(conn, tid), "api")
    assert trace["actor"]["session"] == "local-abc123"


def test_explicit_transport_wins_over_inference(kanban_home, clean_transport_env):
    """A caller that KNOWS its surface says so instead of being guessed."""
    clean_transport_env.setenv("HERMES_PLUGIN_HOST_PROCESS", "1")  # would infer 'ui'
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="explicit surface", assignee="libry",
                             transport="internal")
        _assert_trace(_created_event(conn, tid), "internal")


def test_unknown_explicit_transport_falls_back_to_inference(kanban_home, clean_transport_env):
    """A bogus explicit transport must never raise — it degrades to inference."""
    clean_transport_env.setenv("HERMES_KANBAN_TASK", "t_parent")
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="bogus surface", assignee="libry", transport="carrier-pigeon")
        _assert_trace(_created_event(conn, tid), "api")


def test_decompose_children_carry_the_trace(kanban_home, clean_transport_env):
    """The decompose fan-out writes its own 'created' events: same trace."""
    with kbc.connect() as conn:
        root = kb.create_task(conn, title="a rough idea", triage=True)
        children = decompose_triage_task(
            conn, root,
            root_assignee="orchestrator",
            children=[
                {"title": "child one", "assignee": "libry"},
                {"title": "child two", "assignee": "libry"},
            ],
            author="decomposer",
        )
        for child_id in children:
            trace = _assert_trace(_created_event(conn, child_id), "internal")
            assert trace["label"].startswith("internal:")


# ---------------------------------------------------------------------------
# Attribution without a session
# ---------------------------------------------------------------------------


def test_no_session_card_is_still_attributable(kanban_home, clean_transport_env):
    """The incident shape: creator '-' — but host/pid/transport still name the writer."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="unattributed creator", assignee=None)  # created_by=None
        task = kb.get_task(conn, tid)
        assert task.created_by in (None, "")  # the '-' creator the incident found
        trace = _assert_trace(_created_event(conn, tid), "internal")
    assert trace["label"] == f"internal:{socket.gethostname()}:{os.getpid()}"
    # The actor keeps only what the runtime published (here: nothing but the
    # ambient profile) — session and creator stay None for a '-' card.
    assert set(trace["actor"]) == {"profile", "session", "creator"}
    assert trace["actor"]["session"] is None
    assert trace["actor"]["creator"] is None


def test_creator_trace_is_total(kanban_home, clean_transport_env):
    """creator_trace() never raises and never returns None, whatever the env."""
    assert isinstance(creator_trace(), dict)
    assert creator_trace(transport=None)["transport"] in CREATION_TRANSPORTS
    # A hostile environment (over-long values, unset hostname) still traces.
    clean_transport_env.setenv("HERMES_SESSION_ID", "x" * 5000)
    trace = creator_trace(session_id="s" * 5000)
    assert len(trace["actor"]["session"]) <= 128
    assert trace["label"]


# ---------------------------------------------------------------------------
# No credential leakage
# ---------------------------------------------------------------------------


def test_trace_payload_leaks_no_secret(kanban_home, clean_transport_env):
    """Read-only for the creator: the serialized event payload holds no token."""
    sentinel = "sentinel-api-key-1234567890"
    clean_transport_env.setenv("HERMES_TEST_SENTINEL_KEY", sentinel)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="no secrets here", assignee="libry",
                             session_id="local-sess", created_by="libry")
        row = conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'created'", (tid,),
        ).fetchone()
    payload = row["payload"]
    assert sentinel not in payload
    # The trace exposes exactly the five contract fields and nothing else.
    trace = json.loads(payload)["trace"]
    assert set(trace) == _TRACE_FIELDS
    assert sentinel not in json.dumps(trace)