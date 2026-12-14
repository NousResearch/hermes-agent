"""Dispatcher must leave per-task diagnostics for unknown assignees (#122422).

A card assigned to a profile that does not exist lands in the aggregate
``skipped_nonspawnable`` bucket with no per-task event, so ``show``/``tail``
never explain why the card sits in ``ready`` forever.

The dispatcher now writes an ``unknown_assignee`` board event (once, on the
first tick that refuses the card) carrying ``classification: capability``:
the missing profile is a capability gap, not a request for Ro input.
``hermes kanban diagnostics`` surfaces the same card as an ``unknown_assignee``
finding classified ``capability``, never ``needs_input``.

All tests use a temporary HERMES_HOME/board only — they never touch the real
board.
"""
from __future__ import annotations

from pathlib import Path

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


def _isolated_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    # A dispatcher-spawned worker exports these pins; a test must not inherit
    # them or it would write cards onto the real board instead of the temp one.
    for var in (
        "HERMES_KANBAN_DB",
        "HERMES_KANBAN_BOARD",
        "HERMES_KANBAN_HOME",
        "HERMES_KANBAN_WORKSPACES_ROOT",
    ):
        monkeypatch.delenv(var, raising=False)
    kb.init_db()
    return home


def _unknown_assignee_event(kinds_payloads, tid):
    return [
        (kind, payload)
        for (kind, payload) in kinds_payloads
        if kind == "unknown_assignee"
        and isinstance(payload, dict)
        and payload.get("assignee") == "no-such-profile"
    ]


def test_unknown_assignee_skip_writes_per_task_event(tmp_path, monkeypatch):
    """The skip must append a per-task board event naming the missing profile
    and classifying the card ``capability``; the card stays ready and is never
    spawned."""
    _isolated_home(tmp_path, monkeypatch)
    from hermes_cli import profiles

    monkeypatch.setattr(profiles, "profile_exists", lambda name: False)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="demo", assignee="no-such-profile")
        res = kbd.dispatch_once(conn, dry_run=False)
        kinds = [(e.kind, e.payload) for e in kb.list_events(conn, tid)]
        task = kb.get_task(conn, tid)
    assert res.skipped_nonspawnable == [tid]
    assert task is not None and task.status == "ready"
    matches = _unknown_assignee_event(kinds, tid)
    assert matches, f"no per-task unknown_assignee event, kinds={[k for k, _ in kinds]}"
    assert matches[0][1]["classification"] == "capability"


def test_unknown_assignee_skip_event_is_written_once(tmp_path, monkeypatch):
    """The condition never expires on its own: repeated ticks must not append a
    row each (one per minute forever; one per foreign home on a shared board),
    and a dry-run tick writes nothing."""
    _isolated_home(tmp_path, monkeypatch)
    from hermes_cli import profiles

    monkeypatch.setattr(profiles, "profile_exists", lambda name: False)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="demo", assignee="no-such-profile")
        kbd.dispatch_once(conn, dry_run=True)
        assert "unknown_assignee" not in [e.kind for e in kb.list_events(conn, tid)]
        for _ in range(3):
            kbd.dispatch_once(conn, dry_run=False)
        kinds = [e.kind for e in kb.list_events(conn, tid)]
    assert kinds.count("unknown_assignee") == 1
    assert "skipped_nonspawnable" not in kinds


def test_unknown_assignee_diagnostic_is_capability_not_needs_input(tmp_path, monkeypatch):
    """The diagnostics report must classify the card ``capability`` (missing
    profile), not ``needs_input`` (a decision for Ro)."""
    _isolated_home(tmp_path, monkeypatch)
    from hermes_cli import profiles
    from hermes_cli.kanban_diagnostics import compute_task_diagnostics

    monkeypatch.setattr(profiles, "profile_exists", lambda name: False)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="demo", assignee="no-such-profile")
        kbd.dispatch_once(conn, dry_run=False)
        task = kb.get_task(conn, tid)
        events = kb.list_events(conn, tid)
        runs = kb.list_runs(conn, tid)
    diags = compute_task_diagnostics(task, events, runs)
    unknown = [d for d in diags if d.kind == "unknown_assignee"]
    assert unknown, f"no unknown_assignee diagnostic, kinds={[d.kind for d in diags]}"
    assert unknown[0].severity == "error"
    assert unknown[0].data["classification"] == "capability"
    assert unknown[0].data["block_kind"] == "capability"
    # No finding may route the card to a human decision instead.
    assert not [d for d in diags if d.data.get("block_kind") == "needs_input"]
    assert not [d for d in diags if d.kind == "stranded_in_ready"]


def test_known_profile_is_not_unknown_and_spawns(tmp_path, monkeypatch):
    """Control: a real profile must not produce the refusal event or the
    capability finding."""
    _isolated_home(tmp_path, monkeypatch)
    from hermes_cli import profiles

    monkeypatch.setattr(profiles, "profile_exists", lambda name: True)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="demo", assignee="real-profile")
        res = kbd.dispatch_once(
            conn, dry_run=False, spawn_fn=lambda task, workspace: 0
        )
        kinds = [e.kind for e in kb.list_events(conn, tid)]
        task = kb.get_task(conn, tid)
    assert len(res.spawned) == 1 and res.spawned[0][0] == tid
    assert "unknown_assignee" not in kinds
    assert task is not None and task.status == "running"