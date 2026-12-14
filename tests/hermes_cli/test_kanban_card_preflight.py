"""K-A1 — card contract + dispatch-time preflight.

A declared ``dir`` workspace that does not exist, or a ``Preflight: code`` card
with no ``Test command:`` line, is refused BEFORE the claim/spawn with a
structured reason (``preflight_refused`` task event + ``DispatchResult.
preflight_blocked``); read-only/docs cards stay accepted; legacy cards without
contract sections are not broken.
"""
from __future__ import annotations

from pathlib import Path

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_card_preflight as kcp

_VALID_DIR_BODY = """Do the thing.
Preflight: code
Workspace: /repo
Authorized files: hermes_cli/kanban_*.py
Test command: scripts/run_tests.sh tests/hermes_cli/test_x.py
Verification criteria: the referenced tests pass
"""


def _isolated_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _spawnable(monkeypatch):
    monkeypatch.setattr(kbd, "_profile_exists_fn", lambda: (lambda name: True))


def _dispatch(conn, monkeypatch, tmp_path, *, body, ws_kind="dir", ws_path=None,
              **dispatch_kwargs):
    """Create the card and run one tick with a recording spawn stub; the stub
    never spawns a process, so a claimed card only proves the gate passed."""
    calls = []

    def spawn(task, workspace):
        calls.append((task.id, workspace))
        return 1234

    _spawnable(monkeypatch)
    tid = kb.create_task(
        conn, title="demo", body=body, assignee="libry",
        workspace_kind=ws_kind, workspace_path=ws_path,
    )
    res = kbd.dispatch_once(conn, spawn_fn=spawn, dry_run=False, **dispatch_kwargs)
    return tid, res, calls


# --- pure contract parsing -------------------------------------------------


def test_parse_contract_code_sections():
    c = kcp.parse_contract(_VALID_DIR_BODY)
    assert c["mode"] == "code"
    assert c["test_command"].startswith("scripts/run_tests.sh")
    assert c["authorized_files"] == "hermes_cli/kanban_*.py"
    assert c["verification_criteria"] == "the referenced tests pass"


def test_parse_contract_french_labels_and_bullets():
    c = kcp.parse_contract(
        "- **Fichiers autorisés**: src/\n- Commande de tests: pytest -x\n"
        "- Critères vérifiables: vert\nPreflight: lecture seule\n"
    )
    assert c["mode"] == "readonly"
    assert c["test_command"] == "pytest -x"
    assert c["authorized_files"] == "src/"
    assert c["verification_criteria"] == "vert"


def test_parse_contract_last_occurrence_wins():
    c = kcp.parse_contract("Preflight: readonly\nPreflight: code\n")
    assert c["mode"] == "code"


def test_parse_contract_unknown_mode_degrades_to_none():
    c = kcp.parse_contract("Preflight: whatever\n")
    assert c["mode"] is None


def test_parse_contract_none_body_never_raises():
    assert kcp.parse_contract(None)["mode"] is None
    assert kcp.parse_contract("")["test_command"] is None


# --- preflight_check decisions ---------------------------------------------


def test_preflight_accepts_valid_code_card(tmp_path):
    assert kcp.preflight_check(_VALID_DIR_BODY, "dir", str(tmp_path)) is None


def test_preflight_refuses_missing_dir_workspace(tmp_path):
    missing = str(tmp_path / "not-there")
    r = kcp.preflight_check("Plain card", "dir", missing)
    assert r is not None and r["code"] == kcp.REFUSE_WORKSPACE_MISSING
    assert r["workspace_path"] == missing


def test_preflight_ignores_generated_workspaces(tmp_path):
    # scratch is generated at claim time; a worktree is created by the resolver.
    assert kcp.preflight_check("Preflight: code\nTest command: pytest", "scratch", None) is None
    assert kcp.preflight_check(
        "Preflight: code\nTest command: pytest", "worktree", str(tmp_path / "wt"),
    ) is None


def test_preflight_refuses_code_card_without_test_command(tmp_path):
    body = "Preflight: code\nWorkspace: /repo\nAuthorized files: src/\n"
    r = kcp.preflight_check(body, "dir", str(tmp_path))
    assert r is not None and r["code"] == kcp.REFUSE_NO_TEST_COMMAND


def test_preflight_exempts_readonly_and_legacy_cards(tmp_path):
    # readonly/docs markers exempt the test-command check; legacy cards have no
    # marker and are checked for workspace existence only (a VALID path).
    assert kcp.preflight_check("Preflight: readonly\nDocs task.", "dir", str(tmp_path)) is None
    assert kcp.preflight_check("Preflight: docs\nDocs task.", "dir", str(tmp_path)) is None
    assert kcp.preflight_check("Just do the thing.", "dir", str(tmp_path)) is None


# --- dispatcher integration on a temp board --------------------------------


def test_dispatch_spawns_valid_code_card(tmp_path, monkeypatch):
    _isolated_home(tmp_path, monkeypatch)
    ws = tmp_path / "repo"; ws.mkdir()
    with kbc.connect() as conn:
        tid, res, calls = _dispatch(conn, monkeypatch, tmp_path, body=_VALID_DIR_BODY, ws_path=str(ws))
    assert res.preflight_blocked == []
    assert [c[0] for c in calls] == [tid]
    assert str(ws) in calls[0][1]
    assert "preflight_refused" not in [e.kind for e in kb.list_events(conn, tid)]
    task = kb.get_task(conn, tid)
    assert task is not None and task.status == "running"  # claimed + spawned by the stub


def test_dispatch_refuses_missing_workspace_path(tmp_path, monkeypatch):
    _isolated_home(tmp_path, monkeypatch)
    missing = tmp_path / "not-there"
    with kbc.connect() as conn:
        tid, res, calls = _dispatch(conn, monkeypatch, tmp_path, body="Plain card", ws_path=str(missing))
        assert res.preflight_blocked == [(tid, kcp.REFUSE_WORKSPACE_MISSING)]
        assert calls == []  # no worker, no claim
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "ready"  # the card keeps its lane
        assert not missing.exists()  # the dispatcher did not auto-create it
        events = [e for e in kb.list_events(conn, tid) if e.kind == "preflight_refused"]
        assert len(events) == 1
        assert events[0].payload.get("code") == kcp.REFUSE_WORKSPACE_MISSING
        # Repeated ticks + a dry run deduplicate the event.
        for _ in range(2):
            r2 = kbd.dispatch_once(conn, spawn_fn=lambda *a, **k: 1, dry_run=False)
            assert r2.preflight_blocked == [(tid, kcp.REFUSE_WORKSPACE_MISSING)]
        rdry = kbd.dispatch_once(conn, dry_run=True)
        assert rdry.preflight_blocked == [(tid, kcp.REFUSE_WORKSPACE_MISSING)]
        events = [e for e in kb.list_events(conn, tid) if e.kind == "preflight_refused"]
        assert len(events) == 1  # one event per distinct payload, not per tick
        # An unrelated event (an operator comment) in between must not re-arm
        # the dedup: the refusal is still the same, so no second row is written.
        kb.add_comment(conn, tid, "operator", "working on the path")
        r3 = kbd.dispatch_once(conn, spawn_fn=lambda *a, **k: 1, dry_run=False)
        assert r3.preflight_blocked == [(tid, kcp.REFUSE_WORKSPACE_MISSING)]
        events = [e for e in kb.list_events(conn, tid) if e.kind == "preflight_refused"]
        assert len(events) == 1


def test_dispatch_exempts_readonly_card(tmp_path, monkeypatch):
    _isolated_home(tmp_path, monkeypatch)
    ws = tmp_path / "docs"; ws.mkdir()
    with kbc.connect() as conn:
        tid, res, calls = _dispatch(
            conn, monkeypatch, tmp_path,
            body="Preflight: readonly\nWrite the docs.", ws_path=str(ws),
        )
    assert res.preflight_blocked == []
    assert [c[0] for c in calls] == [tid]


def test_dispatch_keeps_legacy_card_without_sections(tmp_path, monkeypatch):
    _isolated_home(tmp_path, monkeypatch)
    ws = tmp_path / "old"; ws.mkdir()
    with kbc.connect() as conn:
        tid, res, calls = _dispatch(
            conn, monkeypatch, tmp_path, body="Just do the thing.", ws_path=str(ws),
        )
    assert res.preflight_blocked == []
    assert [c[0] for c in calls] == [tid]


def test_dispatch_refuses_code_card_without_test_command(tmp_path, monkeypatch):
    _isolated_home(tmp_path, monkeypatch)
    ws = tmp_path / "repo"; ws.mkdir()
    with kbc.connect() as conn:
        tid, res, calls = _dispatch(
            conn, monkeypatch, tmp_path,
            body="Preflight: code\nWorkspace: " + str(ws) + "\nAuthorized files: src/\n",
            ws_path=str(ws),
        )
        assert res.preflight_blocked == [(tid, kcp.REFUSE_NO_TEST_COMMAND)]
        assert calls == []
        events = [e for e in kb.list_events(conn, tid) if e.kind == "preflight_refused"]
        assert len(events) == 1
        assert (events[0].payload or {}).get("code") == kcp.REFUSE_NO_TEST_COMMAND


# --- reserved per-profile-cap path ------------------------------------------
#
# With ``kanban.max_in_progress_per_profile`` configured the tick claims inside
# ``_dispatch_lane_task_reserved``, so the preflight gate must run BEFORE that
# branch: a capped assignee must not be the bypass around the gate.


def test_dispatch_with_cap_refuses_missing_workspace(tmp_path, monkeypatch):
    _isolated_home(tmp_path, monkeypatch)
    missing = tmp_path / "not-there"
    with kbc.connect() as conn:
        tid, res, calls = _dispatch(
            conn, monkeypatch, tmp_path,
            body="Plain card", ws_path=str(missing),
            max_in_progress_per_profile=2,
        )
        assert res.preflight_blocked == [(tid, kcp.REFUSE_WORKSPACE_MISSING)]
        assert calls == []  # no claim, no spawn through the reserved path
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "ready"  # the card keeps its lane
        assert not missing.exists()  # no directory auto-created
        events = [e for e in kb.list_events(conn, tid) if e.kind == "preflight_refused"]
        assert len(events) == 1
        assert (events[0].payload or {}).get("code") == kcp.REFUSE_WORKSPACE_MISSING
        # Repeated capped ticks + a dry run deduplicate the event.
        r2 = kbd.dispatch_once(
            conn, spawn_fn=lambda *a, **k: 1, dry_run=False,
            max_in_progress_per_profile=2,
        )
        assert r2.preflight_blocked == [(tid, kcp.REFUSE_WORKSPACE_MISSING)]
        rdry = kbd.dispatch_once(conn, dry_run=True, max_in_progress_per_profile=2)
        assert rdry.preflight_blocked == [(tid, kcp.REFUSE_WORKSPACE_MISSING)]
        events = [e for e in kb.list_events(conn, tid) if e.kind == "preflight_refused"]
        assert len(events) == 1


def test_dispatch_with_cap_refuses_code_card_without_test_command(tmp_path, monkeypatch):
    _isolated_home(tmp_path, monkeypatch)
    ws = tmp_path / "repo"; ws.mkdir()
    with kbc.connect() as conn:
        tid, res, calls = _dispatch(
            conn, monkeypatch, tmp_path,
            body="Preflight: code\nWorkspace: " + str(ws) + "\nAuthorized files: src/\n",
            ws_path=str(ws),
            max_in_progress_per_profile=2,
        )
        assert res.preflight_blocked == [(tid, kcp.REFUSE_NO_TEST_COMMAND)]
        assert calls == []
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "ready"
        events = [e for e in kb.list_events(conn, tid) if e.kind == "preflight_refused"]
        assert len(events) == 1
        assert (events[0].payload or {}).get("code") == kcp.REFUSE_NO_TEST_COMMAND


def test_dispatch_with_cap_still_spawns_valid_card(tmp_path, monkeypatch):
    # Positive control: the cap path itself dispatches a valid card, so the
    # gate did not turn the reserved branch into a blanket refusal.
    _isolated_home(tmp_path, monkeypatch)
    ws = tmp_path / "repo"; ws.mkdir()
    with kbc.connect() as conn:
        tid, res, calls = _dispatch(
            conn, monkeypatch, tmp_path, body=_VALID_DIR_BODY, ws_path=str(ws),
            max_in_progress_per_profile=2,
        )
        assert res.preflight_blocked == []
        assert [c[0] for c in calls] == [tid]
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "running"


def test_dispatch_suppression_line_names_preflight(tmp_path):
    res = kbd.DispatchResult(
        preflight_blocked=[("t_1", "workspace_missing"), ("t_2", "no_test_command")],
    )
    line = kbd.describe_suppression([res])
    assert "preflight_workspace_missing=1" in line
    assert "preflight_no_test_command=1" in line
