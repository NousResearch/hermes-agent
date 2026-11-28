"""Card prerequisite preflight: every legal state before a card enters ``ready``.

Covers the five declaration families (none, secret, approval, policy, hardware)
on both sides: satisfied prerequisites queue the card, unsatisfied ones park it
``blocked`` (kind ``capability``) with an actionable comment naming the missing
item, and no transition into ``ready`` can bypass the gate.

Offline: temp ``HERMES_HOME`` plus real files/directories under ``tmp_path``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pytest

from hermes_cli import kanban as kb_cli
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_prereqs as kp
from hermes_cli import kanban_transfer as ktransfer
from hermes_cli.kanban_parser import build_parser


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    return home


@pytest.fixture
def conn(kanban_home):
    with kbc.connect_closing() as c:
        yield c


def _block(*lines: str) -> str:
    return "Do the work.\n\n```kanban-prerequisites\n" + "\n".join(lines) + "\n```\n"


def _create(conn, *, title="card", body=None, **kwargs):
    return kb.create_task(
        conn, title=title, assignee="impl", body=body, **kwargs,
    )


def _preflight_comment(conn, task_id) -> str:
    return "\n".join(
        c.body for c in kb.list_comments(conn, task_id) if c.author == "preflight"
    )


def _preflight_event(conn, task_id) -> dict:
    events = [e for e in kb.list_events(conn, task_id) if e.kind == "blocked"]
    assert events, "expected a blocked event"
    return dict(events[-1].payload or {})


# ---------------------------------------------------------------------------
# State 1: no declared prerequisites
# ---------------------------------------------------------------------------

def test_card_without_prerequisites_queues_ready(conn, tmp_path):
    tid = _create(conn, body="Plain body, no block.")
    task = kb.get_task(conn, tid)
    assert task.status == "ready"
    assert task.block_kind is None
    assert kp.latest_failures(conn, tid) == []


def test_card_with_a_block_of_only_comments_queues_ready(conn, tmp_path):
    tid = _create(conn, body=_block("# nothing to do here", ""))
    assert kb.get_task(conn, tid).status == "ready"


# ---------------------------------------------------------------------------
# State 2: secret / key file
# ---------------------------------------------------------------------------

def test_present_and_readable_secret_queues_ready(conn, tmp_path):
    key = tmp_path / "service-account.json"
    key.write_text("{}")
    tid = _create(conn, body=_block(f"secret: {key}"))
    assert kb.get_task(conn, tid).status == "ready"


def test_missing_secret_blocks_before_queueing_and_names_the_file(conn, tmp_path):
    missing = tmp_path / "keys" / "prod.json"
    tid = _create(conn, body=_block(f"secret: {missing}"))

    task = kb.get_task(conn, tid)
    assert task.status == "blocked"
    assert task.block_kind == "capability"
    # Never visible to the dispatcher as work.
    assert tid not in {t.id for t in kb.list_tasks(conn, status="ready")}

    payload = _preflight_event(conn, tid)
    assert payload["reason"] == "prerequisite_preflight"
    assert payload["failures"][0]["kind"] == "secret"
    assert str(missing) in payload["failures"][0]["error"]

    comment = _preflight_comment(conn, tid)
    assert str(missing) in comment
    assert "required key file is missing" in comment
    assert f"hermes kanban unblock {tid}" in comment


@pytest.mark.platforms("posix")
@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permission bits")
def test_unreadable_secret_blocks_before_queueing(conn, tmp_path):
    key = tmp_path / "locked.key"
    key.write_text("secret")
    key.chmod(0)
    try:
        tid = _create(conn, body=_block(f"secret: {key}"))
        task = kb.get_task(conn, tid)
        assert task.status == "blocked"
        assert "not readable" in _preflight_comment(conn, tid)
    finally:
        key.chmod(0o600)


def test_relative_secret_path_fails_closed(conn, tmp_path):
    tid = _create(conn, body=_block("secret: keys/prod.json"))
    assert kb.get_task(conn, tid).status == "blocked"
    assert "must be absolute" in _preflight_comment(conn, tid)


# ---------------------------------------------------------------------------
# State 3: approval / protected write
# ---------------------------------------------------------------------------

def test_unapproved_write_blocks_before_queueing(conn, tmp_path):
    tid = _create(conn, body=_block("approval: prod-sql-apply"))
    task = kb.get_task(conn, tid)
    assert task.status == "blocked"
    assert task.block_kind == "capability"
    comment = _preflight_comment(conn, tid)
    assert "approval 'prod-sql-apply' is not recorded" in comment
    assert f"hermes kanban approve {tid} prod-sql-apply" in comment


def test_approval_is_scoped_to_the_card_that_needs_it(conn, tmp_path):
    needs = _create(conn, title="needs approval", body=_block("approval: prod-sql-apply"))
    other = _create(conn, title="other card")
    kp.grant_approval(conn, other, "prod-sql-apply", actor="phil")
    # A grant on another card must not unlock this one.
    assert not kb.unblock_task(conn, needs)
    assert kb.get_task(conn, needs).status == "blocked"

    kp.grant_approval(conn, needs, "prod-sql-apply", actor="phil", note="approved by ops")
    assert kb.unblock_task(conn, needs)
    assert kb.get_task(conn, needs).status == "ready"


def test_revoked_approval_blocks_the_next_unblock(conn, tmp_path):
    tid = _create(conn, body=_block("approval: prod-sql-apply"))
    kp.grant_approval(conn, tid, "prod-sql-apply", actor="phil")
    kp.revoke_approval(conn, tid, "prod-sql-apply")
    assert not kb.unblock_task(conn, tid)
    assert kb.get_task(conn, tid).status == "blocked"


def test_approvals_ledger_round_trip(conn, tmp_path):
    tid = _create(conn, body=_block("approval: deploy-to-prod"))
    kp.grant_approval(conn, tid, "deploy-to-prod", actor="phil", note="release window")
    kp.grant_approval(conn, tid, "deploy-to-prod", actor="olivia", note="re-confirmed")
    rows = kp.list_approvals(conn, tid)
    assert [(r["task_id"], r["name"], r["granted_by"], r["note"]) for r in rows] == [
        (tid, "deploy-to-prod", "olivia", "re-confirmed"),
    ]
    assert kp.revoke_approval(conn, tid, "deploy-to-prod")
    assert kp.list_approvals(conn, tid) == []


def test_board_transfer_does_not_carry_approvals(conn, tmp_path):
    tid = _create(conn, body=_block("approval: deploy-to-prod"))
    kp.grant_approval(conn, tid, "deploy-to-prod", actor="phil")
    with kb.write_txn(conn):
        ktransfer._scrub_local_state(conn)
    assert kp.list_approvals(conn, tid) == []


def test_scrubbing_an_old_board_without_the_ledger_table_does_not_raise(conn):
    """An export snapshots the file without opening it, so a pre-feature board
    has no kanban_approvals table and the scrub must skip it."""
    conn.execute("DROP TABLE kanban_approvals")
    with kb.write_txn(conn):
        ktransfer._scrub_local_state(conn)  # must not raise
    assert kp.list_approvals(conn) == []  # listing tolerates the old board too


# ---------------------------------------------------------------------------
# State 4: policy constraint
# ---------------------------------------------------------------------------

def test_satisfied_policy_queues_ready(conn, tmp_path):
    tid = _create(
        conn, body=_block("policy: completion_contract == local-only"),
        completion_contract="local-only",
    )
    assert kb.get_task(conn, tid).status == "ready"


def test_violated_policy_blocks_and_names_field_and_value(conn, tmp_path):
    tid = _create(
        conn, body=_block("policy: completion_contract == local-only"),
        completion_contract="acme/repo",
    )
    task = kb.get_task(conn, tid)
    assert task.status == "blocked"
    comment = _preflight_comment(conn, tid)
    assert "policy is violated" in comment
    assert "completion_contract='acme/repo'" in comment
    assert "completion_contract == local-only" in comment


def test_numeric_policy_binds_the_task_runtime_cap(conn, tmp_path):
    over = _create(
        conn, title="over cap", body=_block("policy: max_runtime_seconds <= 3600"),
        max_runtime_seconds=7200,
    )
    under = _create(
        conn, title="under cap", body=_block("policy: max_runtime_seconds <= 3600"),
        max_runtime_seconds=1800,
    )
    assert kb.get_task(conn, over).status == "blocked"
    assert kb.get_task(conn, under).status == "ready"


def test_unknown_policy_field_fails_closed(conn, tmp_path):
    tid = _create(conn, body=_block("policy: colours == green"))
    assert kb.get_task(conn, tid).status == "blocked"
    assert "unknown card field 'colours'" in _preflight_comment(conn, tid)


# ---------------------------------------------------------------------------
# State 5: hardware / external device
# ---------------------------------------------------------------------------

def test_present_hardware_queues_ready(conn, tmp_path):
    volume = tmp_path / "Backup"
    volume.mkdir()
    tid = _create(conn, body=_block(f"hardware: {volume}"))
    assert kb.get_task(conn, tid).status == "ready"


def test_absent_hardware_blocks_before_queueing(conn, tmp_path):
    volume = tmp_path / "Backup"
    tid = _create(conn, body=_block(f"hardware: {volume}"))
    assert kb.get_task(conn, tid).status == "blocked"
    assert "required hardware is not present" in _preflight_comment(conn, tid)
    assert str(volume) in _preflight_comment(conn, tid)


# ---------------------------------------------------------------------------
# Malformed declarations fail closed
# ---------------------------------------------------------------------------

def test_unknown_prerequisite_kind_blocks(conn, tmp_path):
    tid = _create(conn, body=_block("secrets: /tmp/key"))
    assert kb.get_task(conn, tid).status == "blocked"
    assert "unknown prerequisite kind 'secrets'" in _preflight_comment(conn, tid)


def test_unparseable_line_blocks(conn, tmp_path):
    tid = _create(conn, body=_block("secret"))
    assert kb.get_task(conn, tid).status == "blocked"
    assert "cannot read this line" in _preflight_comment(conn, tid)


def test_bullet_list_form_is_accepted(conn, tmp_path):
    key = tmp_path / "key.pem"
    key.write_text("k")
    tid = _create(conn, body=_block(f"- secret: {key}"))
    assert kb.get_task(conn, tid).status == "ready"


def test_dispatch_contract_labels_share_the_fence_without_blocking(conn):
    """`Live data:` / `Rollback:` belong to the dispatch-contract preflight, not this
    one: a card that declares them in the documented shared fence must not be read as
    a typo of a prerequisite kind (dispatch still enforces the rollback rule)."""
    tid = _create(conn, body=_block(
        "live-data: prod Postgres orders table",
        "rollback: pg_restore -d orders /backups/orders-2026-11-26.dump",
    ))
    task = kb.get_task(conn, tid)
    assert task is not None and task.status == "ready"
    assert _preflight_comment(conn, tid) == ""


# ---------------------------------------------------------------------------
# Every transition into ready is gated
# ---------------------------------------------------------------------------

def test_manual_promote_refuses_a_missing_prerequisite(conn, tmp_path):
    parent = _create(conn, title="parent")
    missing = tmp_path / "later.json"
    child = _create(conn, title="child", parents=[parent], body=_block(f"secret: {missing}"))
    conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (parent,))
    assert kb.get_task(conn, child).status == "todo"

    ok, err = kb.promote_task(conn, child, actor="tester")
    assert not ok
    assert str(missing) in err
    assert kb.get_task(conn, child).status == "todo"

    ok_dry, err_dry = kb.promote_task(conn, child, actor="tester", dry_run=True)
    assert not ok_dry and str(missing) in err_dry


def test_parent_completion_parks_the_child_instead_of_queueing_it(conn, tmp_path):
    parent = _create(conn, title="parent")
    missing = tmp_path / "later.json"
    child = _create(conn, title="child", parents=[parent], body=_block(f"secret: {missing}"))
    assert kb.get_task(conn, child).status == "todo"

    kb.complete_task(conn, parent, summary="done")
    kb.recompute_ready(conn)

    task = kb.get_task(conn, child)
    assert task.status == "blocked"
    assert task.block_kind == "capability"
    assert str(missing) in _preflight_comment(conn, child)


def test_parent_completion_queues_a_child_whose_prerequisites_are_met(conn, tmp_path):
    key = tmp_path / "key.pem"
    key.write_text("k")
    parent = _create(conn, title="parent")
    child = _create(conn, title="child", parents=[parent], body=_block(f"secret: {key}"))

    kb.complete_task(conn, parent, summary="done")
    kb.recompute_ready(conn)

    assert kb.get_task(conn, child).status == "ready"


def test_claim_blocks_a_ready_card_whose_secret_vanished(conn, tmp_path):
    key = tmp_path / "key.pem"
    key.write_text("k")
    tid = _create(conn, body=_block(f"secret: {key}"))
    assert kb.get_task(conn, tid).status == "ready"

    key.unlink()
    assert kb.claim_task(conn, tid) is None
    task = kb.get_task(conn, tid)
    assert task.status == "blocked"
    assert task.block_kind == "capability"
    assert "required key file is missing" in _preflight_comment(conn, tid)


def test_unblock_rechecks_the_prerequisite(conn, tmp_path):
    key = tmp_path / "key.pem"
    key.write_text("k")
    tid = _create(conn, body=_block(f"secret: {key}"))
    kb.block_task(conn, tid, reason="worker needed a break", kind="needs_input")
    key.unlink()

    assert not kb.unblock_task(conn, tid)
    assert kb.get_task(conn, tid).status == "blocked"
    assert "required key file is missing" in _preflight_comment(conn, tid)


def test_reopened_review_lands_blocked_when_a_prerequisite_vanished(conn, tmp_path):
    key = tmp_path / "key.pem"
    key.write_text("k")
    tid = _create(conn, body=_block(f"secret: {key}"))
    claimed = kb.claim_task(conn, tid)
    assert claimed is not None
    ok, _ = kb.request_review(conn, tid, summary="done", with_reason=True)
    assert ok
    key.unlink()

    assert kb.reopen_review_task(conn, tid)
    assert kb.get_task(conn, tid).status == "blocked"


# ---------------------------------------------------------------------------
# CLI surfaces
# ---------------------------------------------------------------------------

def _cli_args(argv: list[str]) -> argparse.Namespace:
    root = argparse.ArgumentParser()
    build_parser(root.add_subparsers(dest="command"))
    return root.parse_args(["kanban", *argv])


def test_cli_create_reports_the_preflight_refusal(kanban_home, tmp_path, capsys):
    missing = tmp_path / "nope.json"
    rc = kb_cli.kanban_command(_cli_args([
        "create", "needs a key", "--assignee", "impl",
        "--body", _block(f"secret: {missing}"),
    ]))
    out = capsys.readouterr().out
    assert rc == 0
    assert "blocked" in out
    assert str(missing) in out
    assert "required key file is missing" in out


def test_tool_create_reports_preflight_failures(tmp_path, monkeypatch):
    """The orchestrator's kanban_create result names the unsatisfied prerequisite."""
    from tools import kanban_tools as kt

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    kb.init_db()
    missing = tmp_path / "nope.json"
    result = json.loads(kt._handle_create({
        "title": "needs a key", "assignee": "impl", "body": _block(f"secret: {missing}"),
    }))
    assert result["ok"] is True
    assert result["status"] == "blocked"
    assert result["preflight_failures"][0]["kind"] == "secret"
    assert str(missing) in result["preflight_failures"][0]["error"]


def test_cli_approve_records_the_grant(kanban_home, capsys):
    with kbc.connect_closing() as conn:
        tid = _create(conn, body=_block("approval: deploy"))
    rc = kb_cli.kanban_command(_cli_args(["approve", tid, "deploy", "--note", "ok"]))
    assert rc == 0
    assert "Approved 'deploy'" in capsys.readouterr().out
    with kbc.connect_closing() as conn:
        assert [r["name"] for r in kp.list_approvals(conn, tid)] == ["deploy"]


def test_cli_approve_is_refused_inside_a_worker(kanban_home, monkeypatch, capsys):
    with kbc.connect_closing() as conn:
        tid = _create(conn, body=_block("approval: deploy"))
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    rc = kb_cli.kanban_command(_cli_args(["approve", tid, "deploy"]))
    assert rc == 1
    assert "operator-only" in capsys.readouterr().err
    with kbc.connect_closing() as conn:
        assert kp.list_approvals(conn, tid) == []
