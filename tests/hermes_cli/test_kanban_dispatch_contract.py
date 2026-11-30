"""Dispatch contract preflight: a live-data rollback line and a target-repo AGENTS.md.

Covers every card/workspace state at kanban dispatch:

1. Live data: no declaration (passes), a declaration with a real rollback line
   (passes), and a declaration with a missing, empty or placeholder rollback
   line (refused before the claim).
2. Target repo: ``scratch`` and a non-git ``dir`` are skipped by rule; a git repo
   with a readable ``AGENTS.md`` passes; a repo without one, with an empty one or
   with an unreadable one is refused and names the path; ``.hermes.md`` counts as
   the repo contract only when ``AGENTS.md`` is absent.
3. Both failures at once land in ONE comment and ONE block, with no worker, no
   run row and no retry budget spent; a fixed card dispatches after unblock.

Offline: a temp ``HERMES_HOME`` and real git repositories under ``tmp_path``.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_dispatch_contract as kdc
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd

SPAWN_PID = 4242


@pytest.fixture(autouse=True)
def _every_assignee_is_spawnable(monkeypatch):
    """The synthetic ``impl`` assignee must pass the dispatcher's profile-exists gate."""
    from hermes_cli import profiles

    monkeypatch.setattr(profiles, "profile_exists", lambda name: True)


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.discard(str(kb.kanban_db_path(board="default").resolve()))
    kb.init_db()
    return home


@pytest.fixture
def conn(kanban_home):
    with kbc.connect_closing() as connection:
        yield connection


def _block(*lines: str) -> str:
    return "Do the work.\n\n```kanban-prerequisites\n" + "\n".join(lines) + "\n```\n"


def _create(conn, *, title="card", body=None, **kwargs) -> str:
    return kb.create_task(conn, title=title, assignee="impl", body=body, **kwargs)


def _repo(tmp_path, name: str = "repo", *, agents_md: str | None = "# Contract\n", hermes_md: bool = False) -> Path:
    repo = tmp_path / name
    repo.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.email=test@example.invalid", "-c", "user.name=Test",
         "commit", "--allow-empty", "-q", "-m", "init"],
        check=True, capture_output=True,
    )
    if agents_md is not None:
        (repo / "AGENTS.md").write_text(agents_md, encoding="utf-8")
    if hermes_md:
        (repo / ".hermes.md").write_text("# Contract\n", encoding="utf-8")
    return repo


def _spy():
    calls: list[tuple[str, str]] = []

    def spawn(task, workspace):
        calls.append((task.id, workspace))
        return SPAWN_PID

    return calls, spawn


def _comments(conn, task_id: str) -> list[str]:
    return [c.body for c in kb.list_comments(conn, task_id) if c.author == kdc.COMMENT_AUTHOR]


def _block_payload(conn, task_id: str) -> dict:
    events = [
        e for e in kb.list_events(conn, task_id)
        if e.kind == "blocked" and (e.payload or {}).get("reason") == kdc.REASON
    ]
    assert events, "expected a dispatch-contract block event"
    return dict(events[-1].payload or {})


def _run_count(conn, task_id: str) -> int:
    return conn.execute("SELECT count(*) FROM task_runs WHERE task_id = ?", (task_id,)).fetchone()[0]


# ---------------------------------------------------------------------------
# 1. Live data: no declaration, a real rollback line, a missing one
# ---------------------------------------------------------------------------

def test_plain_card_with_no_declarations_dispatches(conn):
    """State 1a + 2a: no live-data declaration and a scratch workspace pass."""
    calls, spawn = _spy()
    tid = _create(conn, body="Just the work.")
    result = kbd.dispatch_once(conn, spawn_fn=spawn)
    assert [task_id for task_id, _assignee, _ws in result.spawned] == [tid]
    assert result.contract_blocked == []
    assert [task_id for task_id, _workspace in calls] == [tid]
    assert _comments(conn, tid) == []


def test_live_data_card_with_a_rollback_command_dispatches(conn):
    """State 1b: a live-data declaration with a real rollback line passes."""
    calls, spawn = _spy()
    tid = _create(conn, body=_block(
        "live-data: prod Postgres orders table",
        "rollback: pg_restore -d orders /backups/orders-2026-11-26.dump",
    ))
    result = kbd.dispatch_once(conn, spawn_fn=spawn)
    assert [task_id for task_id, _assignee, _ws in result.spawned] == [tid]
    assert [task_id for task_id, _workspace in calls] == [tid]
    assert result.contract_blocked == []
    assert _comments(conn, tid) == []


def test_live_data_card_without_a_rollback_line_is_refused_before_spawn(conn):
    """State 1c: no rollback line means no worker, no run, no retry budget."""
    calls, spawn = _spy()
    tid = _create(conn, body=_block("live-data: prod Postgres orders table"))

    result = kbd.dispatch_once(conn, spawn_fn=spawn)

    assert result.spawned == []
    assert result.contract_blocked == [tid]
    assert calls == []
    task = kb.get_task(conn, tid)
    assert task.status == "blocked"
    assert task.block_kind == "capability"
    assert task.consecutive_failures == 0
    assert _run_count(conn, tid) == 0

    comment = _comments(conn, tid)[0]
    assert "no rollback line" in comment
    assert "prod Postgres orders table" in comment
    assert "`Rollback:" in comment
    assert f"`hermes kanban unblock {tid}`" in comment
    assert "No worker was started, no run was opened and no retry budget was spent." in comment

    payload = _block_payload(conn, tid)
    assert payload["kind"] == "capability"
    assert [failure["kind"] for failure in payload["failures"]] == ["rollback"]


@pytest.mark.parametrize("value", ["", "None", "TBD", "<the undo command>", "..."], ids=[
    "empty", "none", "tbd", "angle_placeholder", "dots",
])
def test_empty_or_placeholder_rollback_line_is_refused(conn, value):
    """State 1c: a placeholder is not a rollback plan."""
    _calls, spawn = _spy()
    line = f"rollback: {value}".rstrip()
    tid = _create(conn, body=_block("live-data: prod Postgres orders table", line))
    result = kbd.dispatch_once(conn, spawn_fn=spawn)
    assert result.spawned == []
    assert result.contract_blocked == [tid]
    assert "rollback line is a placeholder" in _comments(conn, tid)[0]


def test_body_template_lines_are_enough(conn):
    """The plain card-template form (no fence) carries the same contract."""
    calls, spawn = _spy()
    tid = _create(conn, body=(
        "Migrate the orders table.\n\n"
        "**Live data:** prod Postgres orders table\n"
        "**Rollback:** pg_restore -d orders /backups/orders.dump\n"
    ))
    result = kbd.dispatch_once(conn, spawn_fn=spawn)
    assert [task_id for task_id, _assignee, _ws in result.spawned] == [tid]
    assert [task_id for task_id, _workspace in calls] == [tid]
    assert result.contract_blocked == []


def test_rollback_line_without_a_live_data_declaration_is_not_required(conn):
    """State 1a: a non-live-data card passes even with a placeholder rollback line."""
    calls, spawn = _spy()
    tid = _create(conn, body="Live data: none\nRollback: n/a\n")
    result = kbd.dispatch_once(conn, spawn_fn=spawn)
    assert [task_id for task_id, _assignee, _ws in result.spawned] == [tid]
    assert [task_id for task_id, _workspace in calls] == [tid]


def test_live_data_line_with_no_target_fails_closed(conn):
    """A `Live data:` line with no target is a malformed declaration, not a pass."""
    _calls, spawn = _spy()
    tid = _create(conn, body="Live data:\nRollback: pg_restore -d orders /b.dump\n")
    result = kbd.dispatch_once(conn, spawn_fn=spawn)
    assert result.contract_blocked == [tid]
    assert "names no target" in _comments(conn, tid)[0]


# ---------------------------------------------------------------------------
# 2. Target-repo AGENTS.md
# ---------------------------------------------------------------------------

def test_repo_with_agents_md_dispatches(conn, tmp_path):
    """State 2b: a dir in a git repo with a readable AGENTS.md passes."""
    calls, spawn = _spy()
    repo = _repo(tmp_path)
    tid = _create(conn, workspace_kind="dir", workspace_path=str(repo))
    result = kbd.dispatch_once(conn, spawn_fn=spawn)
    assert [task_id for task_id, _assignee, _ws in result.spawned] == [tid]
    assert [task_id for task_id, _workspace in calls] == [tid]
    assert result.contract_blocked == []
    assert _comments(conn, tid) == []


def test_repo_without_agents_md_is_refused_and_names_the_path(conn, tmp_path):
    """State 2c: a missing AGENTS.md parks the card and names the file."""
    calls, spawn = _spy()
    repo = _repo(tmp_path, agents_md=None)
    tid = _create(conn, workspace_kind="dir", workspace_path=str(repo))

    result = kbd.dispatch_once(conn, spawn_fn=spawn)

    assert result.spawned == []
    assert result.contract_blocked == [tid]
    assert calls == []
    assert kb.get_task(conn, tid).status == "blocked"
    comment = _comments(conn, tid)[0]
    assert str(repo / "AGENTS.md") in comment
    assert "has no AGENTS.md" in comment
    assert _block_payload(conn, tid)["failures"][0]["kind"] == "repo"


def test_empty_agents_md_is_refused(conn, tmp_path):
    """State 2c: an empty contract file is not a contract."""
    _calls, spawn = _spy()
    repo = _repo(tmp_path, agents_md="  \n")
    tid = _create(conn, workspace_kind="dir", workspace_path=str(repo))
    result = kbd.dispatch_once(conn, spawn_fn=spawn)
    assert result.contract_blocked == [tid]
    assert "is empty" in _comments(conn, tid)[0]


@pytest.mark.platforms("posix")
@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permission bits")
def test_unreadable_agents_md_is_refused(conn, tmp_path):
    """State 2c: an unreadable AGENTS.md is refused, not assumed."""
    _calls, spawn = _spy()
    repo = _repo(tmp_path)
    (repo / "AGENTS.md").chmod(0)
    try:
        tid = _create(conn, workspace_kind="dir", workspace_path=str(repo))
        result = kbd.dispatch_once(conn, spawn_fn=spawn)
        assert result.contract_blocked == [tid]
        assert "not readable" in _comments(conn, tid)[0]
    finally:
        (repo / "AGENTS.md").chmod(0o600)


def test_dir_outside_a_git_repo_is_skipped_by_rule(conn, tmp_path):
    """State 2a: no git repo means no repo contract to check (same rule as scratch)."""
    calls, spawn = _spy()
    plain = tmp_path / "not-a-repo"
    plain.mkdir()
    tid = _create(conn, workspace_kind="dir", workspace_path=str(plain))
    result = kbd.dispatch_once(conn, spawn_fn=spawn)
    assert [task_id for task_id, _assignee, _ws in result.spawned] == [tid]
    assert [task_id for task_id, _workspace in calls] == [tid]
    assert result.contract_blocked == []


def test_new_subdirectory_of_a_repo_is_checked_at_the_repo_root(conn, tmp_path):
    """A dir workspace that does not exist yet resolves its git toplevel."""
    _calls, spawn = _spy()
    repo = _repo(tmp_path, agents_md=None)
    tid = _create(conn, workspace_kind="dir", workspace_path=str(repo / "new" / "subdir"))
    result = kbd.dispatch_once(conn, spawn_fn=spawn)
    assert result.contract_blocked == [tid]
    assert str(repo / "AGENTS.md") in _comments(conn, tid)[0]


def test_hermes_md_is_accepted_when_agents_md_is_absent(conn, tmp_path):
    """State 2d: .hermes.md masks AGENTS.md in Hermes's context-file priority."""
    calls, spawn = _spy()
    repo = _repo(tmp_path, agents_md=None, hermes_md=True)
    tid = _create(conn, workspace_kind="dir", workspace_path=str(repo))
    result = kbd.dispatch_once(conn, spawn_fn=spawn)
    assert [task_id for task_id, _assignee, _ws in result.spawned] == [tid]
    assert [task_id for task_id, _workspace in calls] == [tid]
    assert result.contract_blocked == []


def test_agents_md_wins_over_hermes_md_when_present(conn, tmp_path):
    """State 2d: a present-but-empty AGENTS.md is still the contract and is refused."""
    _calls, spawn = _spy()
    repo = _repo(tmp_path, agents_md="", hermes_md=True)
    tid = _create(conn, workspace_kind="dir", workspace_path=str(repo))
    result = kbd.dispatch_once(conn, spawn_fn=spawn)
    assert result.contract_blocked == [tid]
    assert "is empty" in _comments(conn, tid)[0]


def test_worktree_target_checks_the_repo_that_will_hold_it(conn, tmp_path):
    """A worktree card resolves the repo above its not-yet-created worktree path."""
    _calls, spawn = _spy()
    repo = _repo(tmp_path, agents_md=None)
    tid = _create(
        conn, workspace_kind="worktree",
        workspace_path=str(repo / ".worktrees" / "t_card"),
    )
    result = kbd.dispatch_once(conn, spawn_fn=spawn)
    assert result.contract_blocked == [tid]
    assert str(repo / "AGENTS.md") in _comments(conn, tid)[0]


def test_worktree_repo_with_agents_md_dispatches(conn, tmp_path):
    """State 2b for a worktree: the repo that holds the worktree carries the contract."""
    calls, spawn = _spy()
    repo = _repo(tmp_path)
    tid = _create(
        conn, workspace_kind="worktree",
        workspace_path=str(repo / ".worktrees" / "t_card"),
    )
    result = kbd.dispatch_once(conn, spawn_fn=spawn)
    assert [task_id for task_id, _assignee, _ws in result.spawned] == [tid]
    assert [task_id for task_id, _workspace in calls] == [tid]
    assert result.contract_blocked == []


def test_worktree_with_no_resolvable_repo_fails_closed(conn):
    """A worktree card with neither a path nor a board default workdir is refused."""
    _calls, spawn = _spy()
    tid = _create(conn, workspace_kind="worktree")
    result = kbd.dispatch_once(conn, spawn_fn=spawn)
    assert result.contract_blocked == [tid]
    assert "default_workdir" in _comments(conn, tid)[0]


# ---------------------------------------------------------------------------
# 3. Combined states, idempotence, dry run, remedy
# ---------------------------------------------------------------------------

def test_both_failures_are_reported_in_one_block(conn, tmp_path):
    """State 3: one comment names both failures; one block; no run; no retry."""
    calls, spawn = _spy()
    repo = _repo(tmp_path, agents_md=None)
    tid = _create(
        conn, body=_block("live-data: prod Postgres orders table"),
        workspace_kind="dir", workspace_path=str(repo),
    )

    result = kbd.dispatch_once(conn, spawn_fn=spawn)

    assert result.contract_blocked == [tid]
    assert calls == []
    comments = _comments(conn, tid)
    assert len(comments) == 1
    comment_sections = comments[0].count("\n- [")
    assert comment_sections == 2
    assert "no rollback line" in comments[0]
    assert str(repo / "AGENTS.md") in comments[0]
    payload = _block_payload(conn, tid)
    assert [failure["kind"] for failure in payload["failures"]] == ["rollback", "repo"]
    assert _run_count(conn, tid) == 0
    assert kb.get_task(conn, tid).consecutive_failures == 0


def test_a_parked_card_is_not_rechecked_or_recommented_each_tick(conn):
    """A blocked card leaves the ready lane: another tick adds no comment, no spawn."""
    calls, spawn = _spy()
    tid = _create(conn, body=_block("live-data: prod Postgres orders table"))
    kbd.dispatch_once(conn, spawn_fn=spawn)
    second = kbd.dispatch_once(conn, spawn_fn=spawn)
    assert second.spawned == []
    assert second.contract_blocked == []
    assert calls == []
    assert len(_comments(conn, tid)) == 1


def test_dry_run_reports_the_refusal_without_writing(conn):
    """A dry run tells the truth about a would-be refusal and writes nothing."""
    tid = _create(conn, title="bad", body=_block("live-data: prod Postgres orders table"))
    good = _create(conn, title="good", body="plain")

    result = kbd.dispatch_once(conn, dry_run=True)

    assert [task_id for task_id, _assignee, _ws in result.spawned] == [good]
    assert result.contract_blocked == [tid]
    assert kb.get_task(conn, tid).status == "ready"
    assert _comments(conn, tid) == []


def test_a_fixed_card_dispatches_after_unblock(conn):
    """The comment's remedy works: add the rollback line, unblock, dispatch."""
    calls, spawn = _spy()
    tid = _create(conn, body=_block("live-data: prod Postgres orders table"))
    assert kbd.dispatch_once(conn, spawn_fn=spawn).contract_blocked == [tid]

    assert kb.edit_task(
        conn, tid,
        body=_block(
            "live-data: prod Postgres orders table",
            "Rollback: pg_restore -d orders /backups/orders-2026-11-26.dump",
        ),
    )
    assert kb.unblock_task(conn, tid)
    result = kbd.dispatch_once(conn, spawn_fn=spawn)
    assert [task_id for task_id, _assignee, _ws in result.spawned] == [tid]
    assert [task_id for task_id, _workspace in calls] == [tid]
    assert result.contract_blocked == []


def test_refusal_text_lists_every_failure_and_the_remedy():
    """The comment is the operator's whole instruction set."""
    failures = [
        kdc.ContractFailure("rollback", "prod db", "no rollback line"),
        kdc.ContractFailure("repo", "/repo", "no AGENTS.md"),
    ]
    text = kdc.refusal_text("t_x", failures)
    assert "- [rollback] prod db: no rollback line" in text
    assert "- [repo] /repo: no AGENTS.md" in text
    assert "`hermes kanban unblock t_x`" in text


def test_cli_dispatch_surfaces_contract_blocked(kanban_home, capsys):
    """`hermes kanban dispatch` (JSON and text) names the refused cards."""
    import argparse
    import json

    from hermes_cli import kanban_ops

    with kbc.connect_closing() as conn:
        tid = _create(conn, body=_block("live-data: prod Postgres orders table"))
    args = argparse.Namespace(dry_run=True, max=None, failure_limit=2, json=True)

    assert kanban_ops._cmd_dispatch(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["contract_blocked"] == [tid]

    args.json = False
    assert kanban_ops._cmd_dispatch(args) == 0
    assert f"Contract-blocked (no worker, no retry): {tid}" in capsys.readouterr().out
