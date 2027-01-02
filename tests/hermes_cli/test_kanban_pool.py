"""A board's pool in the dispatcher: free agents take open cards, a dead one's card goes back with a
handoff, and a card whose runs change nothing stops."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_boards as kbb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_self_claim as sc

BOARD = "team"


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for name in ("alice", "bob"):
        (home / "profiles" / name).mkdir(parents=True)
        (home / "profiles" / name / "config.yaml").write_text("{}\n")
    kbb.create_board(BOARD)
    for name in ("alice", "bob"):
        sc.set_pool_member(BOARD, name)
    with kbc.connect_closing(board=BOARD) as conn:
        yield conn


@pytest.fixture
def workers():
    """``spawn_fn`` starting real processes; ``.procs`` maps task id -> its newest worker."""
    class Workers:
        procs: dict = {}

        def __call__(self, task, workspace, board=None):
            self.procs[task.id] = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
            return self.procs[task.id].pid

        def kill(self, task_id):
            self.procs[task_id].kill()
            self.procs[task_id].wait(timeout=10)

    started = Workers()
    started.procs = {}
    yield started
    for proc in started.procs.values():
        proc.kill()
        proc.wait(timeout=10)


def tick(conn, workers, **kwargs):
    return kbd.dispatch_once(conn, spawn_fn=workers, board=BOARD, **kwargs)


def who(result):
    return {task_id: name for task_id, name, _ws in result.spawned}


def payload(conn, task_id, kind):
    row = conn.execute("SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id DESC LIMIT 1",
                       (task_id, kind)).fetchone()
    return json.loads(row["payload"]) if row and row["payload"] else None


def test_free_agents_take_open_cards_in_order_and_the_rest_wait(board, workers):
    low = kb.create_task(board, title="low", board=BOARD)
    high = kb.create_task(board, title="high", priority=5, board=BOARD)
    after = kb.create_task(board, title="after high", priority=9, parents=[high], board=BOARD)
    mid = kb.create_task(board, title="mid", priority=1, board=BOARD)

    first = tick(board, workers)
    assert list(who(first)) == [high, mid] and set(who(first).values()) == {"alice", "bob"}
    assert first.pool_waiting == [low] and kb.get_task(board, low).assignee is None

    kb.complete_task(board, high, summary="done", force=True)
    second = tick(board, workers)
    assert who(second) == {after: who(first)[high]}, "the freed agent takes the released, higher-priority card"


def test_board_without_a_pool_still_skips_unassigned_cards(board, workers):
    for name in ("alice", "bob"):
        sc.remove_pool_member(BOARD, name)
    card = kb.create_task(board, title="nobody", board=BOARD)
    result = tick(board, workers)
    assert result.skipped_unassigned == [card] and not result.spawned and not result.pool_waiting


def test_dead_workers_card_returns_with_what_it_left(board, workers, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    def git(*args):
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                       check=True, capture_output=True, stdin=subprocess.DEVNULL)
    git("init", "-b", "work")
    card = kb.create_task(board, title="port parser", workspace_kind="dir", workspace_path=str(repo), board=BOARD)
    first = who(tick(board, workers))[card]
    git("commit", "--allow-empty", "-m", "half of the parser")
    (repo / "parser.py").write_text("x = 1\n")
    kbd.heartbeat_worker(board, card, note="lexer ported, tests next")

    assert not tick(board, workers).spawned, "a live worker keeps its card however long it takes"
    workers.kill(card)
    second = who(tick(board, workers))[card]

    assert second != first, "another free agent goes first after a failure"
    context = kb.build_worker_context(board, card)
    section = context.split("## Where the last worker stopped")[1].split("##")[0]
    for left in (first, "lexer ported, tests next", "work", "half of the parser", "parser.py"):
        assert left in section


def test_runs_that_change_nothing_stop_the_card_and_say_so(board, workers):
    idle = kb.create_task(board, title="never does anything", board=BOARD)
    for _ in range(3):
        assert idle in who(tick(board, workers, failure_limit=50))
        workers.kill(idle)
    stopped = tick(board, workers, failure_limit=50)
    task = kb.get_task(board, idle)
    assert stopped.auto_blocked == [idle] and task.status == "blocked"
    assert "3 runs in a row that changed nothing" in task.last_failure_error
    assert not tick(board, workers, failure_limit=50).spawned

    # A person's unblock is a fresh start, and a run that leaves a note is not an idle one.
    assert kb.unblock_task(board, idle)
    for _ in range(4):
        assert idle in who(tick(board, workers, failure_limit=50))
        kb.add_comment(board, idle, "worker", "found the cause")
        workers.kill(idle)
    assert idle in who(tick(board, workers, failure_limit=50))


def _end_run(conn, task_id, outcome, metadata):
    """Book the card's current run the way the dispatcher's dead-worker sweep does."""
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status = 'ready', claim_lock = NULL, claim_expires = NULL, "
                     "worker_pid = NULL, worker_started_at = NULL WHERE id = ?", (task_id,))
        kb._end_run(conn, task_id, outcome=outcome, error="usage limit", metadata=metadata)


def test_agent_out_of_quota_does_not_run_through_the_board(board, workers):
    sc.remove_pool_member(BOARD, "bob")
    cards = [kb.create_task(board, title=f"c{i}", priority=-i, board=BOARD) for i in range(3)]
    assert who(tick(board, workers)) == {cards[0]: "alice"}
    workers.kill(cards[0])
    _end_run(board, cards[0], "rate_limited", {"failure_reason": "rate_limit"})
    held = tick(board, workers)
    assert not held.spawned and held.pool_waiting == cards
    sc.set_pool_member(BOARD, "bob")
    assert who(tick(board, workers)) == {cards[0]: "bob"}


def test_agent_with_a_rejected_login_is_passed_over_until_its_card_is_unblocked(board, workers):
    sc.remove_pool_member(BOARD, "bob")
    broken, waiting = (kb.create_task(board, title=t, priority=p, board=BOARD) for t, p in (("a", 1), ("b", 0)))
    assert who(tick(board, workers)) == {broken: "alice"}
    workers.kill(broken)
    _end_run(board, broken, "crashed", {"terminal_provider": True})
    kb._record_task_failure(board, broken, "login rejected", outcome="crashed", force_trip=True)
    held = tick(board, workers)
    assert not held.spawned and held.pool_waiting == [waiting]
    assert kb.unblock_task(board, broken)
    assert who(tick(board, workers)) == {broken: "alice"}


def test_slots_bound_one_agent_for_both_ways_of_taking(board, workers):
    sc.remove_pool_member(BOARD, "bob")
    sc.set_pool_member(BOARD, "alice", slots=2)
    for i in range(3):
        kb.create_task(board, title=f"c{i}", board=BOARD)
    assert len(tick(board, workers).spawned) == 2
    assert sc.claim_next(board, "alice", board=BOARD).reason == "no_free_slot"


def test_renamed_agent_keeps_its_place_in_the_pool(board):
    sc.set_pool_member(BOARD, "alice", slots=3)
    kbb.retarget_project_owner("alice", "anna")
    assert sc.read_pool(BOARD)["anna"]["slots"] == 3 and "alice" not in sc.read_pool(BOARD)


def test_agent_can_leave_a_card_open_only_where_a_pool_takes_it(board, monkeypatch):
    from tools import kanban_tools
    monkeypatch.setenv("HERMES_KANBAN_BOARD", BOARD)
    made = json.loads(kanban_tools._handle_create({"title": "open", "board": BOARD}))
    assert kb.get_task(board, made["task_id"]).assignee is None
    kbb.create_board("plain")
    assert "assignee is required" in kanban_tools._handle_create({"title": "open", "board": "plain"})


def test_board_view_and_create_say_who_takes_an_open_card(board, monkeypatch):
    """What Desktop, the dashboard and the CLI tell the user has to match what the dispatcher does."""
    sc.set_pool_member(BOARD, "ghost", models=["m-rare"])  # not an agent of this Hermes: it takes nothing
    fits = kb.create_task(board, title="anyone", board=BOARD)
    pinned = kb.create_task(board, title="pinned", model_override="m-rare", board=BOARD)
    named = kb.create_task(board, title="named", model_override="m-rare", assignee="alice", board=BOARD)
    view = sc.pool_view(BOARD, kb.list_tasks(board))
    assert view == {"members": ["alice", "bob"], "no_fit": [pinned]}
    assert {fits, pinned, named} == {t.id for t in kb.list_tasks(board)}
    kbb.create_board("plain")
    assert sc.pool_view("plain", []) is None

    from hermes_cli.kanban import run_slash
    monkeypatch.setenv("HERMES_KANBAN_BOARD", BOARD)
    assert "first free agent of this board's pool: alice, bob" in run_slash("create open")
    assert "No agent in this board's pool fits this card" in run_slash("create odd --model m-rare")
