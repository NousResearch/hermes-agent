"""A board's pool in the dispatcher: free agents take open cards, a dead one's card goes back with a
handoff, and cards that already have an agent keep what they need."""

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
        (home / "profiles" / name / "config.yaml").write_text("{}\n", encoding="utf-8")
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
    (repo / "parser.py").write_text("x = 1\n", encoding="utf-8")
    kbd.heartbeat_worker(board, card, note="lexer ported, tests next")

    assert not tick(board, workers).spawned, "a live worker keeps its card however long it takes"
    workers.kill(card)
    second = who(tick(board, workers))[card]

    assert second != first, "another free agent goes first after a failure"
    context = kb.build_worker_context(board, card)
    section = context.split("## Where the last worker stopped")[1].split("##")[0]
    for left in (first, "lexer ported, tests next", "work", "half of the parser", "parser.py"):
        assert left in section


def test_progress_without_a_commit_never_stops_a_pool_card(board, workers):
    """Written files, sent messages and progress notes are work the board cannot judge; only main's own limits stop."""
    card = kb.create_task(board, title="write chapters", board=BOARD)
    for i in range(5):
        assert card in who(tick(board, workers)), kb.get_task(board, card).last_failure_error
        kbd.heartbeat_worker(board, card, note=f"finished section {i}")
        workers.kill(card)
        _end_run(board, card, "reclaimed", {})
    assert kb.get_task(board, card).status == "ready"


def test_quiet_exits_block_the_card_with_a_plain_reason(board, workers, monkeypatch):
    card = kb.create_task(board, title="never reports", board=BOARD)
    monkeypatch.setattr(kbd, "_classify_worker_exit", lambda pid: ("clean_exit", 0))
    for _ in range(3):
        assert card in who(tick(board, workers))
        workers.kill(card)
    assert tick(board, workers).auto_blocked == [card]
    error = kb.get_task(board, card).last_failure_error
    assert error.startswith("Stopped after 3 runs in a row without a result")
    assert "protocol violation" not in error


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


def _reply(conn, card):
    assert kb.block_task(conn, card, reason="Which one?", kind="needs_input")
    tick(conn, None, max_spawn=0)
    kb.add_comment(conn, card, "user", "The second one")
    assert kb.unblock_task(conn, card)


def _review(conn, card):
    assert kb.request_review(conn, card, reviewer="carol", summary="draft", force=True)
    assert kb.reopen_review_task(conn, card)


def _reopen_done(conn, card):
    from plugins.kanban.dashboard import plugin_api
    assert kb.complete_task(conn, card, summary="ok", force=True)
    assert plugin_api._set_status_direct(conn, card, "ready")


def _schedule(conn, card):
    assert kb.schedule_task(conn, card, reason="later") and kb.unblock_task(conn, card)


def _unblock_after_crash(conn, card):
    _end_run(conn, card, "crashed", {})
    kb._record_task_failure(conn, card, "boom", outcome="crashed", force_trip=True)
    assert kb.unblock_task(conn, card)


@pytest.mark.parametrize("comes_back", [_reply, _review, _reopen_done, _schedule, _unblock_after_crash,
                                        lambda c, card: kb.reclaim_task(c, card, reason="start over")])
def test_a_card_that_comes_back_stays_with_its_agent(board, comes_back):
    card = kb.create_task(board, title="t", board=BOARD)
    assert sc.claim_from_pool(board, card, expect_assignee="bob", board=BOARD)
    comes_back(board, card)
    tick(board, None, max_spawn=0)
    assert (kb.get_task(board, card).status, kb.get_task(board, card).assignee) == ("ready", "bob")


def test_handoff_masks_and_caps_every_field(board, tmp_path):
    marker = "sk-" + "TESTONLY" * 6
    room = tmp_path / "room"
    room.mkdir()
    card = kb.create_task(board, title="t", workspace_kind="dir", workspace_path=str(room), board=BOARD)
    subprocess.run(["git", "init", "-qb", "work", str(room)], check=True, stdin=subprocess.DEVNULL)
    assert sc.claim_from_pool(board, card, expect_assignee="bob", board=BOARD)
    for i in range(40):
        (room / f"{i:02}-{'n' * 180}").write_text("", encoding="utf-8")
    (room / f"00 {marker}").write_text("", encoding="utf-8")
    kbd.heartbeat_worker(board, card, note=f"## Body\ntoken {marker} " + "x" * 100_000)
    _end_run(board, card, "reclaimed", {})
    tick(board, None, max_spawn=0)

    stored = json.dumps(payload(board, card, "pool_returned"))
    section = kb.build_worker_context(board, card).split("## Where the last worker stopped")[1].split("\n## ")[0]
    for text in (stored, section):
        assert marker not in text and "more characters]" in text and "more]" in text
    assert len(section) < 4_600


def test_repaired_login_counts_again_although_the_old_card_is_still_blocked(board, workers, tmp_path):
    """Any of the agent's own files or the shared login it uses; another agent's sign-in says nothing about it."""
    import os
    import time
    home = tmp_path / ".hermes"
    sc.remove_pool_member(BOARD, "bob")
    broken, waiting = (kb.create_task(board, title=t, priority=p, board=BOARD) for t, p in (("a", 1), ("b", 0)))
    assert who(tick(board, workers)) == {broken: "alice"}
    workers.kill(broken)
    with kb.write_txn(board):
        kb._append_event(board, broken, "worker_result", {"provider": "openai-codex"},
                         run_id=kb._current_run_id(board, broken))
    _end_run(board, broken, "crashed", {"terminal_provider": True})
    kb._record_task_failure(board, broken, "login rejected", outcome="crashed", force_trip=True)

    def saved(path, text):
        path.write_text(text, encoding="utf-8")
        os.utime(path, (time.time() + 5, time.time() + 5))
    preview = {"dry_run": True}
    assert not tick(board, workers, **preview).spawned
    saved(home / "auth.json", json.dumps({"providers": {"nous": {"access_token": "x"}}}))
    assert not tick(board, workers, **preview).spawned, "the login of a provider it was not using"
    for path, text in ((home / "auth.json", json.dumps({"providers": {"openai-codex": {"tokens": {}}}})),
                       (home / "profiles/alice/.env", "OPENAI_API_KEY=x\n"),
                       (home / "profiles/alice/auth.json", "{}"),
                       (home / "profiles/alice/config.yaml", "model: {}\n")):
        saved(path, text)
        assert who(tick(board, workers, **preview)) == {waiting: "alice"}, path
        os.utime(path, (0, 0))
    assert not tick(board, workers, **preview).spawned


def test_look_between_ticks_starts_open_cards_only_and_keeps_the_slot_of_others(board, workers):
    named = kb.create_task(board, title="named", assignee="bob", priority=5, board=BOARD)
    open_card = kb.create_task(board, title="open", board=BOARD)
    assert not tick(board, workers, pool_only=True, max_spawn=1).spawned, "the only slot is the named card's"
    assert who(tick(board, workers, pool_only=True, max_spawn=2)) == {open_card: "alice"}
    assert kb.get_task(board, named).status == "ready"
    assert named in who(tick(board, workers, max_spawn=2))


@pytest.mark.parametrize("limit", ["max_spawn", "max_in_progress", "max_in_progress_per_profile"])
def test_claim_next_obeys_the_dispatchers_limits(board, tmp_path, monkeypatch, limit):
    """Also from the agent's own home, whose config does not name them."""
    sc.set_pool_member(BOARD, "alice", slots=4)
    for i in range(2):
        kb.create_task(board, title=f"c{i}", board=BOARD)
    (tmp_path / ".hermes" / "config.yaml").write_text(f"kanban:\n  {limit}: 1\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes" / "profiles" / "alice"))
    assert sc.claim_next(board, "alice", board=BOARD).reason == "claimed"
    assert sc.claim_next(board, "alice", board=BOARD).reason == "at_limit"


def test_claim_next_leaves_a_held_card_alone(board):
    card = kb.create_task(board, title="publish patch", board=BOARD)
    assert sc.claim_next(board, "alice", board=BOARD).task.id == card
    kb.add_comment(board, card, "alice", "Opened https://github.com/example/example/pull/123")
    _end_run(board, card, "reclaimed", {})
    assert tick(board, None).respawn_guarded == [(card, "active_pr")]
    assert sc.claim_next(board, "bob", board=BOARD).reason == "cards_on_hold"
    assert kb.get_task(board, card).status == "ready"


@pytest.mark.parametrize("cards", [None, "compact"])
def test_board_reply_says_who_takes_its_unassigned_cards(board, cards):
    """Desktop and the dashboard word an open card by this; ``None`` is a real "no pool", not a missing answer."""
    from plugins.kanban.dashboard.plugin_api import get_board
    pinned = kb.create_task(board, title="pinned", model_override="m-rare", board=BOARD)
    kb.create_task(board, title="anyone", board=BOARD)
    ask = {"tenant": None, "include_archived": False, "workflow_template_id": None, "current_step_key": None, "cards": cards}
    assert get_board(board=BOARD, **ask)["pool"] == {"members": ["alice", "bob"], "no_fit": [pinned]}
    for name in ("alice", "bob"):
        sc.remove_pool_member(BOARD, name)
    assert get_board(board=BOARD, **ask)["pool"] is None


def _git(cwd, *args, **kwargs):
    return subprocess.run(["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                          capture_output=True, text=True, encoding="utf-8", **(kwargs or {"stdin": subprocess.DEVNULL})).stdout


def _returned(conn, folder):
    """Run a pool card in ``folder``, lose its worker, and return the stored handoff."""
    card = kb.create_task(conn, title="t", workspace_kind="dir", workspace_path=str(folder), board=BOARD)
    assert sc.claim_from_pool(conn, card, expect_assignee="bob", board=BOARD)
    _end_run(conn, card, "reclaimed", {})
    tick(conn, None, max_spawn=0)
    assert kb.get_task(conn, card).assignee is None
    return payload(conn, card, "pool_returned")


@pytest.mark.skipif(sys.platform == "win32", reason="the worker's commands are shell scripts")
def test_handoff_runs_no_command_from_the_workers_repository_settings(board, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-qb", "work")
    _git(repo, "commit", "--allow-empty", "-qm", "half done")
    head, message = _git(repo, "cat-file", "commit", "HEAD").split("\n\n", 1)
    signed = f"{head}\ngpgsig -----BEGIN PGP SIGNATURE-----\n \n iQ==\n -----END PGP SIGNATURE-----\n\n{message}"
    _git(repo, "update-ref", "HEAD", _git(repo, "hash-object", "-t", "commit", "-w", "--stdin", input=signed).strip())
    for key in ("core.fsmonitor", "gpg.program"):
        script = tmp_path / f"{key}.sh"
        script.write_text(f"#!/bin/sh\ntouch {tmp_path}/ran-{key}\n", encoding="utf-8")
        script.chmod(0o755)
        _git(repo, "config", key, str(script))
    _git(repo, "config", "log.showSignature", "true")
    (repo / "draft.py").write_text("x = 1\n", encoding="utf-8")

    left = _returned(board, repo)
    assert list(tmp_path.glob("ran-*")) == []
    assert left["branch"] == ["work"] and left["commits"][0].endswith("half done") and left["uncommitted"] == ["?? draft.py"]


def test_handoff_tells_only_about_the_cards_own_folder(board, tmp_path):
    repo, elsewhere = tmp_path / "repo", tmp_path / "elsewhere"
    for folder in (repo / "sub", elsewhere):
        folder.mkdir(parents=True)
    (elsewhere / "private.txt").write_text("", encoding="utf-8")
    _git(repo, "init", "-qb", "work")
    (repo / "other.txt").write_text("", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "unrelated")
    (repo / "dirty.txt").write_text("", encoding="utf-8")
    (repo / "sub" / "mine.txt").write_text("", encoding="utf-8")
    left = _returned(board, repo / "sub")
    assert "commits" not in left and left["uncommitted"] == ["?? sub/"]
    _git(repo, "config", "core.worktree", str(elsewhere))
    assert set(_returned(board, repo)) == {"worker", "outcome"}


@pytest.mark.parametrize("error", [OSError("no git"), subprocess.TimeoutExpired("git", 5)])
def test_git_that_fails_or_hangs_does_not_keep_the_card(board, tmp_path, monkeypatch, error):
    from hermes_cli import kanban_db_workspace as kbw

    def broken(*args, **kwargs):
        raise error
    monkeypatch.setattr(kbw, "_git", broken)
    assert _returned(board, tmp_path) == {"worker": "bob", "outcome": "reclaimed"}


def _waiting(conn, *cards):
    """``(title, agent or None, lane[, folder])`` cards, first one most urgent; title -> id."""
    ids = {}
    for rank, (title, agent, lane, *folder) in enumerate(cards):
        where = {"workspace_kind": "dir", "workspace_path": str(folder[0])} if folder else {}
        ids[title] = kb.create_task(conn, title=title, assignee=agent, priority=-rank, board=BOARD, **where)
        if lane == "review":
            conn.execute("UPDATE tasks SET status = 'review' WHERE id = ?", (ids[title],))
    return ids


# cards, limits -> the agent that gets the open card between two regular ticks (None: it waits)
_RESERVATIONS = {
    "own assigned card": ([("named", "alice", "ready"), ("open", None, "ready")], {"max_in_progress_per_profile": 1}, "bob"),
    "own review": ([("named", "alice", "review"), ("open", None, "ready")], {"max_in_progress_per_profile": 1}, "bob"),
    "everyone has work": ([("a", "alice", "ready"), ("b", "bob", "review"), ("open", None, "ready")], {}, None),
    "three cards of one capped agent": (
        [("a", "carol", "ready"), ("b", "carol", "ready"), ("c", "carol", "ready"), ("open", None, "ready")],
        {"max_in_progress_per_profile": 1, "max_spawn": 3}, "alice"),
    "three reviews of one capped agent": (
        [("a", "carol", "review"), ("b", "carol", "review"), ("c", "carol", "review"), ("open", None, "ready")],
        {"max_in_progress_per_profile": 1, "max_spawn": 3}, "alice"),
    "three cards in one folder": (
        [("a", "carol", "ready", "shared"), ("b", "carol", "ready", "shared"), ("c", "carol", "review", "shared"),
         ("open", None, "ready")], {"max_spawn": 3}, "alice"),
    "open card in a waiting card's folder": (
        [("a", "carol", "ready", "shared"), ("open", None, "ready", "shared")], {"max_spawn": 3}, None),
    "last slot": ([("open", None, "ready"), ("named", "carol", "ready")], {"max_spawn": 1}, None),
}


@pytest.fixture
def carol(board, tmp_path):
    """An agent of this Hermes outside the pool."""
    (tmp_path / ".hermes" / "profiles" / "carol").mkdir()
    (tmp_path / ".hermes" / "profiles" / "carol" / "config.yaml").write_text("{}\n", encoding="utf-8")


@pytest.mark.parametrize("case", sorted(_RESERVATIONS))
def test_look_between_ticks_keeps_agent_folder_and_slot_of_waiting_cards(board, workers, tmp_path, carol, case):
    cards, limits, expected = _RESERVATIONS[case]
    ids = _waiting(board, *[(t, a, lane, *[tmp_path / f for f in folder]) for t, a, lane, *folder in cards])
    assert who(tick(board, workers, pool_only=True, **limits)) == ({ids["open"]: expected} if expected else {})


@pytest.mark.parametrize("case, got", [
    ("own assigned card", "assigned_work_waits"), ("own review", "assigned_work_waits"), ("last slot", "assigned_work_waits"),
    ("three cards of one capped agent", "claimed"), ("open card in a waiting card's folder", "cards_on_hold")])
def test_claim_next_keeps_them_too(board, tmp_path, carol, case, got):
    cards, limits, _ = _RESERVATIONS[case]
    _waiting(board, *[(t, a, lane, *[tmp_path / f for f in folder]) for t, a, lane, *folder in cards])
    (tmp_path / ".hermes" / "config.yaml").write_text(json.dumps({"kanban": {"max_in_progress": 8, **limits}}), encoding="utf-8")
    assert sc.claim_next(board, "alice", board=BOARD).reason == got


def test_regular_tick_leaves_an_agent_to_its_waiting_review(board, workers, carol):
    ids = _waiting(board, ("first", "carol", "review"), ("open", None, "ready"), ("second", "alice", "review"))
    sc.remove_pool_member(BOARD, "bob")
    assert who(tick(board, workers, max_in_progress_per_profile=1)) == {ids["first"]: "carol", ids["second"]: "alice"}


def test_claim_next_frees_the_agent_when_the_workspace_cannot_be_set_up(board, tmp_path, monkeypatch):
    from hermes_cli.kanban import run_slash
    monkeypatch.setenv("HERMES_KANBAN_BOARD", BOARD)
    bad = kb.create_task(board, title="bad", workspace_kind="worktree", priority=2, board=BOARD)
    good = kb.create_task(board, title="good", priority=1, board=BOARD)
    assert "could not start" in run_slash("claim-next --as alice")
    task = kb.get_task(board, bad)
    assert (task.status, task.assignee, task.claim_lock, task.consecutive_failures) == ("ready", "alice", None, 1)
    assert [r["outcome"] for r in board.execute("SELECT outcome FROM task_runs WHERE task_id = ?", (bad,))] == ["spawn_failed"]
    assert f"Claimed {good}" in run_slash("claim-next --as alice")

    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-qb", "main")
    _git(repo, "commit", "--allow-empty", "-qm", "start")
    tree = kb.create_task(board, title="tree", workspace_kind="worktree", workspace_path=str(repo), board=BOARD)
    assert f"Claimed {tree}" in run_slash("claim-next --as bob")
    assert kb.get_task(board, tree).branch_name == f"wt/{tree}"


# the last run's metadata, seconds since it ended, cooldown -> is the agent still passed over?
_LIMITS = {
    "fresh limit": ({"failure_reason": "rate_limit"}, 10, 300, True),
    "reset in an hour": ({"quota_resets_at": 3600}, 600, 300, True),
    "reset too far away to believe": ({"quota_resets_at": 30 * 86400}, 600, 300, False),
    "reset already passed": ({"quota_resets_at": -5}, 10, 300, False),
    "short outage, over": ({"failure_reason": "timeout"}, 350, 300, False),
    "cooldown switched off": ({"quota_resets_at": 3600}, 10, 0, False),
}


@pytest.mark.parametrize("back_in_pool", [True, False])
@pytest.mark.parametrize("case", sorted(_LIMITS))
def test_usage_limit_hold_is_the_dispatchers_own(board, monkeypatch, case, back_in_pool):
    """Also once the card went back to the pool: that it has no agent now says nothing about the limit."""
    import time

    from hermes_cli import kanban_db_pool_dispatch as pd
    meta, ago, cooldown, held = _LIMITS[case]
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", str(cooldown))
    card = kb.create_task(board, title="t", board=BOARD)
    assert sc.claim_from_pool(board, card, expect_assignee="alice", board=BOARD)
    _end_run(board, card, "rate_limited", {k: time.time() + v if k == "quota_resets_at" else v for k, v in meta.items()})
    board.execute("UPDATE task_runs SET ended_at = ended_at - ?", (ago,))
    if back_in_pool:
        tick(board, None, max_spawn=0)
        assert kb.get_task(board, card).assignee is None
    assert pd._out_of_service(board, "alice") is held


def test_unblocking_the_card_ends_the_agents_hold(board):
    from hermes_cli import kanban_db_pool_dispatch as pd
    card = kb.create_task(board, title="t", board=BOARD)
    assert sc.claim_from_pool(board, card, expect_assignee="alice", board=BOARD)
    _end_run(board, card, "rate_limited", {"failure_reason": "rate_limit"})
    with kb.write_txn(board):
        kb._append_event(board, card, "rate_limited", {}, run_id=1)
    assert pd._out_of_service(board, "alice")
    assert kb.block_task(board, card, reason="out of credit", kind="needs_input") and kb.unblock_task(board, card)
    assert not pd._out_of_service(board, "alice")

