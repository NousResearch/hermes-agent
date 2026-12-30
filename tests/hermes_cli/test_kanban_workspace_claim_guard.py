"""Two cards never work in one directory at the same time, and nothing else waits (#128259, #103303)."""

from __future__ import annotations

import subprocess
import sys
import time

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_diagnostics as kd
from hermes_cli.kanban_db_graph import decompose_triage_task


@pytest.fixture
def conn(tmp_path, monkeypatch, all_assignees_spawnable):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    kb.init_db()
    with kbc.connect() as c:
        yield c


@pytest.fixture
def workers():
    """``spawn_fn`` starting one real idle process per card, keyed by task id."""
    procs: dict[str, subprocess.Popen] = {}

    def spawn(task, workspace, board=None):
        procs[task.id] = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
        return procs[task.id].pid

    spawn.procs = procs
    yield spawn
    for proc in procs.values():
        proc.kill()
        proc.wait()


def _spawned(conn, workers) -> list[str]:
    return [tid for tid, *_ in kbd.dispatch_once(conn, spawn_fn=workers).spawned]


def _card(conn, path) -> str:
    return kb.create_task(conn, title="card", assignee="coder", workspace_kind="dir", workspace_path=str(path))


def test_cards_sharing_a_directory_take_turns_and_a_crash_frees_it(conn, workers, tmp_path):
    first, second, elsewhere = _card(conn, tmp_path / "ws"), _card(conn, f"{tmp_path}/ws/"), _card(conn, tmp_path / "b")
    assert _spawned(conn, workers) == [first, elsewhere]
    held = kbd.dispatch_once(conn, spawn_fn=workers)
    assert (held.spawned, held.respawn_guarded) == ([], [(second, "workspace_busy")])
    assert kb.get_task(conn, second).status == "ready"
    refusals = [e.payload for e in kb.list_events(conn, second) if e.kind == "claim_rejected"]
    assert refusals == [{"reason": "workspace_busy", "holder": first}]  # once, not once per tick

    # The crashed card may win the retry, but the directory never stays held by a dead worker.
    workers.procs[first].kill()
    workers.procs[first].wait()
    after_crash = _spawned(conn, workers)
    assert len(after_crash) == 1 and after_crash[0] in (first, second)


def test_decomposed_scratch_children_get_their_own_directories(conn, workers):
    root = kb.create_task(conn, title="idea", triage=True)
    conn.execute("UPDATE tasks SET workspace_path = '/x/workspaces/root' WHERE id = ?", (root,))
    children = decompose_triage_task(
        conn, root, root_assignee="lead", author="d",
        children=[{"title": "A", "assignee": "coder"}, {"title": "B", "assignee": "coder"}])
    assert sorted(_spawned(conn, workers)) == sorted(children)
    assert len({kb.get_task(conn, cid).workspace_path for cid in children}) == 2


def _hold(conn, workers, path) -> tuple[str, str]:
    first, second = _card(conn, path), _card(conn, path)
    assert _spawned(conn, workers) == [first]
    return first, second


def _complete(conn, tid) -> bool:
    return kb.complete_task(conn, tid, summary="done", expected_run_id=kb.get_task(conn, tid).current_run_id)


@pytest.mark.parametrize("end", [
    lambda conn, tid: _complete(conn, tid),
    lambda conn, tid: kb.block_task(conn, tid, reason="question"),
])
def test_a_finished_card_holds_its_directory_until_its_worker_exits(conn, workers, tmp_path, end):
    first, second = _hold(conn, workers, tmp_path / "ws")
    assert end(conn, first)
    assert kbd.dispatch_once(conn, spawn_fn=workers).respawn_guarded == [(second, "workspace_busy")]
    workers.procs[first].kill()
    workers.procs[first].wait()
    assert _spawned(conn, workers) == [second]


def test_a_worker_nobody_can_end_releases_the_directory_after_the_limit(conn, workers, tmp_path, monkeypatch):
    first, second = _hold(conn, workers, tmp_path / "ws")
    _complete(conn, first)
    monkeypatch.setattr(kbd, "_terminate_reclaimed_worker", lambda *a, **k: {"terminated": False})
    conn.execute("UPDATE task_runs SET ended_at = ended_at - ?", (kbd.TERMINAL_WORKER_REAP_GRACE_SECONDS + 5,))
    assert _spawned(conn, workers) == []
    conn.execute("UPDATE task_runs SET ended_at = ended_at - ?", (kbd.TERMINAL_WORKER_REAP_GRACE_SECONDS,))
    assert _spawned(conn, workers) == [second]


def test_waiting_for_a_directory_is_not_reported_as_stuck(conn, workers, tmp_path):
    first, second = _hold(conn, workers, tmp_path / "ws")

    def stranded():
        diags = kd.compute_task_diagnostics(
            kb.get_task(conn, second), [], [], now=int(time.time()) + 7200, graph=kb.task_graph_context(conn, second))
        return [d.kind for d in diags]

    assert not kbd.has_spawnable_ready(conn) and stranded() == []
    workers.procs[first].kill()
    workers.procs[first].wait()
    conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (first,))
    assert kbd.has_spawnable_ready(conn) and stranded() == ["stranded_in_ready"]  # really idle: still reported


def test_a_dry_run_lists_what_the_real_tick_starts(conn, workers, tmp_path):
    _card(conn, tmp_path / "ws")
    _card(conn, tmp_path / "ws")
    _card(conn, tmp_path / "other")
    preview = kbd.dispatch_once(conn, spawn_fn=workers, dry_run=True, max_spawn=2)
    real = kbd.dispatch_once(conn, spawn_fn=workers, max_spawn=2)
    assert len(real.spawned) == 2 and preview.respawn_guarded == real.respawn_guarded
    assert [tid for tid, *_ in preview.spawned] == [tid for tid, *_ in real.spawned]


def test_every_waiting_review_gets_its_directory_before_a_ready_card(conn, workers, tmp_path):
    reviews = [_card(conn, tmp_path / name) for name in ("a", "b", "c")]
    conn.execute("UPDATE tasks SET status = 'review'")
    work = _card(conn, tmp_path / "b")
    assert _spawned(conn, workers) == [reviews[0], reviews[1], reviews[2]]
    assert kb.get_task(conn, work).status == "ready"


def test_a_waiting_review_gets_the_directory_before_more_ready_cards(conn, workers, tmp_path):
    review = _card(conn, tmp_path / "ws")
    conn.execute("UPDATE tasks SET status = 'review' WHERE id = ?", (review,))
    _card(conn, tmp_path / "ws")
    assert _spawned(conn, workers) == [review]


def test_an_unusable_path_fails_its_own_card_only(conn, workers, tmp_path):
    bad, good = _card(conn, "~no-such-user-here/x"), _card(conn, tmp_path / "ok")
    assert _spawned(conn, workers) == [good]
    assert kb.get_task(conn, bad).status != "running"


def test_worktree_cards_share_a_repo_but_not_one_checkout_outside_it(conn, workers, tmp_path):
    repo, outside = tmp_path / "repo", tmp_path / "feature"
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True, stdin=subprocess.DEVNULL)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "x"], check=True, stdin=subprocess.DEVNULL)
    subprocess.run([*git, "worktree", "add", "-q", str(outside)], check=True, stdin=subprocess.DEVNULL)

    def worktree(path):
        return kb.create_task(conn, title="w", assignee="coder", workspace_kind="worktree", workspace_path=str(path))

    in_repo = [worktree(repo), worktree(repo)]
    shared = [worktree(outside), worktree(outside)]
    assert _spawned(conn, workers) == [*in_repo, shared[0]]
