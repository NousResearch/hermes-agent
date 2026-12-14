"""K-O1 (plan Phase 1, Task 3) — one writer at a time per shared Git repo.

Two ``Preflight: code`` cards of the same repo used to be claimed back-to-back
in one tick (and by two boards' ticks), each spawning a worker that edits the
shared runtime concurrently — the crash class the optimisation plan targets.

K-O2 (plan Phase 1, Task 4) lands here too: a tree that does not compile is
refused BEFORE the claim, so a worker is never spawned on a broken tree and no
retry budget is spent.

Under test:
- a second code card of the same canonical repo is DEFERRED with a
  deduplicated ``writer_busy`` event — no claim, no spawn, no ``blocked``
  status, no retry consumed — and spawns on a later tick once the first
  writer finishes;
- review and read-only cards of the same repo are never suspended by the
  writer lock (reviews are reads);
- different repos lock different keys and spawn in parallel in one tick, and
  the same repo across two boards still spawns once;
- the repo's writer lock is per repo, re-entrant, and the deferral is named
  by ``describe_suppression``;
- a code card whose declared Python does not compile is refused with a
  deduplicated ``runtime_not_importable`` event (file + first error) BEFORE
  the claim: no spawn, no claim, no run, retry budget untouched; a broken
  file outside the card's authorized scope does not block it.

Bounded tests on temporary boards under an isolated ``HERMES_HOME``: no real
board is ticked, no worker process is ever spawned (``spawn_fn`` stubs).
"""

from __future__ import annotations

import contextlib
import subprocess
import threading
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_card_runtime as kcr
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


def _warm_launcher_name_cache() -> None:
    """Warm the live-system guard's once-per-process launcher-name cache.

    The guard's subprocess check calls ``cli_launcher_names()`` for EVERY spawned
    command, and on a default-install host (the checkout inside the real home)
    that reads the install's manifest beside the checkout — which the per-test
    home-io guard then refuses. Collection imports this module before the guard
    fixture installs, so warming here keeps every git spawn below a cache hit
    instead of teaching each test to dodge the guard.
    """
    try:
        from pm.environments import cli_launcher_names

        cli_launcher_names()
    except Exception:
        pass  # a host with no manifest beside the checkout has nothing to warm


_warm_launcher_name_cache()


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty default-board kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        [
            "git", "-C", str(cwd),
            "-c", "user.name=Test User",
            "-c", "user.email=test@example.com",
            "-c", "commit.gpgsign=false",
            *args,
        ],
        check=True, capture_output=True, text=True,
    )


def _write(path: Path, text: str) -> None:
    path.write_bytes(text.encode("utf-8"))


def _make_repo(tmp_path: Path, name: str = "repo") -> Path:
    repo = tmp_path / name
    repo.mkdir()
    subprocess.run(
        ["git", "init", "-b", "main", str(repo)], check=True, capture_output=True, text=True,
    )
    (repo / "hermes_cli").mkdir()
    _write(repo / "hermes_cli" / "kanban_src.py", "def base():\n    return 1\n")
    _write(repo / "README.md", "base\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "init")
    return repo


def _spawnable(monkeypatch) -> None:
    monkeypatch.setattr(kbd, "_profile_exists_fn", lambda: (lambda name: True))


def _code_body(repo: Path) -> str:
    return "\n".join([
        "Preflight: code",
        f"Workspace: {repo}",
        "Authorized files: hermes_cli/*.py",
        "Test command: scripts/run_tests.sh",
        "Verification criteria: tests green",
    ])


def _code_card(
    conn, title: str, repo: Path, assignee: str, *, priority: int = 0,
) -> str:
    return kb.create_task(
        conn, title=title, body=_code_body(repo), assignee=assignee,
        priority=priority, workspace_kind="dir", workspace_path=str(repo),
    )


def _tick(board: str | None = None):
    """One dispatch pass on ``board``; returns ``(result, spawned_task_ids)``."""
    spawned: list = []

    def spawn(task, workspace):
        spawned.append(task.id)
        return 4242

    with kbc.connect_closing(board=board) as conn:
        res = kbd.dispatch_once(conn, spawn_fn=spawn, board=board)
    return res, spawned


def _finish(conn, task_id: str) -> None:
    """Any terminal transition frees the repo for the next writer."""
    with kb.write_txn(conn):
        conn.execute(
            "UPDATE tasks SET status = 'done', completed_at = strftime('%s','now') "
            "WHERE id = ?",
            (task_id,),
        )


def _review_lane(conn, task_id: str, assignee: str = "x-studio") -> None:
    with kb.write_txn(conn):
        conn.execute(
            "UPDATE tasks SET status = 'review', assignee = ? WHERE id = ?",
            (assignee, task_id),
        )


# ---------------------------------------------------------------------------
# 1. a second code card of the same repo is deferred, not spawned
# ---------------------------------------------------------------------------


def test_second_code_card_of_same_repo_is_deferred_writer_busy(
    kanban_home, tmp_path, monkeypatch,
):
    repo = _make_repo(tmp_path)
    _spawnable(monkeypatch)
    with kbc.connect_closing() as conn:
        # priority pins the deterministic writer order without sleeps.
        first = _code_card(conn, "first", repo, "alpha", priority=1)
        second = _code_card(conn, "second", repo, "beta")

    res, spawned = _tick()
    assert spawned == [first], "the second writer of the same repo must defer"

    assert [(t, Path(root), b) for t, root, b in res.writer_deferred] == [
        (second, repo.resolve(), first),
    ]
    assert res.skipped_writer_lock == [], "the busy recount decided, not a lock loss"

    with kbc.connect_closing() as conn:
        task = kb.get_task(conn, second)
        assert task is not None and task.status == "ready"  # deferred, never blocked
        assert task.consecutive_failures == 0  # the retry budget is untouched
        events = [e for e in kb.list_events(conn, second) if e.kind == "writer_busy"]
        assert len(events) == 1
        payload = events[0].payload or {}
        assert Path(payload["repo_root"]) == repo.resolve()
        assert payload["blocking_task_id"] == first
        assert payload["blocking_run_id"] is not None

    # A repeat tick with the same blocker dedupes the event (payload equality).
    _res2, _spawned2 = _tick()
    with kbc.connect_closing() as conn:
        events = [e for e in kb.list_events(conn, second) if e.kind == "writer_busy"]
        assert len(events) == 1


def test_describe_suppression_names_writer_busy(kanban_home, tmp_path, monkeypatch):
    repo = _make_repo(tmp_path)
    _spawnable(monkeypatch)
    with kbc.connect_closing() as conn:
        _code_card(conn, "first", repo, "alpha", priority=1)
        _code_card(conn, "second", repo, "beta")
    res, _spawned = _tick()
    assert "writer_busy=1" in kbd.describe_suppression([res])


# ---------------------------------------------------------------------------
# 2. the deferral is transient: the next writer starts once the first is done
# ---------------------------------------------------------------------------


def test_deferred_writer_spawns_next_tick_after_first_finishes(
    kanban_home, tmp_path, monkeypatch,
):
    repo = _make_repo(tmp_path)
    _spawnable(monkeypatch)
    with kbc.connect_closing() as conn:
        first = _code_card(conn, "first", repo, "alpha", priority=1)
        second = _code_card(conn, "second", repo, "beta")

    _res, spawned = _tick()
    assert spawned == [first]

    with kbc.connect_closing() as conn:
        _finish(conn, first)

    res2, spawned2 = _tick()
    assert spawned2 == [second], "the freed repo must admit the deferred writer"
    assert res2.writer_deferred == []
    with kbc.connect_closing() as conn:
        task = kb.get_task(conn, second)
        assert task is not None and task.status == "running"
        assert task.workspace_kind == "worktree"  # still K-A3 isolated


# ---------------------------------------------------------------------------
# 3. review / read-only lanes are never suspended by the writer lock
# ---------------------------------------------------------------------------


def test_review_card_of_same_repo_spawns_alongside_the_writer(
    kanban_home, tmp_path, monkeypatch,
):
    repo = _make_repo(tmp_path)
    _spawnable(monkeypatch)
    with kbc.connect_closing() as conn:
        first = _code_card(conn, "first", repo, "alpha", priority=1)
        review = kb.create_task(
            conn, title="review it", body="Review the first card's diff.",
            assignee="x-studio",
        )
        _review_lane(conn, review)

    _res, spawned = _tick()
    assert spawned == [first, review], "a review lane must not wait for the writer"
    assert _res.writer_deferred == []


def test_readonly_card_of_same_repo_spawns_alongside_the_writer(
    kanban_home, tmp_path, monkeypatch,
):
    repo = _make_repo(tmp_path)
    _spawnable(monkeypatch)
    with kbc.connect_closing() as conn:
        first = _code_card(conn, "first", repo, "alpha", priority=1)
        reader = kb.create_task(
            conn, title="read the module", body="Preflight: readonly\nRead-only audit.",
            assignee="gamma", workspace_kind="dir", workspace_path=str(repo),
        )

    _res, spawned = _tick()
    assert spawned == [first, reader]
    assert _res.writer_deferred == []


# ---------------------------------------------------------------------------
# 4. the lock is per repo, not global
# ---------------------------------------------------------------------------


def test_different_repos_spawn_in_parallel(kanban_home, tmp_path, monkeypatch):
    repo_a = _make_repo(tmp_path, "repo-a")
    repo_b = _make_repo(tmp_path, "repo-b")
    _spawnable(monkeypatch)
    with kbc.connect_closing() as conn:
        a = _code_card(conn, "a", repo_a, "alpha")
        b = _code_card(conn, "b", repo_b, "beta")

    res, spawned = _tick()
    assert set(spawned) == {a, b}, "different repos must not serialize"
    assert res.writer_deferred == []


def test_same_repo_across_two_boards_spawns_once(kanban_home, tmp_path, monkeypatch):
    repo = _make_repo(tmp_path)
    kb.create_board("second")
    _spawnable(monkeypatch)
    with kbc.connect_closing() as conn:
        a = _code_card(conn, "a", repo, "alpha", priority=1)
    with kbc.connect_closing(board="second") as conn:
        b = _code_card(conn, "b", repo, "beta")

    _res1, spawned1 = _tick(None)
    res2, spawned2 = _tick("second")
    assert spawned1 == [a]
    assert spawned2 == [], "the same repo on another board is the same lock"
    assert [t for t, _root, _b in res2.writer_deferred] == [b]


def test_writer_lock_is_per_repo_and_reentrant(kanban_home, tmp_path):
    key_a = kbd._repo_lock_key(str(tmp_path / "repo-a"))
    key_b = kbd._repo_lock_key(str(tmp_path / "repo-b"))
    assert key_a != key_b, "distinct repos must never share a writer lock"

    with kbd._repo_writer_lock(key_a) as outer:
        assert outer is True
        # A different repo's lock is independent while a is held.
        with kbd._repo_writer_lock(key_b) as other:
            assert other is True
        # Same thread, same repo: re-entrant (nested use must not self-deadlock).
        with kbd._repo_writer_lock(key_a) as again:
            assert again is True

    # Released on every path: a fresh acquire succeeds immediately.
    with kbd._repo_writer_lock(key_a) as held:
        assert held is True


def test_writer_lock_lost_defers_without_consuming_retry(
    kanban_home, tmp_path, monkeypatch,
):
    """A tick that cannot get the repo's writer lock defers the row (no claim,
    no failure, no block) — same contract as ``skipped_cap_lock``."""
    repo = _make_repo(tmp_path)
    _spawnable(monkeypatch)
    with kbc.connect_closing() as conn:
        ready_id = _code_card(conn, "waiting", repo, "alpha")

    @contextlib.contextmanager
    def never_held(repo_key):
        yield False

    monkeypatch.setattr(kbd, "_repo_writer_lock", never_held)
    with kbc.connect_closing() as conn:
        res = kbd.dispatch_once(conn, spawn_fn=lambda task, ws: 1)
    assert res.spawned == []
    assert res.skipped_writer_lock == [ready_id]
    assert res.writer_deferred == []
    with kbc.connect_closing() as conn:
        task = kb.get_task(conn, ready_id)
        assert task is not None and task.status == "ready"
        assert task.consecutive_failures == 0


# ---------------------------------------------------------------------------
# 5. O2 — a tree that does not compile is refused before the claim (plan
#    Phase 1, Task 4): no worker, no claim, no run, retry budget untouched.
# ---------------------------------------------------------------------------

_BROKEN_PY = "def broken(:\n    return 1\n"


def _code_body_for(repo: Path, authorized: str) -> str:
    return "\n".join([
        "Preflight: code",
        f"Workspace: {repo}",
        f"Authorized files: {authorized}",
        "Test command: scripts/run_tests.sh",
        "Verification criteria: tests green",
    ])


def _broken_card(conn, title: str, repo: Path, authorized: str = "hermes_cli/*.py") -> str:
    return kb.create_task(
        conn, title=title, body=_code_body_for(repo, authorized), assignee="libry",
        workspace_kind="dir", workspace_path=str(repo),
    )


def _commit(repo: Path, message: str) -> None:
    """Commit the fixture so the repo is clean: K-A3's dirty-base refusal must
    not mask the runtime refusal under test."""
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)


def test_broken_python_is_refused_before_claim(kanban_home, tmp_path, monkeypatch):
    """A code card whose authorized Python does not compile never spawns, and
    spends nothing: the card keeps its lane, no claim/run exists, one
    deduplicated event carries the file and the first error."""
    repo = _make_repo(tmp_path)
    (repo / "hermes_cli" / "broken_runtime.py").write_text(_BROKEN_PY, encoding="utf-8")
    _commit(repo, "broken runtime module")
    _spawnable(monkeypatch)
    with kbc.connect_closing() as conn:
        tid = _broken_card(conn, "broken tree", repo)

    res, spawned = _tick()
    assert spawned == [], "no worker on a tree that does not compile"
    assert res.runtime_blocked == [(tid, "hermes_cli/broken_runtime.py")]
    assert "runtime_not_importable=1" in kbd.describe_suppression([res])

    with kbc.connect_closing() as conn:
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "ready"  # the card keeps its lane
        assert task.consecutive_failures == 0  # the retry budget is untouched
        assert "claimed" not in [e.kind for e in kb.list_events(conn, tid)]
        assert kb.list_runs(conn, tid) == []  # no run row, no worker
        events = [e for e in kb.list_events(conn, tid) if e.kind == "runtime_not_importable"]
        assert len(events) == 1
        payload = events[0].payload or {}
        assert payload["file"] == "hermes_cli/broken_runtime.py"
        assert payload["path"] == str((repo / "hermes_cli" / "broken_runtime.py").resolve())
        assert "broken_runtime.py:1" in payload["error"]
        assert "syntax" in payload["error"].lower()

    # A repeat tick writes one row, not one per tick (payload-equality dedup).
    _tick()
    with kbc.connect_closing() as conn:
        assert len([e for e in kb.list_events(conn, tid)
                    if e.kind == "runtime_not_importable"]) == 1
        still = kb.get_task(conn, tid)
        assert still is not None and still.status == "ready"


def test_broken_file_outside_authorized_scope_does_not_block(kanban_home, tmp_path, monkeypatch):
    """The smoke compiles the card's declared scope, not the whole tree: an
    unrelated broken module must not stall a card that never touches it."""
    repo = _make_repo(tmp_path)
    (repo / "hermes_cli" / "broken_runtime.py").write_text(_BROKEN_PY, encoding="utf-8")
    _commit(repo, "broken runtime module")
    _spawnable(monkeypatch)
    with kbc.connect_closing() as conn:
        tid = _broken_card(conn, "scope respected", repo,
                           authorized="hermes_cli/kanban_src.py")

    res, spawned = _tick()
    assert spawned == [tid]
    assert res.runtime_blocked == []


def test_snapshot_card_not_blocked_by_unrelated_broken_file(kanban_home, tmp_path, monkeypatch):
    """A snapshot card runs on HEAD + its overlay, so an uncommitted broken
    file outside the snapshot must not refuse it (it never reaches the
    worktree). Without the scope fix the pre-claim check would compile the
    whole authorized glob and refuse a healthy tree."""
    repo = _make_repo(tmp_path)
    # Deliberately NOT committed: the worktree is cut from HEAD, so the file
    # is absent there while present in the shared checkout.
    (repo / "hermes_cli" / "broken_runtime.py").write_text(_BROKEN_PY, encoding="utf-8")
    _spawnable(monkeypatch)
    body = "\n".join([
        "Preflight: code",
        f"Workspace: {repo}",
        "Authorized files: hermes_cli/*.py",
        "Snapshot files: hermes_cli/kanban_src.py",
        "Base: snapshot",
        "Test command: scripts/run_tests.sh",
        "Verification criteria: tests green",
    ])
    with kbc.connect_closing() as conn:
        tid = kb.create_task(
            conn, title="snapshot wip", body=body, assignee="libry",
            workspace_kind="dir", workspace_path=str(repo),
        )

    res, spawned = _tick()
    assert spawned == [tid], "the overlay scope, not the dirty checkout, decides"
    assert res.runtime_blocked == []


def test_runtime_refusal_checks_the_worktree_not_the_shared_checkout(tmp_path):
    """After K-A3 isolation the worker gets the worktree: the check must read
    that tree (a broken file committed only there is caught)."""
    worktree = tmp_path / "repo" / ".worktrees" / "t_x"
    (worktree / "hermes_cli").mkdir(parents=True)
    (worktree / "hermes_cli" / "isolated.py").write_text("def oops(:\n", encoding="utf-8")
    body = "Preflight: code\nAuthorized files: hermes_cli/*.py\nTest command: pytest\n"

    refusal = kcr.runtime_refusal(body, "worktree", str(worktree))
    assert refusal is not None
    assert refusal["file"] == "hermes_cli/isolated.py"
    assert "isolated.py:1" in refusal["error"]

    # The shared checkout itself is clean: the refusal is about the worktree.
    (worktree / "hermes_cli" / "isolated.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
    assert kcr.runtime_refusal(body, "worktree", str(worktree)) is None


def test_post_claim_recheck_refuses_without_spawning(kanban_home, tmp_path, monkeypatch):
    """The race the pre-claim gate cannot cover: the tree changes between the
    gate and the claim (the snapshot overlay), so the isolated worktree no
    longer compiles by the time the worker is about to be spawned. The
    post-claim re-check must refuse BEFORE the spawn and release the claim
    through the host-level spawn-refusal path - no failure counter, no gave
    up, the run closed, the card back in its lane, one
    runtime_not_importable event carrying the first error."""
    repo = _make_repo(tmp_path)
    _spawnable(monkeypatch)
    with kbc.connect_closing() as conn:
        tid = _code_card(conn, "broken overlay", repo, "alpha")

    real_isolation = kbd._kci.resolve_isolation

    def overlay_broke_the_tree(*args, **kwargs):
        """Simulates the overlay changing after the gate: a file the worker
        would receive now does not compile (the pre-claim gate saw a clean
        tree, so it cannot catch this)."""
        isolation = real_isolation(*args, **kwargs)
        if isolation is not None and isolation.worktree is not None:
            broken = isolation.worktree / "hermes_cli" / "race_broken.py"
            broken.parent.mkdir(parents=True, exist_ok=True)
            broken.write_text(_BROKEN_PY, encoding="utf-8")
        return isolation

    monkeypatch.setattr(kbd._kci, "resolve_isolation", overlay_broke_the_tree)

    res, spawned = _tick()

    assert spawned == [], "the post-claim re-check must refuse before spawning"
    assert res.runtime_blocked == [(tid, "hermes_cli/race_broken.py")]

    with kbc.connect_closing() as conn:
        task = kb.get_task(conn, tid)
        assert task is not None
        assert task.status == "ready", "the card returns to its lane, not blocked"
        assert task.claim_lock is None and task.worker_pid is None
        assert task.consecutive_failures == 0, "infrastructure refusal costs no retry"

        runs = kb.list_runs(conn, tid)
        assert len(runs) == 1
        assert runs[0].status != "running", "the run is closed, not left open"
        assert runs[0].outcome == kcr.RUNTIME_NOT_IMPORTABLE

        events = [e for e in kb.list_events(conn, tid)
                  if e.kind == kcr.RUNTIME_NOT_IMPORTABLE]
        assert len(events) == 1
        payload = events[0].payload or {}
        # The error already carries "file:line: msg": no duplicated file prefix.
        assert payload["error"].startswith("race_broken.py:1:")
        assert "race_broken.py: race_broken.py:1" not in payload["error"]
        assert payload["infrastructure"] is True
        assert payload["retry_status"] == "ready"
