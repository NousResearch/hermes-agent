"""One live card per WRITE SCOPE: scope admission, not board-wide serialisation.

`max_in_progress` caps workers. It does not protect a working tree: two cards
that write the same root (a checkout, the vault, a config dir) each build over
the other's half-finished edits, and the failure reads as a broken repo rather
than a scheduling collision. Raising the board-wide cap to 2 is therefore only
safe once dispatch admits ONE live card per write scope.

The contract, in the order the brief states it:

1. two cards on DIFFERENT scopes dispatch in the same tick (`max_in_progress: 2`);
2. two cards on the SAME scope do not — one runs, the other carries a wait
   reason naming the holder;
3. the waiting card starts on the next tick after the holder finishes, with no
   manual unblock;
4. `max_in_progress: 1` behaves exactly as before (this must not alter the
   serial path);
5. a card with no scope (scratch-only) never blocks and is never blocked.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def scope_registry(monkeypatch):
    """Pin the registry: a declared label is one identity, whatever the home's config."""
    entries: list[tuple[str, str]] = []

    def _register(label: str, root: Path) -> str:
        key = kb._scope_key(root)
        entries.append((label, key))
        entries.sort(key=lambda item: len(item[1]), reverse=True)
        monkeypatch.setattr(kb, "registered_write_scopes", lambda: list(entries))
        return key

    return _register


def _scratch_task(conn, title: str, *, assignee: str = "worker-a", scope=None) -> str:
    return kb.create_task(conn, title=title, assignee=assignee, write_scope=scope)


def _spawn(record: list):
    def spawn(task, workspace):
        record.append((task.id, str(workspace)))
        # No pid (implicit None): the crash sweep must not reclaim a live claim.
    return spawn


# ---------------------------------------------------------------------------
# 1. Different scopes run together
# ---------------------------------------------------------------------------

def test_two_cards_on_different_scopes_dispatch_in_one_tick(kanban_home, all_assignees_spawnable):
    with kbc.connect() as conn:
        a = _scratch_task(conn, "work in repo A", assignee="worker-a", scope="C:/work/repo-a")
        b = _scratch_task(conn, "work in repo B", assignee="worker-b", scope="C:/work/repo-b")
        spawned: list = []

        res = kbd.dispatch_once(conn, spawn_fn=_spawn(spawned), max_in_progress=2)

        assert sorted(tid for tid, _who, _ws in res.spawned) == sorted([a, b])
        assert res.skipped_scope_wait == []
        assert kb.get_task(conn, a).status == "running"
        assert kb.get_task(conn, b).status == "running"


def test_label_and_path_are_one_identity(kanban_home, scope_registry, all_assignees_spawnable, tmp_path):
    """A registry entry makes `repos/x` and its absolute path the SAME scope."""
    repo = tmp_path / "repo"
    repo.mkdir()
    scope_registry("repos/x", repo)
    with kbc.connect() as conn:
        by_label = _scratch_task(conn, "labelled", assignee="worker-a", scope="repos/x")
        by_path = _scratch_task(conn, "absolute", assignee="worker-b", scope=str(repo))
        assert kb.task_scope_key(kb.get_task(conn, by_label)) == kb.task_scope_key(
            kb.get_task(conn, by_path)
        )
        spawned: list = []
        res = kbd.dispatch_once(conn, spawn_fn=_spawn(spawned), max_in_progress=2)
        assert [tid for tid, _w, _s in res.spawned] == [by_label]
        assert [tid for tid, _scope, _holder in res.skipped_scope_wait] == [by_path]


# ---------------------------------------------------------------------------
# 2 + 3. Same scope waits, says why, and starts by itself when the holder ends
# ---------------------------------------------------------------------------

def test_same_scope_waits_names_holder_then_starts_without_unblock(
    kanban_home, scope_registry, all_assignees_spawnable, tmp_path,
):
    repo = tmp_path / "repo"
    repo.mkdir()
    scope_registry("repos/x", repo)
    with kbc.connect() as conn:
        first = _scratch_task(conn, "land feature A", assignee="worker-a", scope="repos/x")
        other = _scratch_task(conn, "unrelated work", assignee="worker-b", scope="C:/work/other")
        # Same scope, spelled the other way: it must still queue.
        third = _scratch_task(conn, "land feature C", assignee="worker-c", scope=str(repo))
        spawned: list = []

        res1 = kbd.dispatch_once(conn, spawn_fn=_spawn(spawned), max_in_progress=3)
        assert sorted(tid for tid, _w, _s in res1.spawned) == sorted([first, other])

        res2 = kbd.dispatch_once(conn, spawn_fn=_spawn(spawned), max_in_progress=3)
        assert res2.spawned == []
        assert [tid for tid, _scope, _holder in res2.skipped_scope_wait] == [third]
        display, holder = res2.skipped_scope_wait[0][1], res2.skipped_scope_wait[0][2]
        assert holder == first
        assert display == "repos/x", "the wait names the scope in the registry's words"

        waiting = kb.get_task(conn, third)
        assert waiting is not None and waiting.status == "ready"
        waits = [e for e in kb.list_events(conn, third) if e.kind == "scope_wait"]
        assert waits, "a waiting card must record why it is waiting"
        assert waits[-1].payload["holder"] == first
        assert waits[-1].payload["scope"] == display

        # A repeat tick dedupes the event instead of writing one row per tick.
        res3 = kbd.dispatch_once(conn, spawn_fn=_spawn(spawned), max_in_progress=3)
        assert [tid for tid, _s, _h in res3.skipped_scope_wait] == [third]
        assert len([e for e in kb.list_events(conn, third) if e.kind == "scope_wait"]) == len(waits)

        # The holder finishes. Nothing is unblocked by hand: the next tick starts
        # the waiting card because the lease went with the run.
        running = kb.get_task(conn, first)
        assert running is not None and running.current_run_id is not None
        assert kb.complete_task(
            conn, first, result="feature A committed", expected_run_id=running.current_run_id,
        )
        res4 = kbd.dispatch_once(conn, spawn_fn=_spawn(spawned), max_in_progress=3)
        assert [tid for tid, _w, _s in res4.spawned] == [third]
        assert kb.get_task(conn, third).status == "running"


# ---------------------------------------------------------------------------
# 4. max_in_progress: 1 is unchanged
# ---------------------------------------------------------------------------

def test_max_in_progress_one_still_serialises_the_board(kanban_home, all_assignees_spawnable):
    """Different scopes, one slot: exactly one card starts, and it is not a scope wait."""
    with kbc.connect() as conn:
        a = _scratch_task(conn, "one", assignee="worker-a", scope="C:/work/repo-a")
        b = _scratch_task(conn, "two", assignee="worker-b", scope="C:/work/repo-b")
        spawned: list = []

        res = kbd.dispatch_once(conn, spawn_fn=_spawn(spawned), max_in_progress=1)

        assert len(res.spawned) == 1, "a board-wide cap of 1 still admits a single card"
        started = res.spawned[0][0]
        assert started in {a, b}
        held = b if started == a else a
        assert res.skipped_scope_wait == [], (
            "the budget, not a scope, is what held the second card"
        )
        assert kb.get_task(conn, held).status == "ready"
        assert [e for e in kb.list_events(conn, held) if e.kind == "scope_wait"] == []

        # The next tick, with the first card still running, starts nothing: same
        # serial path as before this change.
        res2 = kbd.dispatch_once(conn, spawn_fn=_spawn(spawned), max_in_progress=1)
        assert res2.spawned == []


# ---------------------------------------------------------------------------
# 5. No scope = never blocks and is never blocked
# ---------------------------------------------------------------------------

def test_scratch_only_cards_take_synthetic_keys_and_never_block(kanban_home, all_assignees_spawnable):
    with kbc.connect() as conn:
        a = _scratch_task(conn, "pure research", assignee="worker-a")
        b = _scratch_task(conn, "pure analysis", assignee="worker-b")
        assert kb.task_write_scope(kb.get_task(conn, a)) is None
        assert kb.task_scope_key(kb.get_task(conn, a)) == f"task:{a}"
        assert kb.task_scope_key(kb.get_task(conn, b)) == f"task:{b}"

        spawned: list = []
        res = kbd.dispatch_once(conn, spawn_fn=_spawn(spawned), max_in_progress=2)
        assert sorted(tid for tid, _w, _s in res.spawned) == sorted([a, b])
        assert res.skipped_scope_wait == []
        # No lease row: an unscoped card is not a writer of any shared root.
        assert conn.execute("SELECT COUNT(*) FROM repo_leases").fetchone()[0] == 0


def test_dir_workspace_derives_its_scope_without_declaration(kanban_home, all_assignees_spawnable, tmp_path):
    """A `dir` workspace is a declared shared root even when nothing declares it."""
    shared = tmp_path / "vault"
    shared.mkdir()
    with kbc.connect() as conn:
        a = kb.create_task(conn, title="index the vault", assignee="worker-a",
                           workspace_kind="dir", workspace_path=str(shared))
        scope = kb.task_write_scope(kb.get_task(conn, a))
        assert scope is not None and scope["source"] == "workspace"
        assert scope["key"] == kb._scope_key(shared)
        b = kb.create_task(conn, title="retitle the vault", assignee="worker-b",
                           workspace_kind="dir", workspace_path=str(shared))
        spawned: list = []
        res = kbd.dispatch_once(conn, spawn_fn=_spawn(spawned), max_in_progress=2)
        assert [tid for tid, _w, _s in res.spawned] == [a]
        assert [tid for tid, _s, _h in res.skipped_scope_wait] == [b]
