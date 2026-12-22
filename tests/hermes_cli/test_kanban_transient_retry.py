"""The dispatcher tick retries ``transient`` blocks on a growing delay, up to
``kanban.transient_retry_limit``; every other park still waits for its own exit."""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_schedule as kbs
from hermes_cli import kanban_decompose, kanban_transfer
from hermes_cli.config import load_config, save_config


@pytest.fixture
def conn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    with kbc.connect_closing() as connection:
        yield connection


def _set_limit(limit: int) -> None:
    config = load_config()
    config["kanban"]["transient_retry_limit"] = limit
    save_config(config)


def _tick(conn) -> kbd.DispatchResult:
    """One real dispatcher tick that promotes but never spawns."""
    return kbd.dispatch_once(conn, max_spawn=0)


def _age(conn, tid: str, seconds: int) -> None:
    with kb.write_txn(conn):
        conn.execute("UPDATE task_events SET created_at = created_at - ? WHERE task_id = ?", (seconds, tid))


def _status(conn, tid: str) -> str:
    return kb.get_task(conn, tid).status


def _block(conn, tid: str, kind: str | None = "transient") -> None:
    """Claim the card and have its worker block it."""
    assert kb.claim_task(conn, tid, claimer="worker") is not None
    assert kb.block_task(conn, tid, reason="host unreachable", kind=kind)


def _blocked(conn, kind: str | None = "transient") -> str:
    tid = kb.create_task(conn, title="t", assignee="worker")
    _block(conn, tid, kind)
    return tid


def test_transient_block_is_retried_once_its_delay_elapsed(conn) -> None:
    tid = _blocked(conn)
    _tick(conn)
    assert _status(conn, tid) == "blocked"

    _age(conn, tid, kbs.TRANSIENT_RETRY_BASE_SECONDS)
    assert _tick(conn).promoted == 1
    assert _status(conn, tid) == "ready"
    event = [e for e in kb.list_events(conn, tid) if e.kind == "unblocked"][-1]
    assert event.payload["retry"] == 1


def test_delay_grows_and_the_card_waits_for_a_human_at_the_limit(conn) -> None:
    _set_limit(3)
    tid = kb.create_task(conn, title="t", assignee="worker")
    delay = kbs.TRANSIENT_RETRY_BASE_SECONDS
    for _ in range(3):
        _block(conn, tid)
        _age(conn, tid, delay - 60)
        _tick(conn)
        assert _status(conn, tid) != "ready"
        _age(conn, tid, 60)
        _tick(conn)
        assert _status(conn, tid) == "ready"
        delay *= 2

    _block(conn, tid)
    _age(conn, tid, delay * 100)
    _tick(conn)
    assert _status(conn, tid) == "triage"
    assert tid not in kanban_decompose.list_triage_ids()


def test_transient_block_loop_in_triage_is_retried_not_decomposed(conn) -> None:
    tid = _blocked(conn)
    assert kb.unblock_task(conn, tid)
    _block(conn, tid)
    idea = kb.create_task(conn, title="rough idea", triage=True)
    assert _status(conn, tid) == "triage"
    assert kanban_decompose.list_triage_ids() == [idea]

    _age(conn, tid, kbs.TRANSIENT_RETRY_BASE_SECONDS * 2)
    _tick(conn)
    assert _status(conn, tid) == "ready"
    assert _status(conn, idea) == "triage"


@pytest.mark.parametrize("loops", [1, kb.BLOCK_RECURRENCE_LIMIT])
@pytest.mark.parametrize("kind", ["needs_input", "capability", None])
def test_other_block_kinds_are_never_retried(conn, kind, loops) -> None:
    """The over-eager auto-unblock of #28903 must not come back, in ``blocked`` or ``triage``."""
    tid = _blocked(conn, kind)
    for _ in range(loops - 1):
        assert kb.unblock_task(conn, tid)
        _block(conn, tid, kind)
    parked = _status(conn, tid)
    _age(conn, tid, 10**8)
    _tick(conn)
    assert _status(conn, tid) == parked != "ready"


def test_dependency_and_scheduled_parks_keep_their_own_exit(conn) -> None:
    parent = kb.create_task(conn, title="parent", assignee="worker")
    waiting = kb.create_task(conn, title="child", assignee="worker")
    assert kb.claim_task(conn, waiting, claimer="worker")
    run_id = kb.get_task(conn, waiting).current_run_id
    kb.link_tasks(conn, parent_id=parent, child_id=waiting, expected_child_run_id=run_id)
    assert kb.block_task(conn, waiting, reason="wait", kind="dependency")
    # Blocked as transient first, so a stale ``block_kind`` survives into the park.
    parked = _blocked(conn)
    assert kbs.schedule_task(conn, parked, reason="later")

    for tid in (waiting, parked):
        _age(conn, tid, 10**8)
    _tick(conn)
    assert (_status(conn, waiting), _status(conn, parked)) == ("todo", "scheduled")


@pytest.mark.parametrize("looped", [False, True])
def test_breaker_trip_is_not_mistaken_for_an_earlier_transient_block(conn, looped) -> None:
    """``promote`` and ``specify`` leave ``block_kind`` and write no ``unblocked``."""
    tid = _blocked(conn)
    if looped:
        assert kb.unblock_task(conn, tid)
        _block(conn, tid)
        assert kb.specify_triage_task(conn, tid)
    else:
        assert kb.promote_task(conn, tid, actor="human") == (True, None)
    assert kb.claim_task(conn, tid, claimer="worker")
    kbd._record_task_failure(conn, tid, "boom", outcome="crashed", force_trip=True, release_claim=True)
    assert _status(conn, tid) == "blocked"

    _age(conn, tid, 10**8)
    _tick(conn)
    assert _status(conn, tid) == "blocked"


def test_card_parked_by_a_board_import_is_not_retried(conn, tmp_path) -> None:
    """Import parks it in ``triage`` until someone gives it a workspace on this machine."""
    tid = kb.create_task(
        conn, title="t", assignee="worker", workspace_kind="dir", workspace_path=str(tmp_path / "work"),
    )
    _block(conn, tid)
    assert kbs.schedule_task(conn, tid, reason="later")
    archive = kanban_transfer.export_board(None, str(tmp_path / "board"))["archive"]
    slug = kanban_transfer.import_board(archive, "copy")["board"]
    with kbc.connect_closing(board=slug) as copy:
        _age(copy, tid, 10**8)
        _tick(copy)
        assert _status(copy, tid) == "triage"


def test_retry_respects_open_parents(conn) -> None:
    parent = kb.create_task(conn, title="parent", assignee="worker")
    tid = _blocked(conn)
    kb.link_tasks(conn, parent_id=parent, child_id=tid)
    _age(conn, tid, kbs.TRANSIENT_RETRY_BASE_SECONDS)
    _tick(conn)
    assert _status(conn, tid) == "todo"


def test_zero_limit_leaves_transient_blocks_to_a_human(conn) -> None:
    _set_limit(0)
    tid = _blocked(conn)
    _age(conn, tid, 10**8)
    _tick(conn)
    assert _status(conn, tid) == "blocked"

    assert kb.unblock_task(conn, tid)
    _block(conn, tid)
    assert kanban_decompose.list_triage_ids() == [tid]
