"""Regression tests for #170354: ``kanban.run`` must never run SQLite reads/writes on the owner event loop."""

from __future__ import annotations

import asyncio
from contextlib import closing
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest

from persistence_assembly import store_location
from tests.fixtures.storage_holder import raw_holder
from tests.gateway.fixtures.storage_handles import storage_handle

pytestmark = pytest.mark.usefixtures("authority_cwd_in_tmp")


def _setup_kanban_owner(tmp_path: Path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import SessionAuthority
    from gateway.session_controls import AuthorityConnection
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    home = (tmp_path / ".hermes").resolve()
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda *, home=None: (tmp_path / ".hermes").resolve())
    monkeypatch.setattr(run, "_load_gateway_config", lambda *a: {"model": {"default": "frozen"}})

    async def handle(event):
        from gateway.session_results import execution_result
        execution_result.get()["result"] = {"final_response": "ok", "messages": []}
        return "ok"

    store = SessionStore(home / "sessions", GatewayConfig())
    db = store.persistence
    runner = SimpleNamespace(
        session_store=store,
        _session_db=db,
        adapters={},
        _draining=False,
        _evict_cached_agent=lambda route: None,
        _handle_message=handle,
        _cached_agent_for=lambda route: None,
        _resolve_session_agent_runtime=lambda **k: ("frozen", {}),
    )
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = SessionAuthority(
        runner,
        profile_id=str(home),
        instance_id="owner",
        persistence=storage_handle(Path(store_location(db.scope)).parent),
        epoch=db.runtime.begin_epoch(instance_id="owner"),
    )
    owner = AuthorityConnection(
        authority,
        object(),
        {"user_id": "human", "native_bootstrap": True},
    )

    board = "owned"
    kb.create_board(board)
    db_path = kb.kanban_db_path(board=board).resolve()
    return store, authority, owner, board, db_path, kb, kbc


def _claim_card(kb, kbc, board: str, title: str, workspace: Path) -> tuple[str, int, str]:
    workspace.mkdir(parents=True, exist_ok=True)
    with closing(kbc.connect(board=board)) as conn:
        tid = kb.create_task(
            conn,
            title=title,
            body="verify off-loop admission",
            assignee="default",
            workspace_kind="dir",
            workspace_path=str(workspace),
        )
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None and claimed.claim_lock
        return tid, claimed.current_run_id, claimed.claim_lock


@pytest.mark.asyncio
async def test_kanban_run_creation_commit_and_board_read_run_off_owner_loop(tmp_path, monkeypatch):
    from gateway import session_kanban, session_local

    store, _authority, owner, board, db_path, kb, kbc = _setup_kanban_owner(tmp_path, monkeypatch)
    tid, run_id, claim_lock = _claim_card(kb, kbc, board, "off-loop-card", tmp_path / "ws1")

    loop_thread = threading.get_ident()
    commit_threads: list[int] = []
    policy_threads: list[int] = []

    real_commit = session_local.commit_local_session
    real_policy = session_kanban.build_kanban_policy

    def tracked_commit(*args, **kwargs):
        commit_threads.append(threading.get_ident())
        return real_commit(*args, **kwargs)

    def tracked_policy(*args, **kwargs):
        policy_threads.append(threading.get_ident())
        return real_policy(*args, **kwargs)

    monkeypatch.setattr(session_local, "commit_local_session", tracked_commit)
    monkeypatch.setattr(session_kanban, "build_kanban_policy", tracked_policy)

    try:
        async with asyncio.timeout(20):
            reply = await owner.dispatch(
                {
                    "id": 1,
                    "method": "kanban.run",
                    "params": {
                        "board": board,
                        "task_id": tid,
                        "run_id": run_id,
                        "claim_lock": claim_lock,
                        "db": str(db_path),
                    },
                }
            )
        assert "result" in reply, reply
        assert commit_threads, "commit_local_session never ran"
        assert policy_threads, "build_kanban_policy never ran"
        assert loop_thread not in commit_threads, "commit_local_session ran on the owner event loop thread"
        assert loop_thread not in policy_threads, "build_kanban_policy ran on the owner event loop thread"
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_kanban_run_contended_state_db_does_not_starve_health_handler(tmp_path, monkeypatch):
    from gateway import session_local
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.config import PlatformConfig

    store, authority, owner, board, db_path, kb, kbc = _setup_kanban_owner(tmp_path, monkeypatch)
    tid, run_id, claim_lock = _claim_card(kb, kbc, board, "health-liveness-card", tmp_path / "ws2")

    holder = raw_holder(authority.persistence)
    lock_acquired = threading.Event()
    release_lock = threading.Event()
    entered_commit = threading.Event()

    def hold_state_db_lock():
        with holder._lock:
            lock_acquired.set()
            release_lock.wait(3.0)

    blocker = threading.Thread(target=hold_state_db_lock, daemon=True)
    blocker.start()
    assert lock_acquired.wait(5.0)

    real_commit = session_local.commit_local_session

    def signaled_commit(*args, **kwargs):
        entered_commit.set()
        return real_commit(*args, **kwargs)

    monkeypatch.setattr(session_local, "commit_local_session", signaled_commit)

    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    kanban_task = None
    try:
        t0 = time.monotonic()
        kanban_task = asyncio.create_task(
            owner.dispatch(
                {
                    "id": 2,
                    "method": "kanban.run",
                    "params": {
                        "board": board,
                        "task_id": tid,
                        "run_id": run_id,
                        "claim_lock": claim_lock,
                        "db": str(db_path),
                    },
                }
            )
        )
        assert await asyncio.to_thread(entered_commit.wait, 5.0)

        # /health on the same event loop must answer promptly while the background
        # thread is still holding state.db's lock (not after the 3s lock expires).
        resp = await adapter._handle_health(SimpleNamespace())
        elapsed = time.monotonic() - t0
        assert resp.status == 200
        assert elapsed < 1.0, f"/health starved for {elapsed:.2f}s while state.db lock was held"
        assert not kanban_task.done(), "kanban.run finished prematurely instead of waiting off-loop"
    finally:
        release_lock.set()
        blocker.join(5.0)
        if kanban_task is not None:
            reply = await asyncio.wait_for(kanban_task, timeout=20.0)
            assert "result" in reply, reply
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_kanban_run_concurrent_retries_converge_and_distinct_tasks_do_not_block_each_other(tmp_path, monkeypatch):
    from gateway import session_kanban

    store, _authority, owner, board, db_path, kb, kbc = _setup_kanban_owner(tmp_path, monkeypatch)
    tid1, run1, lock1 = _claim_card(kb, kbc, board, "retry-card", tmp_path / "ws3")
    tid2, run2, lock2 = _claim_card(kb, kbc, board, "concurrent-card", tmp_path / "ws4")

    # 1) Two concurrent kanban.run calls for the same attempt converge on one session_id.
    r1, r2 = await asyncio.wait_for(
        asyncio.gather(
            owner.dispatch(
                {
                    "id": 10,
                    "method": "kanban.run",
                    "params": {
                        "board": board,
                        "task_id": tid1,
                        "run_id": run1,
                        "claim_lock": lock1,
                        "db": str(db_path),
                    },
                }
            ),
            owner.dispatch(
                {
                    "id": 11,
                    "method": "kanban.run",
                    "params": {
                        "board": board,
                        "task_id": tid1,
                        "run_id": run1,
                        "claim_lock": lock1,
                        "db": str(db_path),
                    },
                }
            ),
        ),
        timeout=20.0,
    )
    assert "result" in r1 and "result" in r2, (r1, r2)
    assert r1["result"]["session_id"] == r2["result"]["session_id"]

    # 2) A slow policy read on tid1 retry must not block an unrelated task tid2.
    sid1 = r1["result"]["session_id"]
    entered_tid1 = threading.Event()
    release_tid1 = threading.Event()
    real_saved = session_kanban._saved_kanban_receipt

    def gated_saved(s, sid):
        if sid == sid1:
            entered_tid1.set()
            release_tid1.wait(5.0)
        return real_saved(s, sid)

    monkeypatch.setattr(session_kanban, "_saved_kanban_receipt", gated_saved)

    t1 = None
    try:
        t1 = asyncio.create_task(
            owner.dispatch(
                {
                    "id": 12,
                    "method": "kanban.run",
                    "params": {
                        "board": board,
                        "task_id": tid1,
                        "run_id": run1,
                        "claim_lock": lock1,
                        "db": str(db_path),
                    },
                }
            )
        )
        assert await asyncio.to_thread(entered_tid1.wait, 5.0), "tid1 retry did not reach _saved_kanban_receipt gate"
        r_other = await asyncio.wait_for(
            owner.dispatch(
                {
                    "id": 13,
                    "method": "kanban.run",
                    "params": {
                        "board": board,
                        "task_id": tid2,
                        "run_id": run2,
                        "claim_lock": lock2,
                        "db": str(db_path),
                    },
                }
            ),
            timeout=10.0,
        )
        assert "result" in r_other, r_other
        assert r_other["result"]["session_id"] != sid1
        assert not t1.done(), "tid1 should still be blocked while tid2 finished concurrently"
        release_tid1.set()
        assert "result" in await asyncio.wait_for(t1, timeout=10.0)
    finally:
        release_tid1.set()
        if t1 is not None and not t1.done():
            t1.cancel()
        await owner.close()
        store.close_all_db_handles()
