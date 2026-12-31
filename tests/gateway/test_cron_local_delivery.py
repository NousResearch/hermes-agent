"""Local cron delivery after a chat leaves memory (#155582)."""
import asyncio
import logging

import pytest
import pytest_asyncio

from gateway.config import GatewayConfig
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from gateway.session_controls import AuthorityConnection
from gateway.session_cron import deliver_to_local_chat, unbind_owner
from gateway.session_local import create_local_session
from gateway.session_mutations import retire_live_sessions
from persistence_assembly import close_stores_under
from tests.fixtures.storage_read import transcript_rows
from tests.waiting import async_wait_until


@pytest_asyncio.fixture
async def local_chat(tmp_path):
    runner = GatewayRunner(GatewayConfig())
    authority = await initialize_session_authority(runner, profile_id="fixture", instance_id="test")
    owner = AuthorityConnection(authority, object(), {"user_id": "owner"})
    try:
        ref = create_local_session(authority, owner.actor, {
            "request_id": "create", "source": "gui", "cwd": str(tmp_path), "model": "test", "toolsets": [],
        })
        yield authority, owner, ref.session_id
    finally:
        await owner.close()
        unbind_owner(authority)
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_cron_reports_deleted_target_without_retrying_receipt_recovery(local_chat, caplog):
    authority, owner, sid = local_chat
    store = authority.persistence
    response = await owner.dispatch({"id": 1, "method": "session.mutate", "params": {
        "session_id": sid, "request_id": "delete", "expected_revision": 0, "expected_generation": 0,
        "operation": "delete", "payload": {},
    }})
    assert "result" in response, response
    assert store.runtime.retired_session(sid)
    assert sid not in authority.sessions

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="gateway.session_local_recovery"):
        for _ in range(3):
            error = await asyncio.to_thread(deliver_to_local_chat, store.scope.profile_dir, sid, "scheduled result")
            assert error and "destination no longer exists" in error
    assert not any("receipt refused" in record.getMessage() for record in caplog.records)
    assert store.sessions.get(sid) is None
    assert sid not in authority.sessions


@pytest.mark.asyncio
async def test_cron_restores_unmounted_chat_and_appends_the_result(local_chat):
    authority, _, sid = local_chat
    store = authority.persistence
    retire_live_sessions(authority, [sid])  # A restart leaves the stored chat intact.
    assert sid not in authority.sessions
    assert not store.runtime.retired_session(sid)

    error = await asyncio.to_thread(deliver_to_local_chat, store.scope.profile_dir, sid, "scheduled result")
    assert error is None
    await async_wait_until(
        lambda: any("scheduled result" in str(row["content"]) for row in transcript_rows(store, sid)),
        timeout=10, what="cron note in the original chat",
    )
    if task := authority.sessions[sid].task:
        await asyncio.wait_for(task, timeout=10)
