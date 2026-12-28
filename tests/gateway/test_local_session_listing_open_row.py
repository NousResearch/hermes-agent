"""A local chat whose viewer vanished stays in ``session.list`` once it leaves memory with its row open.

After the viewer is gone a background result runs as the chat's turn, which reopens the row, and the chat
idles out of memory with no new ``ended_at``: neither the live nor the stored scope offered it.
"""
import asyncio
from types import SimpleNamespace

import pytest

from tests.fixtures.storage_read import session_row


@pytest.mark.asyncio
@pytest.mark.usefixtures("authority_cwd_in_tmp")
async def test_a_chat_retired_with_its_row_open_is_listed_once_and_resumes(tmp_path, monkeypatch):
    from gateway import session_local_recovery
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session
    from gateway.session_retirement import retire_idle
    from gateway.session_viewer_close import _physical_target
    from persistence_assembly import open_persistence, profile_scope

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = open_persistence(profile_scope(home=tmp_path))
    authority = await initialize_session_authority(
        GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions")), profile_id="default",
        instance_id="owner", persistence=db)
    client = AuthorityConnection(authority, SimpleNamespace(write=lambda frame: None), {
        "provider": "local", "user_id": "owner", "profile_id": "default", "instance_id": "owner"})

    async def call(method, **params):
        reply = await client.dispatch({"id": 1, "method": method, "params": params})
        assert "result" in reply, reply
        return reply["result"]

    async def listed():
        return [[row["id"] for row in (await call("session.list", scope=scope))["sessions"]]
                for scope in ("live", "stored")]

    try:
        lost, hidden, held = [create_local_session(authority, client.actor, dict(
            request_id=name, source="tui", model="fixture", toolsets=[])).session_id
            for name in ("lost", "hidden", "held")]
        db.sessions.set_hidden(hidden, True)
        for sid in (lost, hidden):
            assert retire_idle(authority, sid, authority.sessions[sid], _physical_target(authority, sid))
        # Open and not in memory, but this gateway never let it go: another owner may still hold it.
        del authority.sessions[held]
        assert session_row(db, lost)["ended_at"] is None

        assert await listed() == [[], [lost]]

        # Resumed while the stored list is being read: the live reply came before it, so the stored one keeps it.
        loop, read_receipt = asyncio.get_running_loop(), session_local_recovery.restorable_receipt

        def resumed_meanwhile(owning, sid):
            receipt = read_receipt(owning, sid)
            if sid == lost:
                asyncio.run_coroutine_threadsafe(call("session.resume", session_id=lost), loop).result(30)
            return receipt

        with monkeypatch.context() as patched:
            patched.setattr(session_local_recovery, "restorable_receipt", resumed_meanwhile)
            assert await listed() == [[], [lost]]
        assert await listed() == [[lost], []]
    finally:
        await client.close()
        db.close()
