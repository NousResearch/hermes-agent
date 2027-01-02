"""RT-37 (#140385): a Desktop prompt on a session whose gateway owner is running a turn (a Bot Chat
delivery) is admitted into the OWNER's durable FIFO and runs after that turn, exactly once. It is not
refused ``SESSION_NOT_OWNED``, nothing runs in the legacy backend, and the Desktop gets a queued
receipt, then the owner's start and completion for that admission.

Real: the store, the gateway turn's started admission (``admissions.admit`` +
``admissions.claim``), the legacy ``prompt.submit`` and its ledger gate, and the owner
(``SessionAuthority`` + ``AuthorityConnection``: attach, admission, claim stamp, settlement and
publication). Replaced: only the owner's discovery and socket dial (``owner_forward.discover_owner`` /
``connect_owner``), by an in-process client speaking to the same ``AuthorityConnection``."""
import asyncio
import contextlib
from types import SimpleNamespace

import pytest

from persistence_assembly import open_persistence, profile_scope
from tui_gateway import server
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tests.waiting import wait_until


class _OwnerClient:
    """``GatewayClient``'s surface (``rpc`` + ``events``) over a real ``AuthorityConnection``."""

    def __init__(self, authority):
        from gateway.session_controls import AuthorityConnection
        self.loop, self.events = asyncio.get_running_loop(), asyncio.Queue()
        self.conn = AuthorityConnection(authority, self, {"user_id": "desktop"})

    def write(self, frame):  # the owner's fanout to this socket
        self.loop.call_soon_threadsafe(self.events.put_nowait, frame)
        return True

    def close(self):
        return None

    async def rpc(self, method, **params):
        reply = await self.conn.dispatch({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
        if "error" in reply:
            from hermes_cli.gateway_client import rpc_error
            raise rpc_error(reply["error"])
        return reply["result"]


def _legacy(monkeypatch, db):
    monkeypatch.setattr(server, "_get_db", lambda: db)
    for name in ("_schedule_agent_build", "_schedule_session_cap_enforcement", "_register_session_cwd",
                 "_start_agent_build"):
        monkeypatch.setattr(server, name, lambda *_a, **_k: None)
    monkeypatch.setattr(server, "_restart_completed_failed_agent_build", lambda *_a: False)
    turns, emitted = [], []
    monkeypatch.setattr(server, "_run_after_agent_ready", lambda *a: turns.append(a[1]))
    monkeypatch.setattr(server, "_emit", lambda event, sid, payload=None: emitted.append((event, sid, payload)) or True)
    created = server.handle_request({"id": "c", "method": "session.create", "params": {"source": "desktop"}})
    return created["result"]["session_id"], created["result"]["stored_session_id"], turns, emitted


def _owner(monkeypatch, db, key, epoch):
    from gateway.session_authority import LiveSession, SessionAuthority
    authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id="owned", instance_id="gateway",
                                 epoch=epoch, persistence=storage_handle(db.scope.profile_dir))
    authority.sessions[key] = LiveSession(SimpleNamespace(platform=None, user_id="desktop"), "route")
    monkeypatch.setattr(authority, "_schedule", lambda ref: None)  # the test drives the FIFO
    try:
        from tui_gateway import owner_forward
    except ImportError:  # main: no forwarder; the submit is refused and the assertions below fail
        return authority

    @contextlib.asynccontextmanager
    async def connect(_home, endpoint):
        assert endpoint == "ready-owner"
        yield _OwnerClient(authority)
    monkeypatch.setattr(owner_forward, "discover_owner", lambda _home: "ready-owner")
    monkeypatch.setattr(owner_forward, "connect_owner", connect)
    return authority


def test_desktop_prompt_during_a_gateway_turn_runs_after_it_in_the_owner_fifo(monkeypatch, tmp_path):
    db = open_persistence(profile_scope(home=tmp_path))
    sid, key, turns, emitted = _legacy(monkeypatch, db)
    try:
        seed_session(db, key, "test")
        epoch = db.runtime.begin_epoch(instance_id="gateway")
        # The gateway is running a Bot Chat delivery on this session.
        bot, _ = db.admissions.admit(epoch=epoch, principal_id="bot", session_id=key, request_id="dm-1",
                                     payload={"text": "a message_agent DM"})
        claimed = db.admissions.claim(epoch=epoch, session_id=key)
        assert claimed.admission_id == bot.admission_id
        authority = _owner(monkeypatch, db, key, epoch)

        reply = server.handle_request({"id": "p", "method": "prompt.submit",
                                       "params": {"session_id": sid, "text": "my own question"}})

        assert "error" not in reply, reply  # main: 4090 SESSION_NOT_OWNED
        assert reply["result"]["status"] == "queued" and reply["result"]["forwarded"] is True
        assert turns == [] and conversation(db, key) == []  # nothing ran here
        rows = db.admissions.list(session_id=key)
        assert [(r.principal_id, r.status) for r in rows] == [("bot", "started"), (rows[1].principal_id, "queued")]
        mine = rows[1]
        assert mine.admission_id == reply["result"]["admission_id"] and mine.payload["text"] == "my own question"
        # Queued, not a failed turn: the Desktop's pending-submission card, never an ``error``.
        wait_until(lambda: any(e == "session.info" for e, *_ in emitted), timeout=10)
        pending = next(p for e, _s, p in emitted if e == "session.info")["pending_submissions"]
        assert pending == [{"admission_id": mine.admission_id, "status": "queued", "user": "my own question",
                            "input_id": mine.request_id}]
        assert not any(e == "error" for e, *_ in emitted)

        # The gateway turn ends; the owner's FIFO runs the prompt next, exactly once.
        assert db.admissions.claim(epoch=epoch, session_id=key) is None  # behind the running turn
        db.admissions.settle(epoch=epoch, admission_id=bot.admission_id, generation=claimed.generation,
                             outcome="completed")
        from gateway.session_authority import admission_row
        row = admission_row(db.admissions.claim(epoch=epoch, session_id=key))
        assert row["admission_id"] == mine.admission_id
        assert db.admissions.claim(epoch=epoch, session_id=key) is None
        from gateway.session_contract import SessionRef
        from gateway.session_settlement_recovery import commit_and_publish
        ref, live = SessionRef("owned", key), authority.sessions[key]
        authority._stamp_claim(ref, live, row)
        with live.event_stream.lock:
            authority.executing.pop(key, None)
        commit_and_publish(authority, live, ref, row, "THE ANSWER", "completed", None, {})

        wait_until(lambda: any(e == "message.complete" for e, *_ in emitted), timeout=10)
        relayed = [(e, p) for e, s, p in emitted if s == sid and e.startswith("message.")]
        assert relayed[0][0] == "message.start"
        assert relayed[-1] == ("message.complete", {"text": "THE ANSWER", "status": "complete"})
        assert [p["pending_submissions"] for e, _s, p in emitted if e == "session.info"][-1] == []
        assert [r.status for r in db.admissions.list(session_id=key, pending_only=False)] == [
            "terminal", "terminal"]
    finally:
        server._sessions.pop(sid, None)
        db.close()


def test_a_forwarded_prompt_run_in_one_turn_with_a_notice_still_completes(monkeypatch, tmp_path):
    """The owner merges queued notices and this prompt into one execution
    (``gateway.session_queue_batch``) whose frames name only the head, the notice. The Desktop must
    still get the reply when that turn ends, not wait out ``RELAY_TIMEOUT_S``; the bot turn that ended
    before it settles nothing here."""
    from gateway import session_queue_batch
    from gateway.config import Platform
    from gateway.session_authority import admission_row
    from gateway.session_contract import SessionRef
    from gateway.session_settlement_recovery import commit_and_publish
    db = open_persistence(profile_scope(home=tmp_path))
    sid, key, turns, emitted = _legacy(monkeypatch, db)
    try:
        seed_session(db, key, "test")
        epoch = db.runtime.begin_epoch(instance_id="gateway")
        db.admissions.admit(epoch=epoch, principal_id="bot", session_id=key, request_id="dm-1",
                            payload={"text": "a message_agent DM"})
        bot = admission_row(db.admissions.claim(epoch=epoch, session_id=key))
        db.admissions.admit(epoch=epoch, principal_id="automation:x", session_id=key, request_id="n", payload={
            "text": "[ASYNC DELEGATION BATCH COMPLETE]", "local_automation_v1": {
                "identity": '["async_delegation","d",""]', "display_kind": "async_delegation_complete",
                "display_text": "Delegation finished"}})
        authority = _owner(monkeypatch, db, key, epoch)
        reply = server.handle_request({"id": "p", "method": "prompt.submit",
                                       "params": {"session_id": sid, "text": "my own question"}})
        assert reply["result"]["forwarded"] is True, reply
        ref, live = SessionRef("owned", key), authority.sessions[key]

        def run(row, text):
            authority._stamp_claim(ref, live, row)
            with live.event_stream.lock:
                authority.executing.pop(key, None)
            commit_and_publish(authority, live, ref, row, text, "completed", None, {})

        run(bot, "THE BOT'S ANSWER")

        async def valid(*_args, **_kw):
            return None
        monkeypatch.setattr(session_queue_batch, "_validate", valid)
        local = SimpleNamespace(source=SimpleNamespace(platform=Platform.LOCAL), held_requests=set(),
                                hold_successors={}, subscribers={"viewer": 1}, parked=set())
        queued = [admission_row(r) for r in db.admissions.list(session_id=key)]
        batch = asyncio.run(session_queue_batch.ready_batch(None, None, local, queued))
        assert [r["admission_id"] for r in batch][1:] == [reply["result"]["admission_id"]]  # behind the notice
        claimed = db.admissions.claim(epoch=epoch, session_id=key, head=batch[0]["admission_id"],
                                      batch=(batch[1]["admission_id"],))
        run(session_queue_batch.compile_claim(admission_row(claimed), batch), "THE ANSWER")

        wait_until(lambda: any(e == "message.complete" for e, *_ in emitted), timeout=10)
        assert [p for e, s, p in emitted if s == sid and e == "message.complete"] == [
            {"text": "THE ANSWER", "status": "complete"}]
        assert turns == []
    finally:
        (server._sessions.pop(sid, None) or {})["_finalized"] = True  # let a stuck relay go
        db.close()


def test_a_turn_run_ahead_never_answers_for_a_forwarded_prompt_already_settled():
    """A relay reading behind: the prompt's own turn (generation 2) ended before the relay read the
    completion of the turn ahead of it (generation 1). Its receipt is terminal, the reply is not that one."""
    from tui_gateway import owner_forward
    emitted = []
    relay = owner_forward._Relay("ui", {}, "key", None, None, "hi", lambda *a: emitted.append(a))

    async def scenario():
        async def rpc(_method, **_params):
            return {"status": "terminal", "outcome": "completed", "execution_generation": 2}
        client = SimpleNamespace(events=asyncio.Queue(), rpc=rpc)
        for admission, generation, text in (("ahead", 1, "THEIRS"), ("mine", 2, "MINE")):
            client.events.put_nowait({"params": {
                "type": "message.complete", "session_id": "key", "admission_id": admission,
                "execution_generation": generation, "payload": {"text": text, "status": "complete"}}})
        await asyncio.wait_for(relay._relay(client, "mine"), 5)

    asyncio.run(scenario())
    assert emitted == [("message.complete", "ui", {"text": "MINE", "status": "complete"})]


def test_outcome_unknown_work_is_still_refused_and_never_forwarded(monkeypatch, tmp_path):
    """Only Discard resolves an ``unknown`` admission: a prompt is never queued past it."""
    db = open_persistence(profile_scope(home=tmp_path))
    sid, key, turns, _emitted = _legacy(monkeypatch, db)
    try:
        seed_session(db, key, "test")
        first = db.runtime.begin_epoch(instance_id="gateway-1")
        db.admissions.admit(epoch=first, principal_id="bot", session_id=key, request_id="dm-1",
                            payload={"text": "lost?"})
        db.admissions.claim(epoch=first, session_id=key)
        epoch = db.runtime.begin_epoch(instance_id="gateway-2")
        db.admissions.recover(epoch=epoch)
        _owner(monkeypatch, db, key, epoch)
        reply = server.handle_request({"id": "p", "method": "prompt.submit",
                                       "params": {"session_id": sid, "text": "hi"}})
        assert reply["error"]["code"] == 4090 and reply["error"]["data"] == {"reason": "SESSION_NOT_OWNED"}
        assert len(db.admissions.list(session_id=key)) == 1 and turns == []
    finally:
        server._sessions.pop(sid, None)
        db.close()


def test_a_closed_desktop_session_releases_its_relay_without_an_owner_frame(monkeypatch):
    """The relay re-checked ``_finalized`` only when an owner frame arrived, so a closed Desktop session
    held the relay thread and its owner socket until the owner's next frame (up to RELAY_TIMEOUT_S)."""
    from tui_gateway import owner_forward
    monkeypatch.setattr(owner_forward, "RELAY_FINALIZE_POLL_S", 0.05, raising=False)
    session, emitted = {}, []
    relay = owner_forward._Relay("ui", session, "key", None, None, "hi", lambda *a: emitted.append(a))

    async def scenario():
        client = SimpleNamespace(events=asyncio.Queue())  # the owner sends nothing more
        task = asyncio.create_task(relay._relay(client, "a1"))
        await asyncio.sleep(0)
        session["_finalized"] = True
        done, _ = await asyncio.wait({task}, timeout=2)
        task.cancel()
        return task in done

    assert asyncio.run(scenario()), "the relay kept its owner socket after the Desktop session closed"
    assert emitted == []  # a closed session gets no synthetic completion


def test_an_unconfirmed_forward_is_never_reported_as_not_sent(monkeypatch, tmp_path):
    """The owner's receipt timed out but the relay keeps going, so the prompt may already sit in the
    owner's FIFO: the refusal says to check the chat, with a reason the client never offers Retry for
    (a retry would admit a second copy under a fresh submission id)."""
    db = open_persistence(profile_scope(home=tmp_path))
    sid, key, turns, _emitted = _legacy(monkeypatch, db)
    try:
        seed_session(db, key, "test")
        epoch = db.runtime.begin_epoch(instance_id="gateway")
        db.admissions.admit(epoch=epoch, principal_id="bot", session_id=key, request_id="dm-1",
                            payload={"text": "a DM"})
        db.admissions.claim(epoch=epoch, session_id=key)
        _owner(monkeypatch, db, key, epoch)
        from tui_gateway import owner_forward
        monkeypatch.setattr(owner_forward, "ADMIT_TIMEOUT_S", 0)
        hold = asyncio.Event()

        @contextlib.asynccontextmanager
        async def slow(_home, _endpoint):
            await asyncio.wait_for(hold.wait(), 5)  # the owner never answers inside the admit wait
            yield
        monkeypatch.setattr(owner_forward, "connect_owner", slow)
        reply = server.handle_request({"id": "p", "method": "prompt.submit",
                                       "params": {"session_id": sid, "text": "hi"}})
        assert reply["error"]["code"] == 4090
        assert reply["error"]["data"] == {"reason": "SESSION_OWNER_UNCONFIRMED"}
        message = reply["error"]["message"]
        assert "Nothing was sent" not in message and "check the chat" in message
        assert turns == []
    finally:
        server._sessions.pop(sid, None)
        db.close()


def test_a_receipt_lost_after_the_owner_queued_it_is_unconfirmed_not_resendable(monkeypatch, tmp_path):
    """The owner COMMITS the forwarded admission, then its socket drops before the receipt reaches
    serve (a gateway restart mid-forward). The prompt sits in the owner's durable FIFO and survives
    the restart, so "Nothing was sent. Send it again" would run a second copy: the answer is
    SESSION_OWNER_UNCONFIRMED (check the chat, no Retry). Wire-level: a real loopback websockets
    server runs the real ``AuthorityConnection``; the relay uses the real ``GatewayClient``."""
    import json
    from gateway.session_controls import AuthorityConnection
    from hermes_cli.gateway_client import GatewayClient
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve
    from tui_gateway import owner_forward

    db = open_persistence(profile_scope(home=tmp_path))
    sid, key, turns, _emitted = _legacy(monkeypatch, db)
    try:
        seed_session(db, key, "test")
        epoch = db.runtime.begin_epoch(instance_id="gateway")
        db.admissions.admit(epoch=epoch, principal_id="bot", session_id=key, request_id="dm-1",
                            payload={"text": "a DM"})
        db.admissions.claim(epoch=epoch, session_id=key)
        authority = _owner(monkeypatch, db, key, epoch)
        seen = []

        @contextlib.asynccontextmanager
        async def wire_owner(_home, _endpoint):
            loop = asyncio.get_running_loop()

            async def handler(ws):
                class _Socket:
                    def write(self, frame):
                        loop.call_soon_threadsafe(lambda: asyncio.ensure_future(ws.send(json.dumps(frame))))
                        return True

                    def close(self):
                        return None
                conn = AuthorityConnection(authority, _Socket(), {"user_id": "desktop"})
                async for raw in ws:
                    request = json.loads(raw)
                    reply = await conn.dispatch(request)
                    seen.append(request["method"])
                    if request["method"] == "prompt.submit":
                        await ws.close()  # the gateway restarts after the admission committed
                        return
                    await ws.send(json.dumps(reply))
            async with serve(handler, "127.0.0.1", 0) as listener:
                port = listener.sockets[0].getsockname()[1]
                async with connect(f"ws://127.0.0.1:{port}", proxy=None) as ws:
                    async with GatewayClient(ws) as client:
                        yield client
        monkeypatch.setattr(owner_forward, "connect_owner", wire_owner)

        reply = server.handle_request({"id": "p", "method": "prompt.submit",
                                       "params": {"session_id": sid, "text": "my question"}})
        mine = [row for row in db.admissions.list(session_id=key)
                if row.payload.get("text") == "my question"]
        assert seen == ["session.resume", "prompt.submit"] and len(mine) == 1  # the owner holds it
        db.admissions.recover(epoch=db.runtime.begin_epoch(instance_id="gateway-2"))
        after = {row.admission_id: row.status for row in db.admissions.list(session_id=key)}
        assert after[mine[0].admission_id] == "queued"  # it survives the restart and will run
        assert reply["error"]["code"] == 4090
        assert reply["error"]["data"] == {"reason": "SESSION_OWNER_UNCONFIRMED"}
        message = reply["error"]["message"]
        assert "Nothing was sent" not in message and "check the chat" in message
        assert turns == []
    finally:
        server._sessions.pop(sid, None)
        db.close()


def test_an_owner_error_after_its_commit_is_unconfirmed_not_resendable(monkeypatch, tmp_path):
    """The owner publishes its pending list AFTER the durable write, and a SQLite error there reaches
    serve as a structured ``storage_unavailable``, the same answer a refused write gets. The prompt is
    in the owner's FIFO and survives a restart, so "Nothing was sent. Send it again" would queue a
    second copy under a fresh submission id: only a refusal raised before the write may say so."""
    import sqlite3
    db = open_persistence(profile_scope(home=tmp_path))
    sid, key, turns, _emitted = _legacy(monkeypatch, db)
    try:
        seed_session(db, key, "test")
        epoch = db.runtime.begin_epoch(instance_id="gateway")
        db.admissions.admit(epoch=epoch, principal_id="bot", session_id=key, request_id="dm-1",
                            payload={"text": "a DM"})
        db.admissions.claim(epoch=epoch, session_id=key)
        authority = _owner(monkeypatch, db, key, epoch)
        publish, failed = authority._publish_pending, []

        def publish_fails_once(ref):  # the admission's publication, after its commit
            if not failed:
                failed.append(ref)
                raise sqlite3.OperationalError("disk I/O error")
            return publish(ref)
        monkeypatch.setattr(authority, "_publish_pending", publish_fails_once)

        reply = server.handle_request({"id": "p", "method": "prompt.submit",
                                       "params": {"session_id": sid, "text": "my question"}})
        mine = [row for row in db.admissions.list(session_id=key)
                if row.payload.get("text") == "my question"]
        assert failed and len(mine) == 1  # the owner holds it
        db.admissions.recover(epoch=db.runtime.begin_epoch(instance_id="gateway-2"))
        after = {row.admission_id: row.status for row in db.admissions.list(session_id=key)}
        assert after[mine[0].admission_id] == "queued"  # it survives the restart and will run
        assert reply["error"]["code"] == 4090
        assert reply["error"]["data"] == {"reason": "SESSION_OWNER_UNCONFIRMED"}
        message = reply["error"]["message"]
        assert "Nothing was sent" not in message and "check the chat" in message
        assert turns == []
    finally:
        server._sessions.pop(sid, None)
        db.close()


@pytest.mark.parametrize("case", ["owner_refused", "owner_queue_full", "rewind"])
def test_a_prompt_the_owner_cannot_queue_is_refused_with_why_and_when(monkeypatch, tmp_path, case):
    """Where admission is impossible the refusal names why and says to send when the turn ends,
    with a transient reason (not SESSION_NOT_OWNED, whose card offers a new chat)."""
    db = open_persistence(profile_scope(home=tmp_path))
    sid, key, turns, _emitted = _legacy(monkeypatch, db)
    try:
        seed_session(db, key, "test")
        epoch = db.runtime.begin_epoch(instance_id="gateway")
        db.admissions.admit(epoch=epoch, principal_id="bot", session_id=key, request_id="dm-1",
                            payload={"text": "a DM"})
        db.admissions.claim(epoch=epoch, session_id=key)
        params = {"session_id": sid, "text": "hi"}
        _owner(monkeypatch, db, key, epoch)
        if case == "owner_refused":
            from tui_gateway import owner_forward

            @contextlib.asynccontextmanager
            async def refused(_home, _endpoint):
                raise owner_forward.OwnerUnavailable("the gateway answered with another protocol")
                yield
            monkeypatch.setattr(owner_forward, "connect_owner", refused)
        elif case == "owner_queue_full":
            # Sent, and refused by the owner's ledger inside its write: nothing was queued.
            from persistence.sqlite.authority import _admission_store
            monkeypatch.setattr(_admission_store, "ADMISSION_QUEUE_MAX", 0)
        else:
            params.update(truncate_before_user_ordinal=0, confirm_truncate=True)
        reply = server.handle_request({"id": "p", "method": "prompt.submit", "params": params})
        assert reply["error"]["code"] == 4090 and reply["error"]["data"] == {"reason": "SESSION_OWNER_BUSY"}
        message = reply["error"]["message"]
        assert "when the current turn ends" in message and "Nothing was sent" in message
        assert {"owner_refused": "another protocol", "owner_queue_full": "the gateway refused it",
                "rewind": "rewind"}[case] in message
        assert len(db.admissions.list(session_id=key)) == 1 and turns == []
    finally:
        server._sessions.pop(sid, None)
        db.close()


def test_a_refused_image_send_does_not_wedge_later_text_sends(monkeypatch, tmp_path):
    """RT-37c live finding: an image send refused during a gateway turn left the image staged in the
    legacy session, so every later text-only send was refused as "a rewind or attachment" too."""
    db = open_persistence(profile_scope(home=tmp_path))
    sid, key, turns, _emitted = _legacy(monkeypatch, db)
    try:
        seed_session(db, key, "test")
        epoch = db.runtime.begin_epoch(instance_id="gateway")
        first, _ = db.admissions.admit(epoch=epoch, principal_id="bot", session_id=key, request_id="dm-1",
                                       payload={"text": "a DM"})
        claimed = db.admissions.claim(epoch=epoch, session_id=key)
        _owner(monkeypatch, db, key, epoch)
        image = tmp_path / "red.png"
        image.write_bytes(b"\x89PNG\r\n\x1a\n")
        server._sessions[sid]["attached_images"] = [str(image)]  # what image.attach stages

        refused = server.handle_request({"id": "i", "method": "prompt.submit",
                                         "params": {"session_id": sid, "text": "look at this"}})
        assert refused["error"]["data"] == {"reason": "SESSION_OWNER_BUSY"}
        assert "image" in refused["error"]["message"] and "removed" in refused["error"]["message"]  # never silent
        assert server._sessions[sid]["attached_images"] == []

        # The bot turn ends and the next one starts; the user types a plain follow-up.
        db.admissions.settle(epoch=epoch, admission_id=first.admission_id, generation=claimed.generation,
                             outcome="completed")
        db.admissions.admit(epoch=epoch, principal_id="bot", session_id=key, request_id="dm-2",
                            payload={"text": "another DM"})
        db.admissions.claim(epoch=epoch, session_id=key)
        reply = server.handle_request({"id": "t", "method": "prompt.submit",
                                       "params": {"session_id": sid, "text": "just text"}})

        assert "error" not in reply, reply  # before: 4090 "a rewind or attachment cannot join its queue"
        assert reply["result"]["forwarded"] is True and turns == []
    finally:
        server._sessions.pop(sid, None)
        db.close()
