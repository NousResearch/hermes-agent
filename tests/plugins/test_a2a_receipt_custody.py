"""Receipt lifetimes. Only disposable, individually authorized loopback jobs; no model calls."""

import asyncio
from contextlib import asynccontextmanager
from http.client import IncompleteRead
import json
import multiprocessing
import os
from pathlib import Path
import secrets
import socket

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.a2a import protocol, receipts, tools
from plugins.platforms.a2a.adapter import A2AAdapter
from tests.plugins.test_a2a_late_receipt import _receiver


def _port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _ref(n, context="public-context"):
    return receipts.reference(f"public-request-{n}", context, f"public-message-{n}")


def _wire(port, key, ref, *, get=False):
    params = {"metadata": {receipts.EXT: ref}}
    if not get:
        params["metadata"][receipts.ISSUED] = receipts._now()  # receivers refuse unstamped receipt jobs
    if get:
        params["taskId"] = ref["taskId"]
    else:
        msg = protocol.text_message(
            protocol.ROLE_USER,
            "public job " + ref["requestId"],
            context_id=ref["contextId"],
        )
        msg["messageId"] = ref["messageId"]
        params["message"] = msg
    body = {
        "jsonrpc": "2.0",
        "method": "GetTask" if get else "SendMessage",
        "params": params,
        "id": protocol.new_task_id() if get else ref["requestId"],
    }
    result = tools._bound_post(
        f"http://127.0.0.1:{port}", body, {"Authorization": "Bearer " + key}, 8
    )
    return result if get else protocol.unwrap_send_message_response(result)


@asynccontextmanager
async def _adapter_at(home, monkeypatch, *, runner=None, handler=None):
    port, key = _port(), secrets.token_hex(16)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("A2A_PEER_TOKENS", "public:" + key)
    monkeypatch.setenv("A2A_TRUSTED_PEERS", "public")
    monkeypatch.setenv("A2A_REPLY_TIMEOUT", "1")
    adapter = A2AAdapter(PlatformConfig(enabled=True, extra={"port": port}))
    if runner is not None:
        adapter.gateway_runner = runner
        runner.adapters = {adapter.platform: adapter}
        runner._wire_adapter_handlers(adapter)
    else:
        assert handler is not None
        adapter.set_message_handler(handler)
    assert await adapter.connect()
    try:
        yield adapter, port, key
    finally:
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_competing_receipt_is_terminal_before_its_handler(
    monkeypatch, tmp_path, record_property
):
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_results import execution_result
    from tests.gateway.test_shared_busy_receive_loop import _statuses, _wait_for

    home = tmp_path / "gateway"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    runner = GatewayRunner(GatewayConfig())
    authority = await initialize_session_authority(
        runner, profile_id="default", instance_id="public-fixture"
    )
    entered, release = asyncio.Event(), asyncio.Event()
    effects = []
    one, two = _ref(1), _ref(2)

    # Replace only the model turn. Transport, runner, SQLite authority/admission FIFO,
    # processing hooks, final send and receipt store are the actual product code.
    async def harmless_turn(event, source, quick_key, run_generation):
        marker = "one" if one["requestId"] in event.text else "two"
        effects.append(marker)
        if marker == "one":
            entered.set()
            await release.wait()
        reply = "public answer " + marker
        live_result = execution_result.get()
        assert live_result is not None
        live_result["result"] = {"final_response": reply, "messages": []}
        return reply

    monkeypatch.setattr(runner, "_handle_message_with_agent", harmless_turn)

    def admissions():
        return list(_statuses(authority).values())

    async with _adapter_at(home, monkeypatch, runner=runner) as (adapter, port, key):
        first = asyncio.create_task(asyncio.to_thread(_wire, port, key, one))
        try:
            await asyncio.wait_for(entered.wait(), 12)
            assert admissions() == ["started"]
            original = receipts.lookup("in", one["requestId"], one["contextId"])
            answer = await asyncio.to_thread(_wire, port, key, two)
            state2, text2 = receipts.read_task(answer, two)
            seen = admissions()
            assert effects == ["one"]
            waiting = receipts.lookup("in", one["requestId"], one["contextId"])
            assert original is not None and waiting is not None
            assert (waiting["fingerprint"], waiting["message"], waiting["state"]) == (
                original["fingerprint"],
                one["messageId"],
                receipts.WORKING,
            )
        finally:
            release.set()
            await first
        await _wait_for(
            lambda: (
                not adapter._background_tasks
                and all(status == "terminal" for status in admissions())
            ),
            12,
        )
        final = await asyncio.to_thread(_wire, port, key, one, get=True)
        assert receipts.read_task(final, one) == (
            protocol.STATE_COMPLETED,
            "public answer one",
        )
        persisted = await asyncio.to_thread(_wire, port, key, two, get=True)
        record_property("second_state", state2)
        record_property("effects", ",".join(effects))
        record_property("admissions_while_held", ",".join(seen))
        assert state2 == protocol.STATE_REJECTED, (
            "busy receipt must be terminal before execution"
        )
        assert "busy" in text2.lower() and receipts.read_task(persisted, two) == (
            state2,
            text2,
        )
        assert seen == ["started"] and len(admissions()) == 1 and effects == ["one"]


def _receiver_process(home, port, key, ready, entered, release, stop, abandon):
    os.environ.update(
        HERMES_HOME=str(home),
        A2A_PEER_TOKENS="public:" + key,
        A2A_TRUSTED_PEERS="public",
        A2A_HOST="127.0.0.1",
        A2A_REPLY_TIMEOUT="1",
    )

    async def run():
        adapter = A2AAdapter(PlatformConfig(enabled=True, extra={"port": port}))

        async def job(event):
            with (home / "public-effects.txt").open("a") as f:
                f.write(event.message_id + "\n")
            entered.set()
            assert await asyncio.to_thread(release.wait, 25)
            return "public finished " + event.message_id

        adapter.set_message_handler(job)
        assert await adapter.connect()
        ready.set()
        assert await asyncio.to_thread(stop.wait, 35)
        if abandon:
            os._exit(
                0
            )  # this owned fixture process exits after its durable effect, before its answer
        await adapter.disconnect()

    asyncio.run(run())


def test_restart_settles_only_departed_owner_and_does_not_replay(
    tmp_path, record_property
):
    ctx = multiprocessing.get_context("spawn")
    key = secrets.token_hex(16)
    home = tmp_path / "receiver"
    home.mkdir()
    children = []

    def start(port, abandon=False):
        ready, entered, release, stop = (ctx.Event() for _ in range(4))
        p = ctx.Process(
            target=_receiver_process,
            args=(home, port, key, ready, entered, release, stop, abandon),
        )
        p.start()
        children.append((p, release, stop))
        assert ready.wait(15)
        return p, entered, release, stop

    gone, live = _ref("gone", "public-gone"), _ref("live", "public-live")
    dead_port, live_port = _port(), _port()
    try:
        p, effect, _, stop = start(dead_port, True)
        assert (
            receipts.read_task(_wire(dead_port, key, gone), gone)[0] == receipts.WORKING
            and effect.is_set()
        )
        _, live_effect, live_release, _ = start(live_port)
        assert (
            receipts.read_task(_wire(live_port, key, live), live)[0] == receipts.WORKING
            and live_effect.is_set()
        )
        stop.set()
        p.join(10)
        assert p.exitcode == 0
        start(dead_port)
        settled, note = receipts.read_task(_wire(dead_port, key, gone, get=True), gone)
        survivor = receipts.read_task(_wire(live_port, key, live, get=True), live)[0]
        live_release.set()
        import time

        end = time.monotonic() + 8
        complete, reply = None, None
        while time.monotonic() < end:
            complete, reply = receipts.read_task(
                _wire(live_port, key, live, get=True), live
            )
            if complete != receipts.WORKING:
                break
            time.sleep(0.02)
        assert (
            complete == protocol.STATE_COMPLETED
            and isinstance(reply, str)
            and reply.endswith(live["taskId"])
        )
        assert (home / "public-effects.txt").read_text().splitlines() == [
            gone["taskId"],
            live["taskId"],
        ]
        record_property("departed", settled)
        record_property("survivor_at_restart", survivor)
        record_property("handler_effects", 2)
        assert (
            settled == protocol.STATE_FAILED
            and "unknown" in note.lower()
            and "not replayed" in note.lower()
        )
        assert survivor == receipts.WORKING
    finally:
        for p, r, s in children:
            if p.is_alive():
                r.set()
                s.set()
        for p, r, s in children:
            p.join(10)
            assert p.exitcode == 0


@pytest.mark.parametrize("fault", ["journal-write", "short-read", "eof-after-json"])
def test_post_submit_uncertainty_keeps_original_reference(
    tmp_path, monkeypatch, record_property, fault
):
    sender = tmp_path / "sender"
    sender.mkdir()
    receiver = tmp_path / "receiver"
    receiver.mkdir()
    port, key = _port(), secrets.token_hex(16)
    url = f"http://127.0.0.1:{port}"
    (sender / "config.yaml").write_text(
        json.dumps(
            {
                "a2a_agents": {
                    "fixture": {"url": url, "auth": {"type": "bearer", "token": key}}
                }
            }
        )
    )
    monkeypatch.setenv("HERMES_HOME", str(sender))
    ctx = "public-client"
    requests = []
    original = tools._bound_post
    incomplete = []
    with _receiver(
        receiver, port, key, secrets.token_hex(16), short_response=None if fault == "journal-write" else fault
    ) as (_, release, finished):
        release.set()

        def submit(endpoint, body, headers, timeout):
            if body["method"] != "SendMessage":
                return original(endpoint, body, headers, timeout)
            requests.append(body["id"])
            if fault == "journal-write":
                result = original(endpoint, body, headers, timeout)
                # A real failing final UPDATE in the sender's disposable journal, after peer acceptance.
                with receipts.database(create=True) as db:
                    assert db is not None
                    db.execute(
                        "CREATE TRIGGER fixture_write BEFORE UPDATE ON receipts WHEN OLD.side='out' "
                        "BEGIN SELECT RAISE(ABORT,'fixture write unavailable'); END"
                    )
                return result
            try:
                return original(endpoint, body, headers, timeout)
            except IncompleteRead as exc:
                incomplete.append((len(exc.partial), exc.expected))
                raise

        monkeypatch.setattr(tools, "_bound_post", submit)
        reply = tools.a2a_call(
            {"agent": "fixture", "message": "public job", "context_id": ctx}
        )
        assert finished.wait(10) and len(requests) == 1
        if fault == "journal-write":
            with receipts.database(create=True) as db:
                assert db is not None
                db.execute("DROP TRIGGER fixture_write")
        (request,) = requests
        recovered = tools.a2a_history({"context_id": ctx, "request_id": request})
        assert "public-result:" in recovered and protocol.STATE_COMPLETED in recovered
        assert len(
            (receiver / "effects").read_text().splitlines()
        ) == 1 and requests == [request]
        record_property("sends", 1)
        record_property("handler_effects", 1)
        assert "unverified" in reply.lower() and "do not resend" in reply.lower(), (
            "uncertainty must not be a definite failure"
        )
        assert (
            "a2a_history(" in reply
            and ctx in reply
            and request in reply
            and "completed]" not in reply.lower()
        )
        if fault != "journal-write":
            assert len(incomplete) == 1
            record_property("wire_eof", fault)


@pytest.mark.asyncio
async def test_journal_expires_text_not_fences_and_refuses_new_jobs_at_capacity(
    tmp_path, monkeypatch, record_property
):
    clock = [1700000000]
    effects = []
    monkeypatch.setattr(receipts, "_now", lambda: clock[0], raising=False)
    monkeypatch.setattr(receipts, "RETENTION_SECONDS", 5, raising=False)
    monkeypatch.setattr(receipts, "ROUTE_CAP", 2, raising=False)

    async def job(event):
        effects.append(event.message_id)
        return "public response " + event.message_id

    one, two, three = (_ref(n) for n in (1, 2, 3))
    async with _adapter_at(tmp_path, monkeypatch, handler=job) as (adapter, port, key):

        def send(ref, **args):
            return asyncio.to_thread(_wire, port, key, ref, **args)

        state, text = receipts.read_task(await send(one), one)
        assert state == protocol.STATE_COMPLETED and text.endswith(one["taskId"])
        clock[0] += 6
        adapter._fail_orphans_once()  # existing maintenance tick, not a new scheduler
        with receipts.database() as db:
            assert db is not None
            row = db.execute(
                "SELECT text,fingerprint FROM receipts WHERE side='in' AND request=?",
                (one["requestId"],),
            ).fetchone()
        duplicate = await send(one)
        readback = await send(one, get=True)
        assert effects == [one["taskId"]]
        assert receipts.read_task(await send(two), two)[0] == protocol.STATE_COMPLETED
        at_cap = await send(three)
        state3, reason = receipts.read_task(at_cap, three)
        with receipts.database() as db:
            assert db is not None
            count = db.execute(
                "SELECT count(*) FROM receipts WHERE side='in'"
            ).fetchone()[0]
        record_property("handler_effects", len(effects))
        record_property("stored_rows", count)
        record_property("capacity_state", state3)
        assert row["text"] == "" and row["fingerprint"], (
            "expired result content still stored or ID fence lost"
        )
        for packet in (duplicate, readback):
            assert packet["metadata"].get(
                "resultTextExpired"
            ) is True and not packet.get("artifacts")
            assert (
                "public response" not in json.dumps(packet)
                and packet["id"] == one["taskId"]
            )
        assert state3 == protocol.STATE_REJECTED and "capacity" in reason.lower()
        assert count == 2 and effects == [one["taskId"], two["taskId"]]
        # Capacity cannot invalidate a fence, even after the wall clock is set back.
        clock[0] -= 6
        with pytest.raises(receipts.ExpiredResult) as expired:
            receipts.read_task(await send(one), one)
        assert expired.value.state == protocol.STATE_COMPLETED and effects == [
            one["taskId"],
            two["taskId"],
        ]
