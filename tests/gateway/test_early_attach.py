"""Local clients attach while a chat platform is still logging in; what the start owes a chat still comes first.

A real gateway start with its real control socket and session API, one platform whose login the test holds, and
real client sockets. Only the platform and the model turn are stand-ins.
"""

import asyncio
import contextlib
import json

import httpx
import pytest

from gateway.config import GatewayConfig, HomeChannel, Platform, PlatformConfig
from gateway.platform_registry import PlatformEntry, platform_registry
from gateway.platforms.base import BasePlatformAdapter, SendResult
from tests.waiting import async_wait_until

SLOW = "slowlogin"


class _SlowLogin(BasePlatformAdapter):
    login: asyncio.Event
    sent: list

    def __init__(self, config):
        super().__init__(config, Platform(SLOW))

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        await _SlowLogin.login.wait()
        self._mark_connected()
        return True

    async def disconnect(self) -> None:
        self._mark_disconnected()

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        _SlowLogin.sent.append(content)
        return SendResult(success=True, message_id=str(len(_SlowLogin.sent)))

    async def get_chat_info(self, chat_id):
        return {"id": chat_id, "type": "dm"}


@contextlib.asynccontextmanager
async def _starting(monkeypatch, *, prepare=None):
    """A gateway whose start waits for the login, after its local API answers."""
    from gateway.control_socket import GatewayControlServer
    from gateway.run import GatewayRunner
    from gateway.run_runtime import initialize_gateway_runtime
    from gateway.run_runtime_listener import start_gateway_runtime_api
    from gateway.runtime_ownership import process_ownership
    from hermes_constants import get_hermes_home

    _SlowLogin.login, _SlowLogin.sent = asyncio.Event(), []
    monkeypatch.setitem(platform_registry._entries, SLOW, PlatformEntry(
        name=SLOW, label="Slow", adapter_factory=_SlowLogin, check_fn=lambda: True, source="plugin"))
    slow = Platform(SLOW)
    home = get_hermes_home()
    process_ownership.reserve([home])
    runner = GatewayRunner(GatewayConfig(platforms={slow: PlatformConfig(
        enabled=True, token="t", home_channel=HomeChannel(platform=slow, chat_id="home", name="Home"))}))
    turns = []

    async def turn(event, *_a, **_k):
        turns.append(event.text)
        return "answer"

    monkeypatch.setattr(runner, "_handle_message", turn)
    start = None
    try:
        await initialize_gateway_runtime(runner)
        runner.session_control_server = GatewayControlServer()
        assert await runner.session_control_server.start()
        await start_gateway_runtime_api(runner)
        if prepare is not None:
            await prepare(runner)
        start = asyncio.create_task(runner.start())
        yield runner, start, turns
    finally:
        _SlowLogin.login.set()
        await runner.stop()
        if start is not None:
            await asyncio.gather(start, return_exceptions=True)
        await runner.session_control_server.stop()
        process_ownership.close()


@contextlib.asynccontextmanager
async def _client(runner):
    from hermes_cli.gateway_client import GatewayClient, gateway_ws_target
    from websockets.asyncio.client import connect
    from types import SimpleNamespace
    store = runner.session_ticket_store
    ticket = store.mint(profile_id=next(iter(store.profile_ids)), subject="uid:test", purpose="interactive")
    url, protocols = gateway_ws_target(SimpleNamespace(api_origin=runner.session_api.api_origin), ticket)
    async with connect(url, subprotocols=protocols, proxy=None) as ws, GatewayClient(ws) as client:
        yield client


async def _chat(client):
    return (await client.rpc("session.create", request_id="new", source="cli"))["stored_session_id"]


async def _attachable(runner):
    await async_wait_until(lambda: "early_attach" in runner.session_runtime_descriptor)


async def _reread(runner):
    """What the next start would read: the chat's debt was only created in this one."""
    from gateway.early_attach import owed_chats
    runner.early_attach.owed = await asyncio.to_thread(owed_chats, runner)


def _finished_delegation(route, name="RESULT"):
    import time
    from agent.subagents import background
    from terminal_backends.process_registry import process_registry
    event = {"type": "async_delegation", "session_key": route, "delegation_id": name, "summary": name,
             "parent_session_id": route.rsplit(":", 1)[-1],
             "status": "completed", "dispatched_at": time.time()}
    background._persist_dispatch(event)
    background._persist_completion(event, {"status": "completed", "summary": name})
    background.restore_undelivered_completions(process_registry.completion_queue)


def _finished_process(route, monkeypatch):
    import time
    from terminal_backends.process_registry import ProcessSession, process_registry
    chat = route.rsplit(":", 1)[-1]
    monkeypatch.setitem(process_registry._finished, "proc_owed00001", ProcessSession(
        id="proc_owed00001", command="make RESULT", exited=True, exit_code=0, started_at=time.time() - 60,
        exited_at=time.time(), output_buffer="RESULT", session_key=route, parent_session_id=chat, notify_on_complete=True))
    process_registry.pending_watchers.append({
        "session_id": "proc_owed00001", "check_interval": 1, "platform": "local", "chat_id": chat, "chat_type": "dm",
        "session_key": route, "thread_id": "", "notify_on_complete": True, "parent_session_id": chat})


@pytest.mark.asyncio
async def test_a_local_client_attaches_and_a_new_chat_runs_before_the_login(monkeypatch):
    """Red on main: the API refuses every client until the last platform has logged in (#173309)."""
    async with _starting(monkeypatch) as (runner, start, turns):
        await async_wait_until(lambda: "early_attach" in runner.session_runtime_descriptor)
        async with _client(runner) as client:
            sid = await _chat(client)
            await client.rpc("prompt.submit", session_id=sid, text="hello", submission_id="s1")
            await async_wait_until(lambda: turns == ["hello"])
        assert not start.done()
        # Everyone who is not a local client still sees a gateway that is not ready.
        assert runner.session_runtime_descriptor["state"] == "starting"
        async with httpx.AsyncClient(base_url=runner.session_api.api_origin, trust_env=False) as http:
            assert (await http.get("/api/status")).status_code == 503


@pytest.mark.asyncio
async def test_a_chat_that_is_owed_a_saved_message_waits_and_stop_removes_what_waits(monkeypatch):
    """The replay goes first: a new row written before it would sort above the saved message for good."""
    from gateway.shutdown_flush import spool_dropped_transcript_message
    order = []

    async def prepare(runner):
        import gateway.shutdown_flush as flush
        real = flush.recover_gateway_pending
        monkeypatch.setattr(flush, "recover_gateway_pending", lambda r: (order.append(list(turns)), real(r))[1])

    async with _starting(monkeypatch, prepare=prepare) as (runner, start, turns):
        await async_wait_until(lambda: "early_attach" in runner.session_runtime_descriptor)
        async with _client(runner) as client:
            sid = await _chat(client)
            spool_dropped_transcript_message(sid, {"role": "user", "content": "saved"})
            from gateway.early_attach import owed_chats
            runner.early_attach.owed = await asyncio.to_thread(owed_chats, runner)  # as the next start reads it
            withdrawn, kept = [await client.rpc("prompt.submit", session_id=sid, text=text, submission_id=text)
                               for text in ("withdrawn", "kept")]
            assert [withdrawn["status"], kept["status"]] == ["queued", "queued"]
            stopped = await client.rpc("prompt.cancel", session_id=sid, admission_id=withdrawn["admission_id"])
            assert stopped["outcome"] == "cancelled"
            _SlowLogin.login.set()
            assert await start is True
            await async_wait_until(lambda: turns)
            assert order == [[]] and turns == ["kept"]  # nothing had run when the replay began


@pytest.mark.asyncio
async def test_a_turn_before_the_login_leaves_recovered_watchers_to_the_start(monkeypatch):
    """The end of a turn took the shared list and told "Background task finished" to a bot that was not there."""
    from terminal_backends.process_registry import process_registry
    watcher = {"session_id": "proc_x", "platform": SLOW, "chat_id": "job", "session_key": ""}
    monkeypatch.setattr(process_registry, "pending_watchers", [watcher])
    started = []
    async with _starting(monkeypatch) as (runner, start, _turns):
        async def run(item):
            started.append((item["session_id"], Platform(SLOW) in runner.adapters))

        monkeypatch.setattr(runner, "_run_process_watcher", run)
        await async_wait_until(lambda: "early_attach" in runner.session_runtime_descriptor)
        await runner._hmwa_post_turn_hooks({}, {}, "done")
        await asyncio.sleep(0)
        assert started == []
        _SlowLogin.login.set()
        assert await start is True
        await async_wait_until(lambda: started)
        assert started == [("proc_x", True)]


@pytest.mark.asyncio
async def test_a_tool_that_needs_a_bot_still_logging_in_says_so(monkeypatch):
    from gateway import run
    from gateway.outbound.send import _send_via_adapter
    from tools.cronjob_tools import _action_run
    async with _starting(monkeypatch) as (runner, start, _turns):
        monkeypatch.setattr(run, "_gateway_runner_ref", lambda: runner)
        await async_wait_until(lambda: "early_attach" in runner.session_runtime_descriptor)
        slow = Platform(SLOW)
        answer = await _send_via_adapter(slow, runner.config.platforms[slow], "home", "hi")
        assert "still connecting" in answer["error"]
        job = {"id": "job1", "deliver": f"{SLOW}:home"}
        assert "still connecting" in json.loads(_action_run(job, {"prompt": None, "session_id": None}))["error"]
        _SlowLogin.login.set()
        assert await start is True
        assert (await _send_via_adapter(slow, runner.config.platforms[slow], "home", "hi")).get("success")


@pytest.mark.asyncio
async def test_a_stop_during_the_login_keeps_a_waiting_message_for_the_next_start(monkeypatch):
    from gateway.session_persistence import authority_persistence
    async with _starting(monkeypatch) as (runner, _start, turns):
        await async_wait_until(lambda: "early_attach" in runner.session_runtime_descriptor)
        async with _client(runner) as client:
            sid = await _chat(client)
            authority = runner.session_authority
            runner.early_attach.owed = {authority.profile_id: None}  # it could not tell: every chat waits
            await client.rpc("prompt.submit", session_id=sid, text="later", submission_id="s1")
        rows = authority_persistence(authority).admissions
        assert [row.status for row in rows.list(session_id=sid)] == ["queued"]
        seen = []
        real = runner._stop_quiesce_and_close_session_dbs
        monkeypatch.setattr(type(runner), "_stop_quiesce_and_close_session_dbs", lambda self, *a: (
            seen.extend(row.status for row in rows.list(session_id=sid)), real(*a))[1])
        await runner.stop()
        assert seen == ["queued"] and turns == []


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["delegation", "process"])
async def test_a_background_result_runs_before_the_message_that_waited_for_it(monkeypatch, kind):
    """The same chat: the message was stored first, so only a move puts the older result in front of it."""
    async with _starting(monkeypatch) as (runner, start, turns):
        await _attachable(runner)
        async with _client(runner) as client:
            sid = await _chat(client)
            route = runner.session_authority.sessions[sid].route
            if kind == "delegation":
                _finished_delegation(route)
            else:
                _finished_process(route, monkeypatch)
            await _reread(runner)
            await client.rpc("prompt.submit", session_id=sid, text="mine", submission_id="mine")
            _SlowLogin.login.set()
            assert await start is True
            await async_wait_until(lambda: len(turns) == 2, timeout=30)
            assert "RESULT" in turns[0] and turns[1] == "mine"


@pytest.mark.asyncio
async def test_a_stop_holds_the_result_too_and_a_resume_runs_it_first(monkeypatch):
    from gateway.session_persistence import authority_persistence
    async with _starting(monkeypatch) as (runner, start, turns):
        await _attachable(runner)
        async with _client(runner) as client:
            sid = await _chat(client)
            authority = runner.session_authority
            store, live = authority_persistence(authority).admissions, authority.sessions[sid]
            await client.rpc("prompt.submit", session_id=sid, text="before", submission_id="before")
            await async_wait_until(lambda: turns == ["before"] and live.task.done())
            _finished_delegation(live.route)
            await _reread(runner)
            await client.rpc("prompt.submit", session_id=sid, text="mine", submission_id="mine")
            generation = store.list(session_id=sid, pending_only=False)[0].generation
            await client.rpc("session.interrupt", session_id=sid, execution_generation=generation, hold_queue=True)
            assert store.queue_hold(session_id=sid) == {"mine"}
            _SlowLogin.login.set()
            assert await start is True
            await async_wait_until(lambda: (authority.profile_id, sid) in runner.early_attach.let_go, timeout=30)
            await async_wait_until(lambda: live.task.done())  # the queue was looked at again; a lifted Stop would have run it
            assert turns == ["before"] and "mine" in store.queue_hold(session_id=sid)
            await client.rpc("prompt.resume_queue", session_id=sid)
            await async_wait_until(lambda: not store.list(session_id=sid), timeout=30)
            assert len(turns) == 3 and "RESULT" in turns[1] and turns[2] == "mine"


@pytest.mark.asyncio
async def test_the_previous_runs_queue_then_its_result_then_the_new_message(monkeypatch):
    async with _starting(monkeypatch) as (runner, start, turns):
        await _attachable(runner)
        async with _client(runner) as client:
            sid = await _chat(client)
            runner.early_attach.owed = {runner.session_authority.profile_id: None}
            await client.rpc("prompt.submit", session_id=sid, text="old", submission_id="old")
            route = runner.session_authority.sessions[sid].route
        assert turns == []
    async with _starting(monkeypatch) as (runner, start, turns):
        await _attachable(runner)
        assert sid in runner.early_attach.owed[runner.session_authority.profile_id]
        async with _client(runner) as client:
            await client.rpc("session.resume", session_id=sid)
            _finished_delegation(route)
            await client.rpc("prompt.submit", session_id=sid, text="new", submission_id="new")
            _SlowLogin.login.set()
            assert await start is True
            await async_wait_until(lambda: len(turns) == 3, timeout=30)
            assert (turns[0], turns[2]) == ("old", "new") and "RESULT" in turns[1]


@pytest.mark.asyncio
async def test_a_result_that_never_comes_lets_the_message_run_and_says_so(monkeypatch):
    from agent.i18n import t
    from gateway import early_attach
    monkeypatch.setattr(early_attach, "RESULT_WAIT_S", 0.5)
    async with _starting(monkeypatch) as (runner, start, turns):
        await _attachable(runner)
        async with _client(runner) as client:
            sid = await _chat(client)
            _finished_delegation(runner.session_authority.sessions[sid].route)
            monkeypatch.setattr(runner, "_deliver_async_delegation_group", _refused)
            await _reread(runner)
            shown = []
            stream = runner.session_authority.sessions[sid].event_stream
            publish = stream.publish
            monkeypatch.setattr(stream, "publish", lambda ref, payload, **k: (shown.append(payload), publish(ref, payload, **k))[1])
            await client.rpc("prompt.submit", session_id=sid, text="mine", submission_id="mine")
            runner.session_runtime_descriptor.pop("early_attach")  # ready: the limit counts from here
            _SlowLogin.login.set()
            assert await start is True
            await async_wait_until(lambda: turns == ["mine"], timeout=30)
            assert t("gateway.busy.result_late") in [payload.get("text") for payload in shown]


async def _refused(_group):
    return False


@pytest.mark.asyncio
async def test_a_transfer_of_the_previous_run_waits_for_the_answer_instead_of_failing(monkeypatch):
    from gateway.session_persistence import authority_persistence
    async with _starting(monkeypatch) as (runner, start, turns):
        await _attachable(runner)
        store = authority_persistence(runner.session_authority)
        moved, answer = [], asyncio.Event()

        async def move(row):
            store.coordination.check_handoff_settled(session_id=row["id"])
            moved.append((row["id"], list(turns)))

        async def slow_turn(event, *_a, **_k):
            await answer.wait()
            turns.append(event.text)
            return "answer"

        monkeypatch.setattr(runner, "_process_handoff", move)
        monkeypatch.setattr(runner, "_handle_message", slow_turn)
        async with _client(runner) as client:
            sid = await _chat(client)
            store.coordination.request_handoff(session_id=sid, platform=SLOW)
            await _reread(runner)
            await client.rpc("prompt.submit", session_id=sid, text="mine", submission_id="mine")
            _SlowLogin.login.set()
            assert await start is True
            with contextlib.suppress(AssertionError, TimeoutError):  # the watcher looks for the first time after 5 s
                await async_wait_until(lambda: store.coordination.get_handoff(session_id=sid).state != "pending", timeout=7)
            answer.set()
            await async_wait_until(lambda: store.coordination.get_handoff(session_id=sid).state != "pending", timeout=20)
            await async_wait_until(lambda: moved)
            assert moved == [(sid, ["mine"])]


@pytest.mark.asyncio
async def test_handoff_is_refused_at_once_while_the_bots_log_in(monkeypatch):
    """Its watcher starts after the logins, and Desktop and the CLI give up on a stored request after 60 s."""
    from agent.i18n import t
    from gateway.session_persistence import authority_persistence
    from hermes_cli.gateway_client import GatewayClientError
    async with _starting(monkeypatch) as (runner, _start, _turns):
        await _attachable(runner)
        async with _client(runner) as client:
            sid = await _chat(client)
            with pytest.raises(GatewayClientError) as refused:
                await client.rpc("handoff.request", session_id=sid, platform=SLOW)
            assert t("gateway.busy.still_starting_retry") in f"{refused.value} {getattr(refused.value, 'data', None)}"
        assert authority_persistence(runner.session_authority).coordination.get_handoff(session_id=sid) is None


@pytest.mark.asyncio
async def test_a_chat_that_was_reset_is_found_by_its_saved_message(monkeypatch):
    """The saved row names the reset's own id; the queue keeps the id the chat was created with."""
    from gateway.early_attach import owed_chats
    from gateway.shutdown_flush import spool_dropped_transcript_message
    async with _starting(monkeypatch) as (runner, _start, _turns):
        await _attachable(runner)
        async with _client(runner) as client:
            sid = await _chat(client)
            await client.rpc("session.mutate", session_id=sid, request_id="reset", expected_revision=0,
                             expected_generation=0, operation="reset", payload={})
        authority = runner.session_authority
        after_reset = next(entry.session_id for entry in runner.session_store.list_sessions())
        assert after_reset != sid
        spool_dropped_transcript_message(after_reset, {"role": "user", "content": "saved"})
        assert sid in (await asyncio.to_thread(owed_chats, runner))[authority.profile_id]


@pytest.mark.asyncio
async def test_a_turn_already_running_does_not_pick_up_the_message_that_waits(monkeypatch):
    """The running queue takes its next row by itself: it never asks whether the chat may start one."""
    async with _starting(monkeypatch) as (runner, start, turns):
        await _attachable(runner)
        finish = asyncio.Event()

        async def turn(event, *_a, **_k):
            if event.text == "running":
                await finish.wait()
            turns.append(event.text)
            return "answer"

        monkeypatch.setattr(runner, "_handle_message", turn)
        async with _client(runner) as client:
            sid = await _chat(client)
            live = runner.session_authority.sessions[sid]
            await client.rpc("prompt.submit", session_id=sid, text="running", submission_id="running")
            await async_wait_until(lambda: runner.session_authority.executing)
            runner.early_attach.owed = {runner.session_authority.profile_id: None}
            await client.rpc("prompt.submit", session_id=sid, text="waits", submission_id="waits")
            finish.set()
            await async_wait_until(lambda: live.task.done())
            assert turns == ["running"]
            _SlowLogin.login.set()
            assert await start is True
            await async_wait_until(lambda: turns == ["running", "waits"])


@pytest.mark.asyncio
@pytest.mark.parametrize("deliver, refused", [
    ("inbox", False), ("origin", False), ("local,inbox", False), (f"local,{SLOW}:home", True), ("all", True)])
async def test_a_job_is_refused_only_when_its_result_needs_a_bot(monkeypatch, deliver, refused):
    from gateway import run
    from tools import cronjob_tools
    monkeypatch.setattr(cronjob_tools, "_try_dispatch_background_run", lambda *_a, **_k: {"dispatched": True})
    async with _starting(monkeypatch) as (runner, _start, _turns):
        monkeypatch.setattr(run, "_gateway_runner_ref", lambda: runner)
        monkeypatch.setattr("cron.scheduler_delivery._expand_routing_tokens",
                            lambda token: [f"{SLOW}:home"] if token == "all" else [token])
        await _attachable(runner)
        job = {"id": "job1", "name": "job1", "prompt": "x", "deliver": deliver, "origin": {"platform": "local", "chat_id": "chat1"}}
        answer = await asyncio.to_thread(cronjob_tools._action_run, job, {"prompt": None, "session_id": None})
        assert ("still connecting" in answer) is refused, answer
