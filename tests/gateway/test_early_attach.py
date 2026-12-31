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


async def _until(check, timeout=20.0):
    async with asyncio.timeout(timeout):
        while not (value := check()):
            await asyncio.sleep(0.02)
    return value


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


@pytest.mark.asyncio
async def test_a_local_client_attaches_and_a_new_chat_runs_before_the_login(monkeypatch):
    """Red on main: the API refuses every client until the last platform has logged in (#173309)."""
    async with _starting(monkeypatch) as (runner, start, turns):
        await _until(lambda: "early_attach" in runner.session_runtime_descriptor)
        async with _client(runner) as client:
            sid = await _chat(client)
            await client.rpc("prompt.submit", session_id=sid, text="hello", submission_id="s1")
            await _until(lambda: turns == ["hello"])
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
        monkeypatch.setattr(flush, "recover_gateway_pending", lambda r: (order.append("replay"), real(r))[1])

    async with _starting(monkeypatch, prepare=prepare) as (runner, start, turns):
        await _until(lambda: "early_attach" in runner.session_runtime_descriptor)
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
            await asyncio.sleep(0.3)
            assert turns == [] and order == []
            _SlowLogin.login.set()
            assert await start is True
            await _until(lambda: turns)
            assert order == ["replay"] and turns == ["kept"]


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
        await _until(lambda: "early_attach" in runner.session_runtime_descriptor)
        await runner._hmwa_post_turn_hooks({}, {}, "done")
        await asyncio.sleep(0)
        assert started == []
        _SlowLogin.login.set()
        assert await start is True
        await _until(lambda: started)
        assert started == [("proc_x", True)]


@pytest.mark.asyncio
async def test_a_tool_that_needs_a_bot_still_logging_in_says_so(monkeypatch):
    from gateway import run
    from gateway.outbound.send import _send_via_adapter
    from tools.cronjob_tools import _action_run
    async with _starting(monkeypatch) as (runner, start, _turns):
        monkeypatch.setattr(run, "_gateway_runner_ref", lambda: runner)
        await _until(lambda: "early_attach" in runner.session_runtime_descriptor)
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
        await _until(lambda: "early_attach" in runner.session_runtime_descriptor)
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
