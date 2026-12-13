"""End-to-end: the REAL A2A adapter server driven by the REAL ``hermes-delegate`` bridge.

``tests/plugins/test_hermes_delegate_mcp.py`` proves the bridge against a hand-written fake of the
server's wire shapes. This module closes the other half of the loop: the bridge's own client and
tool code talks to the *real* ``plugins/platforms/a2a`` adapter, listening on ``127.0.0.1:<ephemeral
port>``, with a stub agent message handler in place of an LLM (the stub echoes, and answers with
the ``[INPUT_REQUIRED]`` marker when the task text asks for it). Nothing about the wire is
reimplemented here — every assertion is about what the two real halves do to each other:

* ``hermes_agents`` reads the adapter's authenticated ``GET /`` ``served_agents`` list;
* an ephemeral delegate completes, and the handle it used is gone afterwards;
* a continual session keeps ONE gateway conversation across two delegates, and closing it ends it;
* an idempotent retry answers the same task id with a single run;
* input-required → ``hermes_reply`` answers on the session and the gateway mints a new task id;
* ``hermes_cancel`` cancels a slow task;
* a wrong token is a clean auth error that never echoes the secret;
* two peer tokens cannot share one session handle;
* the per-peer session cap refuses a second open with ``-32051``.

One test launches ``python -m hermes_delegate`` as a real stdio subprocess against the same live
server and drives it with the ``mcp`` SDK's ``ClientSession``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Collection-time import on purpose: ``tests/home_io_guard.py`` (autouse) refuses in-test Python
# I/O against the real home, and importing pydantic makes it stat the interpreter's own install.
try:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
except ImportError:  # pragma: no cover - optional dependency
    ClientSession = StdioServerParameters = stdio_client = None  # type: ignore[assignment]

from gateway.config import PlatformConfig
from hermes_delegate.client import (
    A2AClient,
    AuthRejected,
    SessionGone,
    SessionLimitReached,
)
from hermes_delegate.tools import DelegateTools
from plugins.platforms.a2a import protocol, sessions
from plugins.platforms.a2a.adapter import A2AAdapter

requires_mcp = pytest.mark.skipif(ClientSession is None, reason="the 'mcp' package is not installed")

TOKEN = "integration-token-2c9f7a41d6e3"
TOKEN_A = "integration-peer-a-5b1e0c7d"
TOKEN_B = "integration-peer-b-9a4d2f68"
#: The identity the adapter derives from a shared ``A2A_BEARER_TOKEN`` over loopback
#: (``security.A2ASecurityContext.authenticate``: ``f"ip:{client_ip}"``).
PEER_IP = "ip:127.0.0.1"

#: Every A2A env var that would otherwise leak in from the developer's shell or a sibling test.
_ENV = (
    "A2A_BEARER_TOKEN", "A2A_PEER_TOKENS", "A2A_TRUSTED_PEERS", "A2A_ALLOW_ALL_USERS", "A2A_HOST",
    "A2A_PORT", "A2A_PUBLIC_URL", "A2A_AGENT_NAME", "A2A_AGENT_DESCRIPTION", "A2A_ADVERTISED_TOOLSETS",
    "A2A_RATE_LIMIT", "A2A_SESSION_IDLE_TTL", "A2A_SESSION_MAX_LIFETIME",
    "A2A_SESSION_MAX_CONCURRENT_PER_PEER", "A2A_SESSION_RETENTION_EPHEMERAL",
    "A2A_SESSION_RETENTION_CONTINUAL", "A2A_SESSION_IDEMPOTENCY_WINDOW",
    "A2A_SESSION_REQUIRE_SERVER_HANDLES", "A2A_SESSION_SWEEP_INTERVAL", "A2A_REPLY_TIMEOUT",
    "A2A_MAX_PINGPONG_TURNS", "HERMES_DELEGATE_A2A_URL", "HERMES_DELEGATE_TOKEN",
    # ADR-002 grants: an operator's emergency override must not decide what these tests see.
    "A2A_PEER_GRANTS", "A2A_DEFAULT_GRANTS",
)


def _run(coro: Any) -> Any:
    """Await one async tool the way the MCP SDK does (its body runs in a worker thread)."""

    async def _await() -> Any:
        return await coro

    return asyncio.run(_await())


def _raw(url: str, token: str) -> tuple[int, bytes]:
    """One raw GET exactly as the bridge's client sends it (a byte comparison needs the body)."""
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _task_body(text: str) -> str:
    """The peer's text without the adapter's inbound framing prefix (``security.PRIVACY_PREFIX``)."""
    return text.split("\n\n", 1)[1].strip() if "\n\n" in (text or "") else (text or "").strip()


async def _ready(_event) -> None:
    """Stands in for the gateway's MessageHandler: present, but never used (see ``StubAgent``)."""
    return


class StubAgent:
    """The agent behind the gateway: no LLM, canned behaviour keyed off the task text.

    It answers the way the real gateway does — ``adapter.send(chat_id, text, metadata={'notify':
    True})`` — so the reply travels the adapter's own completion path (``_resolve_oldest_for_context``
    → ``_finalize_task`` → input-required detection → session settle).
    """

    def __init__(self, adapter: A2AAdapter) -> None:
        self.adapter = adapter
        self.calls: list[dict] = []

    async def __call__(self, event) -> None:
        body = _task_body(event.text)
        self.calls.append({"body": body, "raw": event.text, "chat_id": event.source.chat_id,
                           "message_id": event.message_id, "user_id": event.source.user_id})
        if "SLOW" in body:
            return  # never answers: the task stays working until it is cancelled
        if body.startswith("ASK"):
            reply = f"{protocol.INPUT_REQUIRED_MARKER} which number?"
        else:
            reply = f"echo: {body}"
        await self.adapter.send(event.source.chat_id, reply, metadata={"notify": True})

    def bodies(self) -> list[str]:
        return [call["body"] for call in self.calls]


@dataclass
class LiveGateway:
    """One running A2A adapter plus the stub behind it."""

    url: str
    adapter: A2AAdapter
    stub: StubAgent

    def tools(self, token: str = TOKEN) -> DelegateTools:
        """The bridge's tool surface pointed at this server, as the MCP server would build it."""
        return DelegateTools(A2AClient(base_url=self.url, token=token, timeout=10))

    def session_row(self, handle: str, peer: str = PEER_IP, agent: str = "") -> Optional[dict]:
        return self.adapter.session_manager.registry.get(peer, agent, handle)


# ---------------------------------------------------------------------------- fixtures


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Every test owns its Hermes home: the session registry and transcripts stay inside it."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    return tmp_path


@pytest.fixture
def loop() -> Iterator[asyncio.AbstractEventLoop]:
    """A real event loop on its own thread: the adapter marshals inbound dispatch onto one."""
    running = asyncio.new_event_loop()
    thread = threading.Thread(target=running.run_forever, daemon=True)
    thread.start()
    try:
        yield running
    finally:
        def cancel_pending() -> None:  # a never-answered run must not outlive the test
            for task in asyncio.all_tasks(running):
                task.cancel()

        running.call_soon_threadsafe(cancel_pending)
        running.call_soon_threadsafe(running.stop)
        thread.join(timeout=5)


@pytest.fixture
def serve(home, loop, monkeypatch):
    """Start the real adapter on an ephemeral loopback port; tear it down after the test."""
    started: list[LiveGateway] = []

    def start(*, env: Optional[dict] = None, extra: Optional[dict] = None,
              token: Optional[str] = None, peer_tokens: Optional[str] = None) -> LiveGateway:
        for key, value in (env or {}).items():
            monkeypatch.setenv(key, value)
        if token:
            monkeypatch.setenv("A2A_BEARER_TOKEN", token)
        if peer_tokens:
            monkeypatch.setenv("A2A_PEER_TOKENS", peer_tokens)
        adapter = A2AAdapter(PlatformConfig(enabled=True, extra={
            "port": 0,
            # ADR-002 rollout line: these tests exercise delegation, not grants, so every peer
            # keeps the reach it had before grants existed. The grant tests below override it.
            "default_grants": ["*"],
            **(extra or {}),
        }))
        stub = StubAgent(adapter)
        adapter._message_handler = _ready
        adapter.handle_message = stub
        if not asyncio.run_coroutine_threadsafe(adapter.connect(), loop).result(30):
            raise AssertionError(f"the A2A adapter could not bind on an ephemeral port: {adapter!r}")
        url = f"http://127.0.0.1:{adapter._httpd.server_address[1]}"
        gateway = LiveGateway(url=url, adapter=adapter, stub=stub)
        started.append(gateway)
        return gateway

    yield start
    for gateway in reversed(started):
        with contextlib.suppress(Exception):
            asyncio.run_coroutine_threadsafe(gateway.adapter.disconnect(), loop).result(30)


# ---------------------------------------------------------------------------- discovery


def test_hermes_agents_lists_the_served_agents(serve):
    """The list comes from the adapter's authenticated ``GET /``, with description + capabilities."""
    gateway = serve(
        token=TOKEN,
        env={"A2A_AGENT_DESCRIPTION": "Gateway agent for the integration test",
             "A2A_ADVERTISED_TOOLSETS": "terminal,web_search"},
        extra={"agents": {"dev": {"profile": "default", "local": True,
                                  "description": "Delegation target for coding work",
                                  "capabilities": ["code", "review"]}}},
    )
    payload = json.loads(_run(gateway.tools().hermes_agents()))
    by_slug = {agent["slug"]: agent for agent in payload["agents"]}
    assert set(by_slug) == {"default", "dev"}
    assert by_slug["default"]["description"] == "Gateway agent for the integration test"
    assert by_slug["default"]["capabilities"] == ["terminal", "web_search"]
    assert by_slug["dev"]["description"] == "Delegation target for coding work"
    assert by_slug["dev"]["capabilities"] == ["code", "review"]


def test_an_ungranted_peer_sees_a_smaller_hermes_agents_list(serve):
    """ADR-002 end-to-end: discovery is the caller's granted view, through the real bridge.

    One server, two peer tokens. The peer granted ``*`` sees both served agents; the peer granted
    only the root sees one, and the route it may not use answers exactly what a route that does not
    exist answers — so the smaller list is not a special case the peer can probe around.
    """
    limited, full = "integration-limited-31c8", "integration-full-47de"
    gateway = serve(
        peer_tokens=f"full:{full},limited:{limited}",
        extra={"agents": {"dev": {"profile": "default", "local": True}},
               "default_grants": [],
               "peers": {"full": {"agents": "*"}, "limited": {"agents": ["default"]}}},
    )
    full_agents = json.loads(_run(gateway.tools(token=full).hermes_agents()))
    limited_agents = json.loads(_run(gateway.tools(token=limited).hermes_agents()))
    assert {agent["slug"] for agent in full_agents["agents"]} == {"default", "dev"}
    assert {agent["slug"] for agent in limited_agents["agents"]} == {"default"}

    denied = _raw(gateway.url + "/dev/.well-known/agent-card.json", limited)
    missing = _raw(gateway.url + "/not-a-served-agent/.well-known/agent-card.json", limited)
    assert denied == missing == (404, b'{"error": "not found"}')
    # The very same route is served to the peer that holds the grant, with its own card URL.
    status, body = _raw(gateway.url + "/dev/.well-known/agent-card.json", full)
    assert status == 200 and json.loads(body)["url"].endswith("/dev/")


def test_session_list_is_scoped_to_the_agent_route(serve):
    """``hermes_session_list`` on one route must not show another route's handles (ADR-001).

    The root agent's slug is ``""``. The bridge asks the real server for "this agent route";
    the registry used to read ``""`` as a wildcard and answer with every served agent's
    sessions for the peer — and expire them, too.
    """
    gateway = serve(token=TOKEN, extra={"agents": {"dev": {"profile": "default", "local": True}}})
    tools = gateway.tools()

    root_handle = json.loads(_run(tools.hermes_session_open("default")))["session"]
    dev_handle = json.loads(_run(tools.hermes_session_open("dev")))["session"]

    on_root = json.loads(_run(tools.hermes_session_list("default")))["sessions"]
    on_dev = json.loads(_run(tools.hermes_session_list("dev")))["sessions"]
    assert [session["contextId"] for session in on_root] == [root_handle]
    assert [session["contextId"] for session in on_dev] == [dev_handle]
    # The sessions really are two different conversations behind one credential.
    assert json.loads(_run(tools.hermes_delegate("dev", "on the dev route", session=dev_handle)))["state"] \
        == "completed"
    assert next(call["chat_id"] for call in gateway.stub.calls).startswith("a2a:")


# ---------------------------------------------------------------------------- ephemeral


def test_ephemeral_delegate_completes_and_the_handle_is_gone_afterwards(serve):
    gateway = serve(token=TOKEN)
    tools = gateway.tools()

    first = json.loads(_run(tools.hermes_delegate("default", "hello there")))
    assert first["state"] == "completed"
    assert first["result"] == "echo: hello there"
    assert first["mode"] == "ephemeral"
    assert first["session"].startswith("hs_"), "the server mints its own handle"
    # The inbound text really was framed by the adapter before it reached the agent.
    assert gateway.stub.calls[0]["raw"].startswith("[A2A inbound")
    # An ephemeral session closes when its task ends ...
    assert gateway.session_row(first["session"])["state"] == sessions.CLOSED

    # ... so reusing the handle is a clean tool error, not a silent new conversation.
    with pytest.raises(SessionGone) as excinfo:
        _run(tools.hermes_delegate("default", "second turn", session=first["session"]))
    message = str(excinfo.value)
    assert "expired or does not exist" in message
    assert "-32001" in message
    assert TOKEN not in message


# ---------------------------------------------------------------------------- continual


def test_continual_session_keeps_one_conversation_then_close_ends_it(serve):
    gateway = serve(token=TOKEN)
    tools = gateway.tools()

    opened = json.loads(_run(tools.hermes_session_open("default")))
    handle = opened["session"]
    assert handle.startswith("hs_")
    assert opened["mode"] == "continual"
    assert opened["expires_at"]

    first = json.loads(_run(tools.hermes_delegate("default", "remember 42", session=handle)))
    second = json.loads(_run(tools.hermes_delegate("default", "what number?", session=handle)))
    assert first["state"] == second["state"] == "completed"
    assert first["session"] == second["session"] == handle
    assert first["task_id"] != second["task_id"]

    # Continuity, from the gateway's side: one conversation, one chat id, two turns.
    chat_ids = [call["chat_id"] for call in gateway.stub.calls]
    assert len(chat_ids) == 2
    assert chat_ids[0] == chat_ids[1], "the second delegate opened a new gateway conversation"
    assert chat_ids[0].startswith("a2a:")
    # ... and the transcript is the same conversation too (not two restarted ones).
    transcript = protocol.load_conversation(handle, peer=PEER_IP)
    assert [entry["text"] for entry in transcript] == [
        "remember 42", "echo: remember 42", "what number?", "echo: what number?"]

    closed = json.loads(_run(tools.hermes_session_close("default", handle)))
    assert closed["closed"] is True
    with pytest.raises(SessionGone):
        _run(tools.hermes_delegate("default", "after close", session=handle))


# ---------------------------------------------------------------------------- idempotency


def test_idempotent_retry_answers_the_same_task_and_runs_once(serve):
    gateway = serve(token=TOKEN)
    tools = gateway.tools()

    first = json.loads(_run(tools.hermes_delegate("default", "produce the report",
                                                  request_id="req-integration-1")))
    second = json.loads(_run(tools.hermes_delegate("default", "produce the report",
                                                   request_id="req-integration-1")))
    assert first["task_id"] == second["task_id"]
    assert first["session"] == second["session"]
    assert second["state"] == "completed"
    assert second["result"] == "echo: produce the report"
    # The retry was answered from the claim: the agent ran exactly once.
    assert gateway.stub.bodies().count("produce the report") == 1


# ---------------------------------------------------------------------------- input-required


def test_input_required_then_reply_completes_with_a_new_task_id(serve):
    gateway = serve(token=TOKEN)
    tools = gateway.tools()

    question = json.loads(_run(tools.hermes_delegate("default", "ASK me something", keep=True)))
    assert question["state"] == "input-required"
    assert question["needs_input"] == "which number?"
    assert "hermes_reply" in question["next"]

    answer = json.loads(_run(tools.hermes_reply(question["task_id"], "default",
                                                question["session"], "42")))
    assert answer["state"] == "completed"
    assert answer["result"] == "echo: 42"
    assert answer["session"] == question["session"]
    assert answer["answered_task_id"] == question["task_id"]
    assert answer["task_id"] != question["task_id"], "the gateway mints a new task id for a reply"
    # Both turns landed on one conversation.
    assert len({call["chat_id"] for call in gateway.stub.calls}) == 1


# ---------------------------------------------------------------------------- cancel


def test_cancel_stops_a_slow_task(serve):
    gateway = serve(token=TOKEN)
    tools = gateway.tools()

    running = json.loads(_run(tools.hermes_delegate("default", "SLOW job", wait_seconds=0)))
    assert running["state"] == "working"
    assert "hermes_task" in running["next"]

    canceled = json.loads(_run(tools.hermes_cancel(running["task_id"], "default")))
    assert canceled["state"] == "canceled"
    assert canceled["canceled"] is True
    assert canceled["task_id"] == running["task_id"]
    assert gateway.adapter.tasks.get(running["task_id"])["state"] == protocol.STATE_CANCELED


# ---------------------------------------------------------------------------- auth


def test_a_wrong_token_is_a_clean_error_that_never_echoes_the_secret(serve):
    gateway = serve(token=TOKEN)
    wrong = TOKEN + "-wrong"

    with pytest.raises(AuthRejected) as excinfo:
        _run(gateway.tools(token=wrong).hermes_agents())
    message = str(excinfo.value)
    assert "rejected the A2A credentials" in message
    assert "401" in message
    assert "HERMES_DELEGATE_TOKEN" in message
    # The presented secret never comes back, in any spelling.
    assert TOKEN not in message
    assert wrong not in message


def test_two_peer_tokens_cannot_share_a_session_handle(serve):
    gateway = serve(peer_tokens=f"peer-a:{TOKEN_A},peer-b:{TOKEN_B}")
    mine, theirs = gateway.tools(token=TOKEN_A), gateway.tools(token=TOKEN_B)

    handle = json.loads(_run(mine.hermes_session_open("default")))["session"]
    assert json.loads(_run(mine.hermes_delegate("default", "private note", session=handle)))["state"] \
        == "completed"

    with pytest.raises(SessionGone) as excinfo:
        _run(theirs.hermes_delegate("default", "hijack", session=handle))
    assert "context not found" in str(excinfo.value)
    assert "-32001" in str(excinfo.value)
    # Ownership is per credential: the owner is unaffected by the other peer's attempt.
    assert json.loads(_run(mine.hermes_delegate("default", "still mine", session=handle)))["state"] \
        == "completed"


# ---------------------------------------------------------------------------- session cap


def test_the_per_peer_session_cap_refuses_a_second_open(serve):
    """``max_concurrent_per_peer=1``: the second open is ``-32051`` 'session limit reached'."""
    gateway = serve(token=TOKEN, extra={"sessions": {"max_concurrent_per_peer": 1}})
    tools = gateway.tools()

    opened = json.loads(_run(tools.hermes_session_open("default")))
    assert opened["session"].startswith("hs_")

    with pytest.raises(SessionLimitReached) as excinfo:
        _run(tools.hermes_session_open("default"))
    message = str(excinfo.value)
    assert "session limit reached" in message
    assert "-32051" in message
    assert "hermes_session_close" in message

    # Closing the session frees the slot: the cap is a limit, not a death sentence.
    json.loads(_run(tools.hermes_session_close("default", opened["session"])))
    assert json.loads(_run(tools.hermes_session_open("default")))["session"].startswith("hs_")


# ---------------------------------------------------------------------------- real stdio


@requires_mcp
def test_stdio_bridge_against_the_real_server(serve):
    """``python -m hermes_delegate`` as a real subprocess, driven by the mcp SDK client."""
    gateway = serve(token=TOKEN)
    result = asyncio.run(_stdio_round_trip(gateway.url))
    assert result["server_name"] == "hermes-delegate"
    assert {"hermes_agents", "hermes_delegate", "hermes_reply", "hermes_session_open"} <= set(result["tools"])
    assert result["agents"] == ["default"]
    assert result["state"] == "completed"
    assert result["result"] == "echo: from the stdio bridge"


async def _stdio_round_trip(url: str) -> dict:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "hermes_delegate", "--url", url],
        env={**os.environ, "HERMES_DELEGATE_TOKEN": TOKEN},
        cwd=str(REPO_ROOT),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await asyncio.wait_for(session.initialize(), timeout=60)
            tools = (await session.list_tools()).tools
            listed = await asyncio.wait_for(session.call_tool("hermes_agents", {}), timeout=60)
            agents = json.loads("".join(getattr(part, "text", "") for part in listed.content))
            called = await asyncio.wait_for(
                session.call_tool("hermes_delegate",
                                  {"agent": "default", "task": "from the stdio bridge"}),
                timeout=60)
            payload = json.loads("".join(getattr(part, "text", "") for part in called.content))
            return {"server_name": init.serverInfo.name, "tools": [tool.name for tool in tools],
                    "agents": [agent["slug"] for agent in agents["agents"]],
                    "state": payload["state"], "result": payload.get("result", "")}
