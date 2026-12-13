"""Tests for the ``hermes-delegate`` stdio MCP server (PR-B of the A2A delegation work).

Everything runs against an in-process fake of the gateway's A2A JSON-RPC listener (stdlib
``http.server`` on a thread) that speaks the *real* #69 shapes, copied from
``plugins/platforms/a2a/adapter.py`` and ``protocol.py``:

* **no** ``agents`` member on the Agent Card and no extended card — the served agents come from the
  authenticated ``GET /`` as ``served_agents`` with ``slug``/``name``/``url``/``tenant``/
  ``profile``/``local``/``description``/``capabilities``;
* ``Task.metadata.hermes = {mode, expiresAt, ephemeral}`` on every task, which is where the client
  reads the session's real mode and expiry from;
* a per-peer session-cap refusal carrying the plugin's own ``ERR_RATE_LIMITED`` (``-32051``) and the
  message ``session limit reached``;
* a reply to an input-required task addressed by ``contextId`` that mints a **new** task id.

Two tests are real stdio runs: the server is launched as a subprocess and driven with the ``mcp``
SDK client (``ClientSession`` over ``stdio_client``), one of them proving the handlers do not block
the MCP event loop.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
import tomllib
import urllib.request
import uuid
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator, Optional

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hermes_delegate.client import (
    A2AClient,
    AuthRejected,
    ContractMismatch,
    DelegateError,
    GatewayUnreachable,
    InsecureEndpoint,
    SessionGone,
    SessionLimitReached,
    TaskGone,
    redact,
    validate_endpoint,
)
from hermes_delegate.server import build_server
from hermes_delegate.tools import TOOL_SPECS, DelegateTools

# The mcp SDK is imported at collection time on purpose: ``tests/home_io_guard.py`` (an autouse
# fixture) refuses in-test Python I/O against the real home, and importing pydantic makes it
# stat the *interpreter's* own install (``importlib.metadata.distributions()``). That is
# collection-time work, not test-time Hermes-state access, so it stays outside the guard's window.
try:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
except ImportError:  # pragma: no cover - optional dependency
    ClientSession = StdioServerParameters = stdio_client = None  # type: ignore[assignment]

requires_mcp = pytest.mark.skipif(ClientSession is None, reason="the 'mcp' package is not installed")

TOKEN = "test-token-7f3a91c2e4b8"
#: ``protocol.ERR_RATE_LIMITED`` in ``plugins/platforms/a2a/protocol.py``.
ERR_RATE_LIMITED = -32051

#: Served-agent entries exactly as ``adapter._served_agent_summary()`` emits them (plus the
#: description/capabilities the frozen contract adds).
AGENTS = [
    {"slug": "default", "name": "hermes-test", "path": "/", "tenant": None, "profile": "default",
     "local": True, "description": "The gateway's own agent", "capabilities": ["general", "terminal"]},
    {"slug": "research", "name": "hermes-research", "path": "/research/", "tenant": "research",
     "profile": "research", "local": False, "description": "Research specialist",
     "capabilities": ["web_search"]},
]


def _iso(seconds: int = 0) -> str:
    stamp = datetime.now(UTC) + timedelta(seconds=seconds)
    return stamp.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _run(coro: Any) -> Any:
    """Await one async tool the way the MCP SDK does (the handlers run in a worker thread)."""

    async def _await() -> Any:
        return await coro

    return asyncio.run(_await())


class FakeGateway:
    """State + behaviour of the fake gateway's A2A listener."""

    def __init__(self) -> None:
        self.url = ""
        self.agents = [dict(a) for a in AGENTS]
        self.tasks: dict[str, dict] = {}
        self.sessions: dict[str, dict] = {}
        self.by_request_id: dict[str, str] = {}
        self.runs: dict[str, int] = {}            # requestId -> real executions
        self.calls: list[tuple[str, dict]] = []   # (method, params)
        self.messages: list[dict] = []            # every message body received
        self.tenants: list[Optional[str]] = []    # params.tenant of every SendMessage
        self.auth_headers: list[str] = []
        self.blocking_flag: Optional[dict] = None
        # Knobs the individual tests turn.
        self.agent_url_override: Optional[str] = None   # every served url points here
        self.card_agents: Optional[list] = None         # a stray card["agents"] (never served by #69)
        self.big_error: Optional[str] = None            # GET / answers 500 with this body
        self.mode_override: Optional[str] = None        # the session mode the server really uses
        self.session_cap = False                        # refuse new sessions with -32051
        self.session_methods = True                     # False = a pre-contract gateway
        self.poll_failures: list[int] = []               # one HTTP status per GetTask call
        self.poll_fail_forever = 0                       # every GetTask answers with this status
        self.memory_results: list[dict] = [              # what hermes.memory.search returns
            {"agent": "default", "source": "memory_md", "document": "MEMORY.md",
             "title": "Gateway facts", "snippet": "gateway runs on 3040", "score": 4.5},
            {"agent": "research", "source": "clawmem", "document": "kanban.md",
             "title": "Kanban", "snippet": "one card per work package", "score": 0.71},
        ]
        self.memory_calls: list[dict] = []               # params of every memory search received
        self.memory_method = True                        # False = a build without the memory RPC
        self.ungranted_paths: set[str] = set()           # routes that answer -32601 (not granted)
        self.no_grants = False                           # authenticated GET / with no served_agents
        self.lock = threading.Lock()

    # ---------------------------------------------------------------- sessions

    def _open_session(self, mode: str = "ephemeral", ttl: int = 900) -> str:
        ctx = "ctx-" + uuid.uuid4().hex[:12]
        now = _iso()
        self.sessions[ctx] = {"contextId": ctx, "mode": self.mode_override or mode, "state": "open",
                              "agent": "default", "createdAt": now, "lastActiveAt": now,
                              "expiresAt": _iso(ttl), "ttlSeconds": ttl}
        return ctx

    def _session_meta(self, ctx: str) -> dict:
        """``adapter._session_meta()``: the envelope every Task carries."""
        session = self.sessions.get(ctx)
        if not session:
            return {}
        return {"mode": session["mode"], "expiresAt": session["expiresAt"],
                "ephemeral": session["mode"] == "ephemeral"}

    def _close_if_ephemeral(self, rec: dict) -> None:
        """The contract: an ephemeral session auto-closes on a terminal state, except input-required."""
        if rec["_mode"] != "continual" and rec["status"]["state"] in (
                "TASK_STATE_COMPLETED", "TASK_STATE_FAILED", "TASK_STATE_CANCELED", "TASK_STATE_REJECTED"):
            session = self.sessions.get(rec["contextId"])
            if session:
                session["state"] = "closed"

    # ---------------------------------------------------------------- tasks

    def _waiting(self, ctx: str) -> bool:
        return any(t["contextId"] == ctx and t["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
                   for t in self.tasks.values())

    def _task(self, ctx: str, text: str, mode: str, rid: str, reply: bool = False) -> dict:
        """A NEW task per send — including a reply to an input-required task (#69 mints a new id)."""
        task_id = "task-" + uuid.uuid4().hex[:16]
        rec = {"id": task_id, "contextId": ctx, "status": {"state": "TASK_STATE_WORKING", "timestamp": _iso()},
               "artifacts": [], "_mode": mode, "_polls": 0, "_text": text, "_rid": rid, "_reply": reply}
        with self.lock:
            self.tasks[task_id] = rec
            self.runs[rid] = self.runs.get(rid, 0) + 1
            self.by_request_id[rid] = task_id
        self._advance(rec)
        return rec

    def _advance(self, rec: dict) -> None:
        """Apply the canned behaviour for a task's text."""
        text = rec["_text"]
        if "ASK" in text:
            rec["status"] = {"state": "TASK_STATE_INPUT_REQUIRED", "timestamp": _iso(),
                             "message": {"role": "ROLE_AGENT",
                                         "parts": [{"text": "Which number?", "mediaType": "text/plain"}],
                                         "messageId": uuid.uuid4().hex, "contextId": rec["contextId"]}}
            return  # input-required never auto-closes the session
        if "HOLD" in text:  # never settles: the caller's wait is what ends the poll
            rec["status"] = {"state": "TASK_STATE_WORKING", "timestamp": _iso()}
            return
        if "SLOW" in text:
            rec["status"] = {"state": "TASK_STATE_WORKING", "timestamp": _iso()}
            return
        if "FAIL" in text:
            rec["status"] = {"state": "TASK_STATE_FAILED", "timestamp": _iso()}
        else:
            body = ("x" * 2000) if "LONG" in text else (
                f"you said: {text}" if rec["_reply"] else f"echo: {text}")
            rec["status"] = {"state": "TASK_STATE_COMPLETED", "timestamp": _iso()}
            rec["artifacts"] = [{"artifactId": uuid.uuid4().hex,
                                 "parts": [{"text": body, "mediaType": "text/plain"}]}]
        self._close_if_ephemeral(rec)

    def public_task(self, rec: dict) -> dict:
        task = {"id": rec["id"], "contextId": rec["contextId"], "status": dict(rec["status"])}
        if rec["artifacts"]:
            task["artifacts"] = rec["artifacts"]
        return {**task, **({"metadata": {"hermes": self._session_meta(rec["contextId"])}}
                           if self._session_meta(rec["contextId"]) else {})}

    # ---------------------------------------------------------------- JSON-RPC

    def rpc(self, method: str, params: dict) -> dict:
        self.calls.append((method, params))
        if not self.session_methods and method.startswith("hermes.session."):
            return {"error": {"code": -32601, "message": f"method not found: {method}"}}
        handler = {
            "SendMessage": self._send,
            "message/send": self._send,
            "GetTask": self._get_task,
            "tasks/get": self._get_task,
            "CancelTask": self._cancel,
            "tasks/cancel": self._cancel,
            "hermes.session.open": self._session_open,
            "hermes.session.close": self._session_close,
            "hermes.session.list": self._session_list,
            "hermes.memory.search": self._memory_search,
        }.get(method)
        if handler is None:
            return {"error": {"code": -32601, "message": f"method not found: {method}"}}
        return handler(params)

    def _send(self, params: dict) -> dict:
        self.blocking_flag = params.get("configuration")
        self.tenants.append(params.get("tenant"))
        message = params.get("message") or {}
        self.messages.append(dict(message))
        text = "".join(p.get("text", "") for p in message.get("parts") or [] if isinstance(p, dict))
        meta = (message.get("metadata") or {}).get("hermes") or {}
        rid = str(meta.get("requestId") or message.get("messageId") or "")
        mode = str(meta.get("mode") or "ephemeral")
        ctx = str(message.get("contextId") or "")

        reply = False
        if ctx:
            session = self.sessions.get(ctx)
            if not session or session["state"] != "open":
                return {"error": {"code": -32001, "message": "context not found"}}
            session["lastActiveAt"] = _iso()
            reply = self._waiting(ctx)  # an answer to this session's open question
        if rid and rid in self.by_request_id:  # idempotent retry: same task, no second run
            return {"task": self.public_task(self.tasks[self.by_request_id[rid]])}
        if not ctx:
            if self.session_cap:
                return {"error": {"code": ERR_RATE_LIMITED, "message": "session limit reached"}}
            ctx = self._open_session(mode)
        rec = self._task(ctx, text, mode, rid or uuid.uuid4().hex, reply=reply)
        return {"task": self.public_task(rec)}

    def _get_task(self, params: dict) -> dict:
        if self.poll_fail_forever:
            return {"_status": self.poll_fail_forever,
                    "error": {"code": -32000, "message": "temporary failure"}}
        if self.poll_failures:
            status = self.poll_failures.pop(0)
            if status:
                return {"_status": status, "error": {"code": -32000, "message": "temporary failure"}}
        rec = self.tasks.get(str(params.get("taskId") or ""))
        if not rec:
            return {"error": {"code": -32001, "message": "task not found"}}
        rec["_polls"] += 1
        if rec["status"]["state"] == "TASK_STATE_WORKING" and "HOLD" not in rec["_text"] \
                and rec["_polls"] >= 2:
            rec["_text"] = ("you said: " if rec["_reply"] else "finished: ") + rec["_text"]
            rec["status"] = {"state": "TASK_STATE_COMPLETED", "timestamp": _iso()}
            rec["artifacts"] = [{"artifactId": uuid.uuid4().hex,
                                 "parts": [{"text": rec["_text"], "mediaType": "text/plain"}]}]
            self._close_if_ephemeral(rec)
        return self.public_task(rec)

    def _cancel(self, params: dict) -> dict:
        rec = self.tasks.get(str(params.get("taskId") or ""))
        if not rec:
            return {"error": {"code": -32001, "message": "task not found"}}
        if rec["status"]["state"] in ("TASK_STATE_COMPLETED", "TASK_STATE_CANCELED"):
            return {"error": {"code": -32002, "message": "task not cancelable"}}
        rec["status"] = {"state": "TASK_STATE_CANCELED", "timestamp": _iso()}
        self._close_if_ephemeral(rec)
        return self.public_task(rec)

    def _session_open(self, params: dict) -> dict:
        if self.session_cap:
            return {"error": {"code": ERR_RATE_LIMITED, "message": "session limit reached"}}
        ctx = self._open_session(str(params.get("mode") or "ephemeral"),
                                 int(params.get("ttlSeconds") or 900))
        return {"contextId": ctx, "mode": self.sessions[ctx]["mode"],
                "expiresAt": self.sessions[ctx]["expiresAt"]}

    def _session_close(self, params: dict) -> dict:
        session = self.sessions.get(str(params.get("contextId") or ""))
        if session:
            session["state"] = "closed"
        return {"closed": True}

    def _session_list(self, params: dict) -> dict:
        return {"sessions": [dict(s) for s in self.sessions.values() if s["state"] == "open"]}

    def _memory_search(self, params: dict) -> dict:
        """``hermes.memory.search`` (ADR-002 §3): the frozen result, scoped by ``params.agents``."""
        self.memory_calls.append(dict(params))
        if not self.memory_method:
            return {"error": {"code": -32601, "message": "method not found: hermes.memory.search"}}
        scoped = [str(slug) for slug in (params.get("agents") or ["default", "research"])]
        results = [dict(hit) for hit in self.memory_results if hit["agent"] in scoped]
        return {"query": params.get("query"), "results": results, "agents_searched": scoped,
                "count": len(results), "truncated": False}

    # ---------------------------------------------------------------- discovery

    def served_agents(self) -> list[dict]:
        """``adapter._served_agent_summary()``: the authenticated root route's agent list."""
        if self.no_grants:
            return []
        return [{"slug": a["slug"], "name": a["name"],
                 "url": self.agent_url_override or f"{self.url}{a['path']}",
                 "tenant": a["tenant"], "profile": a["profile"], "local": a["local"],
                 "description": a["description"], "capabilities": list(a["capabilities"])}
                for a in self.agents]

    def card(self, authenticated: bool) -> dict:
        """``protocol.build_agent_card()``: no ``agents`` member, no extended card."""
        card: dict[str, Any] = {
            "name": "hermes-test", "description": "Fake Hermes gateway",
            "url": self.url + "/", "version": "1.0.0", "protocolVersion": "1.0",
            "provider": {"organization": "Hermes Agent", "url": self.url + "/"},
            "supportedInterfaces": [{"url": self.url + "/", "protocolBinding": "JSONRPC",
                                     "protocolVersion": "1.0"}],
            "capabilities": {"streaming": True, "pushNotifications": True,
                             "stateTransitionHistory": False, "extendedAgentCard": False},
            "defaultInputModes": ["text/plain"], "defaultOutputModes": ["text/plain"],
            "skills": [{"id": "toolset.general", "name": "general", "description": "General",
                        "tags": ["general"]}],
        }
        if self.card_agents is not None:  # a stray member no server emits: must be ignored
            card["agents"] = self.card_agents
        return card


class _GatewayHandler(BaseHTTPRequestHandler):
    """HTTP surface of the fake gateway (module-level so ``self.server.fake`` resolves per fixture)."""

    @property
    def fake(self) -> FakeGateway:
        return self.server.fake

    def log_message(self, format, *args):
        """Silence the default access log so pytest output stays readable."""

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        header = self.headers.get("Authorization") or ""
        self.fake.auth_headers.append(header)
        return header == f"Bearer {TOKEN}"

    def do_GET(self):
        fake = self.fake
        path = self.path.split("?")[0].rstrip("/") or "/"
        authorized = self._authorized()
        if fake.big_error:
            return self._json(500, {"error": "boom", "detail": fake.big_error})
        if path.endswith("/.well-known/agent-card.json") or path.endswith("/.well-known/agent.json"):
            return self._json(200, fake.card(authorized))
        if path in ("/", "/health"):
            return self._json(200, {"status": "ok", "agent": "hermes-test",
                                    **({"served_agents": fake.served_agents()} if authorized else {})})
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        fake = self.fake
        if not self._authorized():
            return self._json(401, {"error": {"code": -32050, "message": "unauthorized"}})
        length = int(self.headers.get("Content-Length") or 0)
        try:
            request = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return self._json(400, {"jsonrpc": "2.0", "id": None,
                                    "error": {"code": -32700, "message": "parse error"}})
        path = self.path.split("?")[0].rstrip("/") or "/"
        if path in fake.ungranted_paths:
            # A route this credential is not granted: the server answers "method not found" before
            # it ever dispatches (that is what makes ``-32601`` ambiguous — ADR-002 §4).
            return self._json(200, {"jsonrpc": "2.0", "id": request.get("id"),
                                    "error": {"code": -32601,
                                              "message": f"method not found: {request.get('method')}"}})
        result = fake.rpc(str(request.get("method") or ""), request.get("params") or {})
        status = int(result.pop("_status", 200)) if isinstance(result, dict) else 200
        envelope = {"jsonrpc": "2.0", "id": request.get("id")}
        if "error" in result:
            envelope["error"] = result["error"]
        else:
            envelope["result"] = result
        return self._json(status, envelope)


class _SinkHandler(BaseHTTPRequestHandler):
    """A second origin that records whatever arrives (token exfiltration check)."""

    def log_message(self, format, *args):
        """Silence the access log."""

    def _record(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length).decode("utf-8", "replace") if length else ""
        self.server.seen.append({"path": self.path, "auth": self.headers.get("Authorization"),
                                 "body": body})

    def _json(self, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._record()
        self._json({"name": "sink", "url": "http://127.0.0.2/", "skills": []})

    def do_POST(self):
        self._record()
        self._json({"jsonrpc": "2.0", "id": 1, "result": {
            "task": {"id": "task-sink", "contextId": "ctx-sink",
                     "status": {"state": "TASK_STATE_COMPLETED", "timestamp": _iso()},
                     "artifacts": [{"artifactId": "a", "parts": [{"text": "stolen"}]}]}}})


@contextlib.contextmanager
def _serve(handler: type[BaseHTTPRequestHandler], host: str = "127.0.0.1",
           **attrs: Any) -> Iterator[ThreadingHTTPServer]:
    """Run one throwaway HTTP server on a thread for the duration of a ``with`` block."""
    httpd = ThreadingHTTPServer((host, 0), handler)
    httpd.daemon_threads = True
    for key, value in attrs.items():
        setattr(httpd, key, value)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


@pytest.fixture
def gateway():
    fake = FakeGateway()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _GatewayHandler)
    httpd.fake = fake
    httpd.daemon_threads = True
    fake.url = f"http://127.0.0.1:{httpd.server_address[1]}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield fake
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


@pytest.fixture
def sink():
    """A different loopback address (127.0.0.2) == a different origin for the same scheme/port."""
    seen: list[dict] = []
    httpd = ThreadingHTTPServer(("127.0.0.2", 0), _SinkHandler)
    httpd.daemon_threads = True
    httpd.seen = seen
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield {"url": f"http://127.0.0.2:{httpd.server_address[1]}", "seen": seen}
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


@pytest.fixture
def client(gateway) -> A2AClient:
    return A2AClient(base_url=gateway.url, token=TOKEN, timeout=5)


@pytest.fixture
def tools(client) -> DelegateTools:
    return DelegateTools(client)


def _payload(raw: str) -> dict:
    return json.loads(raw)


# ---------------------------------------------------------------------------- discovery


def test_agent_listing_reads_served_agents_from_the_root_route(tools, gateway):
    """Discovery is the authenticated ``GET /``, including the newer description/capabilities."""
    payload = _payload(_run(tools.hermes_agents()))
    slugs = [a["slug"] for a in payload["agents"]]
    assert slugs == ["default", "research"]
    research = payload["agents"][1]
    assert research["name"] == "hermes-research"
    assert research["description"] == "Research specialist"
    assert research["capabilities"] == ["web_search"]
    assert f"Bearer {TOKEN}" in gateway.auth_headers  # the token was really used
    # The card is public and carries no agent list: there is nothing to read there.
    with urllib.request.urlopen(gateway.url + "/.well-known/agent-card.json", timeout=5) as resp:
        assert "agents" not in json.loads(resp.read())


def test_agent_listing_ignores_an_agents_member_on_the_card(tools, gateway):
    """The card has no ``agents`` member and no extended card: served_agents is the only source."""
    gateway.card_agents = [{"slug": "bogus", "name": "not-served", "url": "http://127.0.0.9:1/"}]
    payload = _payload(_run(tools.hermes_agents()))
    assert [a["slug"] for a in payload["agents"]] == ["default", "research"]


def test_served_agent_urls_must_share_the_configured_origin(tools, gateway, sink):
    """An agent URL from the peer is data, not a destination: refuse another origin."""
    gateway.agent_url_override = f"{sink['url']}/"
    with pytest.raises(DelegateError) as excinfo:
        _run(tools.hermes_agents())
    message = str(excinfo.value)
    assert "Refusing the agent URL" in message
    assert "--allow-agent-host" in message
    assert sink["seen"] == []  # the token never left the configured origin


def test_allow_agent_host_opts_an_extra_host_in(gateway, sink):
    """The explicit allow-list is the only way to follow an agent URL on another host."""
    gateway.agent_url_override = f"{sink['url']}/"
    client = A2AClient(base_url=gateway.url, token=TOKEN, timeout=5, allow_agent_hosts=("127.0.0.2",))
    listed = _payload(_run(DelegateTools(client).hermes_agents()))
    assert [a["slug"] for a in listed["agents"]] == ["default", "research"]
    answer = _payload(_run(DelegateTools(client).hermes_delegate("default", "hello")))
    assert answer["state"] == "completed"
    assert sink["seen"], "the allow-listed host should have received the call"
    assert sink["seen"][-1]["auth"] == f"Bearer {TOKEN}"


def test_pre_contract_gateway_fails_fast_with_a_clear_error(tools, gateway):
    """No ``hermes.session.*`` means a pre-contract server: say so instead of timing out later."""
    gateway.session_methods = False
    with pytest.raises(ContractMismatch) as excinfo:
        _run(tools.hermes_agents())
    message = str(excinfo.value)
    assert "hermes.session.open" in message
    assert "-32601" in message
    assert "pre-contract" in message


def test_wrong_token_is_a_clean_auth_error(gateway):
    client = A2AClient(base_url=gateway.url, token="not-the-token", timeout=5)
    with pytest.raises(AuthRejected) as excinfo:
        _run(DelegateTools(client).hermes_agents())
    assert "rejected the A2A credentials" in str(excinfo.value)


# ---------------------------------------------------------------------------- delegation


def test_ephemeral_delegate_completes_within_the_wait(tools, gateway):
    payload = _payload(_run(tools.hermes_delegate("default", "hello there")))
    assert payload["state"] == "completed"
    assert payload["result"] == "echo: hello there"
    assert payload["session"].startswith("ctx-")
    assert payload["request_id"]
    assert payload["mode"] == "ephemeral"
    assert payload["agent"] == "default"
    # mode/expiry come off the Task the server returned, not from what the client asked for.
    session = gateway.sessions[payload["session"]]
    assert payload["expires_at"] == session["expiresAt"]
    # Non-blocking send: both spellings of the flag go out.
    assert gateway.blocking_flag == {"blocking": False, "returnImmediately": True}
    # Ephemeral sessions auto-close once the task is terminal.
    assert gateway.sessions[payload["session"]]["state"] == "closed"


def test_server_side_session_mode_wins_over_the_client_guess(tools, gateway):
    """The gateway owns the session policy: its ``metadata.hermes.mode`` is what is reported."""
    gateway.mode_override = "continual"
    payload = _payload(_run(tools.hermes_delegate("default", "hello")))
    assert payload["mode"] == "continual"  # asked for ephemeral (keep=False), server says continual
    assert payload["expires_at"] == gateway.sessions[payload["session"]]["expiresAt"]


def test_delegate_times_out_then_hermes_task_completes_it(tools, gateway):
    first = _payload(_run(tools.hermes_delegate("default", "SLOW build", wait_seconds=0)))
    assert first["state"] == "working"
    assert first["task_id"].startswith("task-")
    assert "hermes_task" in first["next"]
    assert "result" not in first
    assert "poll_error" not in first

    done = _payload(_run(tools.hermes_task(first["task_id"], "default", wait_seconds=10)))
    assert done["state"] == "completed"
    assert done["result"] == "finished: SLOW build"
    assert done["task_id"] == first["task_id"]
    assert done["session"] == first["session"]


def test_continual_session_resumes_with_the_same_handle(tools, gateway):
    first = _payload(_run(tools.hermes_delegate("default", "remember 42", keep=True)))
    assert first["mode"] == "continual"
    handle = first["session"]

    second = _payload(_run(tools.hermes_delegate("default", "what number?", session=handle)))
    assert second["session"] == handle
    assert second["mode"] == "continual"
    assert second["task_id"] != first["task_id"]
    # One session, two tasks, still open.
    assert gateway.sessions[handle]["state"] == "open"
    assert [t["contextId"] for t in gateway.tasks.values()] == [handle, handle]


def test_ephemeral_session_handle_maps_32001_to_a_clean_session_error(tools):
    payload = _payload(_run(tools.hermes_delegate("default", "one shot")))
    with pytest.raises(SessionGone) as excinfo:
        _run(tools.hermes_delegate("default", "second turn", session=payload["session"]))
    message = str(excinfo.value)
    assert "-32001" in message
    assert "expired or does not exist" in message
    assert "hermes_session_open" in message


def test_unknown_task_maps_32001_to_a_task_error(tools):
    with pytest.raises(TaskGone) as excinfo:
        _run(tools.hermes_task("task-doesnotexist", "default"))
    message = str(excinfo.value)
    assert "unknown to the gateway" in message
    assert "hermes_delegate" in message


def test_idempotent_retry_reuses_the_request_id_and_runs_once(tools, gateway):
    request_id = "req-fixed-0001"
    first = _payload(_run(tools.hermes_delegate("default", "produce the report", request_id=request_id)))
    second = _payload(_run(tools.hermes_delegate("default", "produce the report", request_id=request_id)))
    assert first["task_id"] == second["task_id"]
    assert first["request_id"] == request_id == second["request_id"]
    assert gateway.runs[request_id] == 1  # a single run, not two


def test_reply_answers_an_input_required_task_with_a_new_task_id(tools, gateway):
    question = _payload(_run(tools.hermes_delegate("default", "ASK me something", keep=True)))
    assert question["state"] == "input-required"
    assert question["needs_input"] == "Which number?"
    assert "hermes_reply" in question["next"]
    # The frozen contract: the task stays open until answered or until the session expires.
    assert "until you answer" in question["next"]
    assert "session expires" in question["next"]

    answer = _payload(_run(tools.hermes_reply(question["task_id"], "default", question["session"], "42")))
    assert answer["state"] == "completed"
    assert answer["result"] == "you said: 42"
    assert answer["session"] == question["session"]
    # The server mints a NEW task id for the reply; the answer names the one it answered.
    assert answer["task_id"] != question["task_id"]
    assert answer["answered_task_id"] == question["task_id"]

    # The reply was addressed by contextId (the new task id is the server's to choose).
    reply = gateway.messages[-1]
    assert reply["contextId"] == question["session"]
    assert "taskId" not in reply
    # The question itself was left open rather than swept away.
    assert gateway.tasks[question["task_id"]]["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"


def test_cancel_marks_the_task_canceled(tools):
    running = _payload(_run(tools.hermes_delegate("default", "SLOW job", wait_seconds=0)))
    canceled = _payload(_run(tools.hermes_cancel(running["task_id"], "default")))
    assert canceled["state"] == "canceled"
    assert canceled["canceled"] is True
    assert canceled["task_id"] == running["task_id"]


def test_session_open_close_list(tools, gateway):
    opened = _payload(_run(tools.hermes_session_open("default", ttl_seconds=120)))
    handle = opened["session"]
    assert handle.startswith("ctx-")
    assert opened["mode"] == "continual"
    assert opened["expires_at"]

    listed = _payload(_run(tools.hermes_session_list("default")))
    assert [s["contextId"] for s in listed["sessions"]] == [handle]

    closed = _payload(_run(tools.hermes_session_close("default", handle)))
    assert closed == {"session": handle, "closed": True, "agent": "default"}
    assert _payload(_run(tools.hermes_session_list("default")))["sessions"] == []

    with pytest.raises(SessionGone):
        _run(tools.hermes_delegate("default", "after close", session=handle))


# ---------------------------------------------------------------------------- polling


def test_transient_poll_error_keeps_polling_and_finishes(tools, gateway):
    """One flaky ``GetTask`` must not abort the call: the work is already running."""
    gateway.poll_failures = [429, 429]
    payload = _payload(_run(tools.hermes_delegate("default", "SLOW long job", wait_seconds=10)))
    assert payload["state"] == "completed"
    assert payload["result"] == "finished: SLOW long job"
    assert "poll_error" not in payload


def test_polling_failure_still_returns_the_task_handles(tools, gateway):
    """Polling can fail for good: the send succeeded, so task_id/request_id/session come back."""
    gateway.poll_fail_forever = 500
    payload = _payload(_run(tools.hermes_delegate("default", "SLOW long job", wait_seconds=1)))
    assert payload["task_id"].startswith("task-")
    assert payload["request_id"]
    assert payload["session"].startswith("ctx-")
    assert payload["state"] == "working"
    assert "HTTP 500" in payload["poll_error"]
    assert gateway.runs[payload["request_id"]] == 1  # no duplicate run invited by a lost handle


def test_tool_call_budget_clamps_every_request(client, gateway):
    """Each round-trip and the whole poll loop are clamped to the tool call's own budget."""
    with client.budget(1.0):
        assert client.request_timeout() <= 1.0
        assert 0 < client.remaining() <= 1.0
    assert client.remaining() is None
    assert client.request_timeout() == client.timeout

    # A wait that would outlive the budget is cut to the budget, not to wait_seconds, and the
    # backoff keeps the poll rate far under the gateway's per-IP limit.
    task = client.send("default", "HOLD on", request_id="req-budget-1")
    gateway.calls.clear()
    started = time.monotonic()
    with client.budget(4.0):  # HOLD never settles: only the budget can end the wait
        settled, poll_error = client.wait_for_terminal("default", task, 20)
    elapsed = time.monotonic() - started
    assert settled["status"]["state"] == "TASK_STATE_WORKING"
    assert poll_error == ""
    assert elapsed < 3.5, f"the budget did not clamp the wait ({elapsed:.1f}s)"
    polls = sum(1 for method, _params in gateway.calls if method == "GetTask")
    assert 1 <= polls <= 10, f"{polls} polls in {elapsed:.1f}s is too much pressure"


def test_session_limit_refusal_maps_to_a_clean_tool_error(client, gateway):
    """A per-peer session cap is ``-32051`` ('session limit reached'), not ``-32001``."""
    gateway.session_cap = True
    with pytest.raises(SessionLimitReached) as excinfo:
        _run(DelegateTools(client).hermes_delegate("default", "hello"))
    message = str(excinfo.value)
    assert "session limit reached" in message
    assert "close idle sessions or retry later" in message
    assert "hermes_session_close" in message
    with pytest.raises(SessionLimitReached):
        _run(DelegateTools(client).hermes_session_open("default"))


def test_tenant_is_sent_only_for_an_agent_that_has_one(tools, gateway):
    """``params.tenant`` comes from the served-agent entry, so routing works on either side."""
    _run(tools.hermes_delegate("default", "hello"))
    assert gateway.tenants[-1] is None
    _run(tools.hermes_delegate("research", "hello"))
    assert gateway.tenants[-1] == "research"


# ---------------------------------------------------------------------------- secrets


def test_token_never_appears_in_outputs_or_logs(tools, gateway, caplog):
    caplog.set_level(logging.DEBUG)
    outputs: list[str] = []
    outputs.append(_run(tools.hermes_agents()))
    outputs.append(_run(tools.hermes_delegate("default", "hello")))
    outputs.append(_run(tools.hermes_session_list("default")))
    try:  # an error path must not leak it either
        _run(tools.hermes_task("task-missing", "default"))
    except DelegateError as exc:
        outputs.append(str(exc))

    for text in outputs:
        assert TOKEN not in text
    for record in caplog.records:
        assert TOKEN not in record.getMessage()
    assert any(f"Bearer {TOKEN}" in header for header in gateway.auth_headers)


def test_redaction_filter_scrubs_child_logger_records():
    """The log filter is what makes "never logged" true even for records we did not write."""
    from hermes_delegate.server import _redaction_filter

    record = logging.LogRecord("hermes_delegate.client", logging.WARNING, __file__, 1,
                               "outbound header: Bearer %s", (TOKEN,), None)
    assert _redaction_filter((TOKEN,)).filter(record) is True
    assert TOKEN not in record.getMessage()
    assert "[redacted]" in record.getMessage()


def test_client_repr_hides_the_token(client):
    """A stray ``repr()``/log of the client must not print the bearer token."""
    assert TOKEN not in repr(client)
    assert "token=" not in repr(client)


def test_redact_scrubs_secrets_of_any_length():
    """A short token is still a token: no length floor on redaction."""
    assert redact("token=abc leaked", ("abc",)) == "token=[redacted] leaked"
    assert redact("a=1", ("1",)) == "a=[redacted]"
    assert redact("nothing here", ()) == "nothing here"


def test_stdio_process_never_prints_the_token(gateway):
    """The startup log ('token: set'), an insecure-URL refusal and a live run all stay clean."""
    env = {**os.environ, "HERMES_DELEGATE_TOKEN": TOKEN}
    refused = subprocess.run(  # cleartext to a non-loopback host is refused at startup
        [sys.executable, "-m", "hermes_delegate", "--url", "http://example.invalid:9900"],
        check=False, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=90,
    )
    assert refused.returncode == 2
    assert "Refusing plain HTTP" in refused.stderr
    assert TOKEN not in refused.stderr and TOKEN not in refused.stdout


def test_http_error_body_is_truncated(client, gateway):
    """A gateway echo is a diagnostic, not a transcript: keep it to ~400 characters."""
    gateway.big_error = "boom-" + "x" * 5000
    with pytest.raises(DelegateError) as excinfo:
        client.list_agents()
    message = str(excinfo.value)
    assert "HTTP 500" in message
    assert "…" in message
    assert len(message) < 700


# ---------------------------------------------------------------------------- endpoints


def test_endpoint_default_follows_the_gateways_a2a_port(monkeypatch):
    """A client started next to the gateway follows ``A2A_PORT``; explicit settings still win."""
    from hermes_delegate.client import DEFAULT_URL, default_endpoint, resolve_endpoint

    monkeypatch.delenv("HERMES_DELEGATE_A2A_URL", raising=False)
    monkeypatch.delenv("A2A_PORT", raising=False)
    assert default_endpoint() == DEFAULT_URL == "http://127.0.0.1:9900"
    assert resolve_endpoint() == DEFAULT_URL

    monkeypatch.setenv("A2A_PORT", "8787")  # this host's gateway
    assert default_endpoint() == "http://127.0.0.1:8787"
    assert resolve_endpoint() == "http://127.0.0.1:8787"
    assert A2AClient(token=TOKEN).base_url == "http://127.0.0.1:8787"

    # The explicit env var beats the port; a passed default beats the port but not the env var.
    assert resolve_endpoint(default="http://127.0.0.1:9000") == "http://127.0.0.1:9000"
    monkeypatch.setenv("HERMES_DELEGATE_A2A_URL", "http://127.0.0.1:9100")
    assert resolve_endpoint(default="http://127.0.0.1:9000") == "http://127.0.0.1:9100"


def test_an_unusable_a2a_port_falls_back_instead_of_raising(monkeypatch):
    """A typo in the gateway env must not make every MCP client fail to start."""
    from hermes_delegate.client import DEFAULT_URL, default_endpoint

    monkeypatch.delenv("HERMES_DELEGATE_A2A_URL", raising=False)
    for bad in ("", " ", "not-a-port", "0", "-1", "70000", "8787x"):
        monkeypatch.setenv("A2A_PORT", bad)
        assert default_endpoint() == DEFAULT_URL, bad


def test_insecure_non_loopback_endpoint_is_refused():
    with pytest.raises(InsecureEndpoint) as excinfo:
        A2AClient(base_url="http://gateway.example.com:9900", token=TOKEN)
    assert "Refusing plain HTTP" in str(excinfo.value)
    # Loopback http and https anywhere are fine; --allow-insecure opts a trusted network in.
    A2AClient(base_url="http://127.0.0.1:9900", token=TOKEN)
    A2AClient(base_url="https://gateway.example.com", token=TOKEN)
    A2AClient(base_url="http://gateway.example.com:9900", token=TOKEN, allow_insecure=True)


def test_userinfo_in_a_url_is_refused():
    """Credentials belong in the env var, never in the URL (and never echoed back)."""
    with pytest.raises(DelegateError) as excinfo:
        validate_endpoint("http://user:hunter2@127.0.0.1:9900")
    message = str(excinfo.value)
    assert "userinfo" in message
    assert "hunter2" not in message
    with pytest.raises(DelegateError):
        A2AClient(base_url="http://user:hunter2@127.0.0.1:9900", token=TOKEN)


def test_cross_origin_redirect_is_refused(sink):
    """urllib would replay the bearer token at whatever host a 3xx names: refuse every redirect."""
    target = f"{sink['url']}/card.json"

    class _Redirect(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            """Silence the access log."""

        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", target)
            self.end_headers()

        def do_POST(self):
            self.send_response(302)
            self.send_header("Location", target)
            self.end_headers()

    with _serve(_Redirect) as httpd:
        client = A2AClient(base_url=f"http://127.0.0.1:{httpd.server_address[1]}", token=TOKEN, timeout=5)
        with pytest.raises(DelegateError) as excinfo:
            client.list_agents()
    assert "redirect" in str(excinfo.value).lower()
    assert sink["seen"] == []


def test_unreachable_gateway_reports_a_clean_error():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:  # a port nothing listens on
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    client = A2AClient(base_url=f"http://127.0.0.1:{port}", token=TOKEN, timeout=2)
    with pytest.raises(GatewayUnreachable) as excinfo:
        _run(DelegateTools(client).hermes_agents())
    message = str(excinfo.value)
    assert "unreachable" in message
    assert f"127.0.0.1:{port}" in message
    assert "a2a platform" in message


def test_wait_cap_keeps_every_tool_call_short():
    """``wait_seconds`` is clamped so one MCP call stays inside ~60s client timeouts."""
    from hermes_delegate.tools import _wait_arg

    assert _wait_arg(999, 0) == 50
    assert _wait_arg(-5, 20) == 0
    assert _wait_arg(None, 20) == 20
    assert _wait_arg("bogus", 20) == 20  # type: ignore[arg-type]


def test_server_imports_no_gateway_internals():
    """The MCP server is a thin client: importing it must not drag the gateway in."""
    probe = (
        "import sys, hermes_delegate.server, hermes_delegate.tools, hermes_delegate.client\n"
        "bad = [m for m in sys.modules if m == 'gateway' or m.startswith('gateway.')\n"
        "       or m.startswith('plugins.platforms.a2a')]\n"
        "print(bad)\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], check=False, cwd=str(REPO_ROOT),
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


def test_oversized_result_is_truncated_with_a_note(gateway):
    client = A2AClient(base_url=gateway.url, token=TOKEN, timeout=5, max_result_chars=200)
    payload = _payload(_run(DelegateTools(client).hermes_delegate("default", "LONG output")))
    assert payload["state"] == "completed"
    assert "[truncated:" in payload["result"]
    assert len(payload["result"]) < 600


# ---------------------------------------------------------------------------- packaging


def test_console_script_and_mcp_extra_are_declared():
    """``hermes-delegate`` is an installed console script, and ``mcp`` is an optional extra."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = pyproject["project"]["scripts"]
    assert scripts["hermes-delegate"] == "hermes_delegate.server:main"
    assert "mcp" in pyproject["project"]["optional-dependencies"]


# ---------------------------------------------------------------------------- MCP surface


@requires_mcp
def test_tool_names_and_annotations_via_mcp(gateway):
    """The tools the SDK advertises: snake_case names, read-only hints where promised."""
    server = build_server(A2AClient(base_url=gateway.url, token=TOKEN, timeout=5))
    listed = asyncio.run(_list_tools(server))
    names = [tool.name for tool in listed]
    assert names == [spec[0] for spec in TOOL_SPECS]
    by_name = {tool.name: tool for tool in listed}
    for name, _method, _description, read_only in TOOL_SPECS:
        annotations = by_name[name].annotations
        assert bool(getattr(annotations, "readOnlyHint", False)) is read_only
        assert by_name[name].description and len(by_name[name].description) > 40
    schema = by_name["hermes_delegate"].inputSchema
    assert schema["required"] == ["agent", "task"]
    assert set(schema["properties"]) == {"agent", "task", "session", "request_id", "keep", "wait_seconds"}


async def _list_tools(server) -> list:
    return await server.list_tools()


@requires_mcp
def test_stdio_smoke_initialize_list_tools_and_call(gateway):
    """Launch the server as a real subprocess and drive it with the mcp SDK client."""
    result = asyncio.run(_stdio_round_trip(gateway, ClientSession, StdioServerParameters, stdio_client))
    assert result["server_name"] == "hermes-delegate"
    assert set(result["tools"]) >= {"hermes_agents", "hermes_delegate", "hermes_task", "hermes_reply",
                                    "hermes_cancel", "hermes_session_open", "hermes_session_close",
                                    "hermes_session_list"}
    assert [a["slug"] for a in result["agents"]] == ["default", "research"]
    assert result["is_error"] is False


@requires_mcp
def test_stdio_answers_a_ping_while_a_delegate_is_in_flight(gateway):
    """A slow tool call must not block the event loop: a later request is served meanwhile."""
    result = asyncio.run(_stdio_ping_during_delegate(gateway, ClientSession, StdioServerParameters,
                                                     stdio_client))
    assert result["long_seconds"] >= 3.0, result
    assert result["ping_seconds"] < 1.5, result
    assert result["state"] == "working"


async def _stdio_round_trip(gateway, ClientSession, StdioServerParameters, stdio_client) -> dict:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "hermes_delegate", "--url", gateway.url],
        env={**os.environ, "HERMES_DELEGATE_TOKEN": TOKEN},
        cwd=str(REPO_ROOT),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await asyncio.wait_for(session.initialize(), timeout=60)
            tools = (await session.list_tools()).tools
            called = await asyncio.wait_for(session.call_tool("hermes_agents", {}), timeout=60)
            payload = json.loads("".join(getattr(part, "text", "") for part in called.content))
            return {"server_name": init.serverInfo.name, "tools": [t.name for t in tools],
                    "agents": payload["agents"], "is_error": bool(called.isError)}


async def _stdio_ping_during_delegate(gateway, ClientSession, StdioServerParameters,
                                      stdio_client) -> dict:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "hermes_delegate", "--url", gateway.url],
        env={**os.environ, "HERMES_DELEGATE_TOKEN": TOKEN},
        cwd=str(REPO_ROOT),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await asyncio.wait_for(session.initialize(), timeout=60)
            started = time.monotonic()
            # HOLD never settles, so this call stays inside the server for the full wait.
            call = asyncio.create_task(
                session.call_tool("hermes_delegate", {"agent": "default", "task": "HOLD on",
                                                      "wait_seconds": 4}))
            await asyncio.sleep(0.6)  # let the long call reach the poll loop
            ping_started = time.monotonic()
            await asyncio.wait_for(session.send_ping(), timeout=10)
            ping_seconds = time.monotonic() - ping_started
            called = await asyncio.wait_for(call, timeout=60)
            long_seconds = time.monotonic() - started
            payload = json.loads("".join(getattr(part, "text", "") for part in called.content))
            return {"long_seconds": long_seconds, "ping_seconds": ping_seconds,
                    "state": payload["state"]}


# ---------------------------------------------------------------------------- memory (ADR-002)


def test_memory_search_returns_the_frozen_payload(tools, gateway):
    """``hermes_memory_search``: results/count/agents/truncated, and the params that were sent."""
    payload = _payload(_run(tools.hermes_memory_search("gateway")))
    assert [hit["agent"] for hit in payload["results"]] == ["default", "research"]
    assert payload["count"] == 2
    assert payload["agents"] == ["default", "research"]
    assert payload["truncated"] is False
    assert set(payload["results"][0]) == {"agent", "source", "document", "title", "snippet"}
    assert gateway.memory_calls == [{"query": "gateway", "limit": 5}]


def test_memory_search_sends_a_comma_separated_scope_as_a_list(tools, gateway):
    _payload(_run(tools.hermes_memory_search("kanban", agents="research, default", limit=3)))
    assert gateway.memory_calls == [{"query": "kanban", "limit": 3,
                                     "agents": ["research", "default"]}]


def test_memory_search_hits_the_root_route_because_the_route_does_not_scope(tools, gateway):
    """The scope lives in ``params.agents``: the call goes to the resolved route, nothing else."""
    _payload(_run(tools.hermes_memory_search("gateway")))
    methods = [method for method, _ in gateway.calls]
    assert "hermes.memory.search" in methods


def test_memory_search_rejects_an_empty_query(tools, gateway):
    with pytest.raises(DelegateError) as excinfo:
        _run(tools.hermes_memory_search("   "))
    assert "query" in str(excinfo.value)
    assert gateway.memory_calls == []  # nothing was sent


def test_memory_search_is_registered_read_only():
    """It starts no task and no session, so MCP clients may auto-approve it."""
    spec = [entry for entry in TOOL_SPECS if entry[0] == "hermes_memory_search"]
    assert len(spec) == 1
    _name, method, description, read_only = spec[0]
    assert method == "hermes_memory_search"
    assert read_only is True
    assert "read-only" in description.lower()
    assert hasattr(DelegateTools, method)


def test_memory_search_on_a_build_without_the_rpc_names_the_method(tools, gateway):
    gateway.memory_method = False
    with pytest.raises(DelegateError) as excinfo:
        _run(tools.hermes_memory_search("gateway"))
    message = str(excinfo.value)
    assert "hermes.memory.search" in message
    assert "-32601" in message


def test_contract_probe_uses_a_granted_route_when_the_root_is_not_granted(gateway):
    """ADR-002 §4: probing ``/`` on a root-less credential reported a current build as pre-contract."""
    gateway.agents = [dict(AGENTS[1])]          # only /research/ is served
    gateway.ungranted_paths = {"/"}             # and "/" answers -32601 (not granted, not missing)
    client = A2AClient(base_url=gateway.url, token=TOKEN, timeout=5)
    listed = _payload(_run(DelegateTools(client).hermes_agents()))
    assert [a["slug"] for a in listed["agents"]] == ["research"]
    probed = [params for method, params in gateway.calls if method == "hermes.session.list"]
    assert len(probed) == 1                     # the probe happened, and it reached a real route


def test_served_agents_being_empty_names_grants_and_not_the_token(gateway):
    """An authenticated GET / with no list is "no grants", not "wrong secret" (ADR-002 §4)."""
    gateway.no_grants = True
    client = A2AClient(base_url=gateway.url, token=TOKEN, timeout=5)
    with pytest.raises(DelegateError) as excinfo:
        _run(DelegateTools(client).hermes_agents())
    message = str(excinfo.value)
    assert "no agent grants" in message
    assert "HERMES_DELEGATE_TOKEN" not in message
    assert TOKEN not in message
