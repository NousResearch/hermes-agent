"""A2A inbound adapter: stdlib http.server (daemon thread) serving the Agent Card, /metrics and
JSON-RPC (message/send, message/stream SSE, tasks/*, push-config CRUD). Inbound tasks are framed
(security.wrap_inbound) and routed into the LIVE gateway session; ``send()`` fulfils the per-task
Future the HTTP handler blocks on. No token configured => binds 127.0.0.1 only."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import re
import socket
import threading
import time
import urllib.parse
import urllib.request
from collections import OrderedDict, deque
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FuturesTimeout
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType, ProcessingOutcome
from gateway.config import Platform
from gateway.platforms._shared import coerce_port as _to_int, get_scoped_secret as _get_scoped_secret

from . import grants, protocol, security, sessions

logger = logging.getLogger(__name__)

_DEFAULT_PORT = 9900
# seconds: orphan grace floor / ceiling / watchdog period. The ceiling keeps the sweep
# meaningful when A2A_REPLY_TIMEOUT is absurd (1e18 would never fail an orphan).
_MIN_ORPHAN_TIMEOUT, _MAX_ORPHAN_TIMEOUT, _WATCHDOG_INTERVAL = 300, 86400, 60
# One text for every way a reply misses its window (HTTP wait, watchdog sweep): a peer must not be
# able to tell which thread noticed.
_REPLY_TIMEOUT_TEXT = "[agent did not reply in time]"
# Background work (non-blocking runs + profile forwards) runs on ONE bounded pool: the per-task
# thread this replaces was unbounded, and a slow destination could pile up hundreds of them.
_DEFAULT_REPLY_TIMEOUT = 300.0
_DEFAULT_FORWARD_WORKERS, _MAX_FORWARD_WORKERS = 8, 64
# Admitted background work = workers + one queued per worker. Beyond it a task is refused (and
# counted) instead of growing the backlog without bound.
_FORWARD_BACKLOG_PER_WORKER = 1
_FORWARD_BUSY = (
    "A2A is at capacity: {running} background task(s) running and {queued} queued "
    "(A2A_FORWARD_WORKERS={workers}). Retry shortly."
)

_MAX_BODY = 1_048_576  # 1MB max request body — prevents DoS via memory exhaustion
_SSE_KEEPALIVE = 5  # seconds between SSE keepalive comments
# seconds a concurrent retry waits for the winning claim's task record to exist before answering
# from the claim row alone. The winner registers it immediately after claiming; this only covers
# the gap between the two statements.
_CLAIM_WAIT = 2.0
_DEFAULT_DESCRIPTION = "Hermes Agent — a general-purpose agent reachable over A2A."
# The root Agent Card is public discovery (ADR-002 Discovery amendment): both spellings, matched on
# the raw path before routing, so an unauthenticated A2A client can read `securitySchemes` first.
_ROOT_CARD_PATHS = frozenset({"/.well-known/agent-card.json", "/.well-known/agent.json"})
# hermes.session.list page cap: an unbounded list would let one peer ask the server to serialize
# every session it ever opened into a single JSON-RPC response.
_SESSION_LIST_PAGE = 100

_ok = protocol.jsonrpc_result
_err = protocol.jsonrpc_error

# (adapter handler, v1.0 PascalCase method per §5.3/§9.4, *legacy slash aliases still accepted)
_METHOD_TABLE = (
    ("_rpc_message_send", "SendMessage", "message/send"),
    ("_rpc_message_stream", "SendStreamingMessage", "message/stream"),
    ("_rpc_tasks_get", "GetTask", "tasks/get"),
    ("_rpc_tasks_list", "ListTasks", "tasks/list"),
    ("_rpc_tasks_cancel", "CancelTask", "tasks/cancel"),
    ("_rpc_tasks_subscribe", "SubscribeToTask", "tasks/subscribe"),
    ("_rpc_push_config_create", "CreateTaskPushNotificationConfig", "tasks/pushNotificationConfig/create",
     "tasks/pushNotificationConfig/set", "tasks/pushNotification/set"),
    ("_rpc_push_config_get", "GetTaskPushNotificationConfig", "tasks/pushNotificationConfig/get"),
    ("_rpc_push_config_list", "ListTaskPushNotificationConfigs", "tasks/pushNotificationConfig/list"),
    ("_rpc_push_config_delete", "DeleteTaskPushNotificationConfig", "tasks/pushNotificationConfig/delete"),
    # Delegation sessions (ADR-001). These have no legacy alias: they are new names.
    ("_rpc_session_open", "hermes.session.open"),
    ("_rpc_session_close", "hermes.session.close"),
    ("_rpc_session_list", "hermes.session.list"),
    # Read-only cross-profile memory (ADR-002 §3); served on any granted route.
    ("_rpc_memory_search", "hermes.memory.search"),
)
# JSON-RPC method -> (adapter handler name, is_v1)
_METHODS: dict[str, tuple[str, bool]] = {
    m: (handler, i == 0) for handler, *methods in _METHOD_TABLE for i, m in enumerate(methods)
}


class SessionRefused(Exception):
    """An inbound send named a session this caller may not use (ADR-001).

    Raised out of ``_prepare_task`` so the two RPC entry points can answer with a JSON-RPC error
    (``-32001 context not found``) instead of a Task.
    """

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


def _reply_timeout() -> float:
    """Seconds to wait for the agent to answer an inbound task (``A2A_REPLY_TIMEOUT``).

    Scoped read: under multiplexing ``os.environ`` is the launch profile's, so a secondary must not
    inherit the default's window. Deployments run 1800s; the fallback is only what an unset var gets.
    """
    raw = _get_scoped_secret("A2A_REPLY_TIMEOUT")
    try:
        return max(1.0, float(raw)) if raw not in (None, "") else _DEFAULT_REPLY_TIMEOUT
    except (ValueError, TypeError):
        return _DEFAULT_REPLY_TIMEOUT


def _forward_workers() -> int:
    """Worker threads for background work — non-blocking runs and profile forwards
    (``A2A_FORWARD_WORKERS``).

    Scoped for the same reason as ``_reply_timeout``: one thread per task was unbounded, so a burst
    of non-blocking delegations could open hundreds of OS threads in the gateway process.
    """
    raw = _get_scoped_secret("A2A_FORWARD_WORKERS")
    try:
        return max(1, min(_MAX_FORWARD_WORKERS, int(str(raw).strip())))
    except (TypeError, ValueError):
        return _DEFAULT_FORWARD_WORKERS


def _orphan_timeout() -> float:
    """Orphan grace must never expire before a configured reply window, but stays bounded."""
    return min(float(_MAX_ORPHAN_TIMEOUT), max(float(_MIN_ORPHAN_TIMEOUT), _reply_timeout()))


def _default_agent_name() -> str:
    # Scope-aware: a secondary multiplex profile must not borrow the default profile's A2A_AGENT_NAME.
    name = _get_scoped_secret("A2A_AGENT_NAME", "").strip()
    if name:
        return name
    try:
        import socket
        return f"hermes-{socket.gethostname()}"
    except Exception:
        return "hermes-agent"


def _clean_slug(value: str) -> str:
    """URL-safe-ish single-segment slug for a served agent ("" for the root agent)."""
    slug = str(value or "").strip().strip("/")
    return "" if slug in ("", "default", "root") else slug.split("/")[0]


def _join_url(base: str, prefix: str) -> str:
    base = (base or "").strip() or "/"
    base = base if base.endswith("/") else base + "/"
    prefix = (prefix or "").strip("/")
    return urllib.parse.urljoin(base, prefix + "/") if prefix else base


def _active_profile_name() -> str:
    try:
        from hermes_cli.profiles import get_active_profile_name
        return get_active_profile_name() or "default"
    except Exception:
        return os.getenv("HERMES_PROFILE", "default") or "default"


def secondary_under_multiplex() -> bool:
    """True when this adapter is being built for a non-default profile inside ONE multiplexed
    gateway process (the shipped default: the default profile's gateway serves every profile).

    Such a profile's own ``.env`` is not evidence that it should expose an inbound A2A server: a
    copied ``.env`` carries the DEFAULT profile's ``A2A_PORT``, and there is no second process to
    bind it. Live (tierprobe): the copy made a secondary profile retry 8787 every 5 minutes,
    ``[Errno 98] Address already in use`` / ``a2a failed to connect (profile: tierprobe)``.

    A profile that runs its OWN gateway (``gateway.standalone``, or a single-profile process) is not
    a secondary: ``is_multiplex_active()`` is false there and env enablement keeps working.
    """
    try:
        from agent.secret_scope import is_multiplex_active
        if not is_multiplex_active():
            return False
    except Exception:
        return False
    return _active_profile_name() != "default"


# (bind host, port) -> profile serving it, for the listeners THIS process owns. One listener per
# address per gateway: a sibling profile must not bind a port a sibling already serves (a second
# socket cannot exist, and a reconnect loop only spams the log). Every read/write takes the lock;
# the dict itself is never touched without it.
_LISTENERS: dict[tuple[str, int], str] = {}
_LISTENERS_LOCK = threading.Lock()


def _listener_owner(host: str, port: int) -> Optional[str]:
    with _LISTENERS_LOCK:
        return _LISTENERS.get((str(host), int(port)))


def _claim_listener(key: tuple[str, int], profile: str) -> Optional[str]:
    """Claim *key* for *profile*; returns the OTHER profile that already owns it, else None.

    Atomic on purpose: the bind happens before this call (a bind can block on name resolution, so
    it does not run under the lock), and the registry is what decides the claim afterwards.
    """
    with _LISTENERS_LOCK:
        owner = _LISTENERS.get(key)
        if owner is not None and owner != str(profile):
            return owner
        _LISTENERS[key] = str(profile)
        return None


def _release_listener(key: Optional[tuple[str, int]], profile: str) -> None:
    """Drop *key*'s claim IFF this profile made it: a sibling whose bind failed must never release
    the winner's claim by disconnecting."""
    if key is None:
        return
    with _LISTENERS_LOCK:
        if _LISTENERS.get(key) == str(profile):
            _LISTENERS.pop(key, None)


def _profile_home(profile: str) -> Optional[str]:
    with contextlib.suppress(Exception):
        from hermes_cli.profiles import get_profile_dir
        return str(get_profile_dir(profile))
    if profile and profile != "default":
        return os.path.expanduser(f"~/.hermes/profiles/{profile}")
    with contextlib.suppress(Exception):
        from hermes_cli.config import get_hermes_home
        return str(get_hermes_home())
    return None


class _ThreadingHTTPServerV6(ThreadingHTTPServer):
    """IPv6 listener. ``V6ONLY=0`` makes the ``::`` wildcard dual-stack (IPv4 peers arrive as
    ``::ffff:a.b.c.d``), so one socket serves IPv6-only private networks and IPv4 alike."""

    address_family = socket.AF_INET6

    def server_bind(self):
        with contextlib.suppress(OSError, AttributeError):  # no IPV6_V6ONLY: the bind stays v6-only
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()


def _http_server_class(host: str) -> type:
    """``ThreadingHTTPServer`` is AF_INET only, so an IPv6 bind (``::1``, ``::``) needs the v6 family."""
    return _ThreadingHTTPServerV6 if ":" in host else ThreadingHTTPServer


def _daemon_thread(target, name: str) -> threading.Thread:
    t = threading.Thread(target=target, name=name, daemon=True)
    t.start()
    return t


def _safe_context_slug(value: str, max_len: int = 96) -> str:
    """Sanitize attacker-provided context ids before using in session titles."""
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value or "")).strip("-._")
    return (slug or "ctx")[:max_len]


class A2ARequestHandler(BaseHTTPRequestHandler):
    """HTTP handler for the A2A JSON-RPC surface; all state lives on ``self.server.adapter``."""

    @property
    def adapter(self) -> A2AAdapter:
        return self.server.adapter  # type: ignore[attr-defined]

    def parse_request(self) -> bool:
        """Without a token, refuse any request whose ``Host`` is not a loopback name, before a route
        runs: a page on a hostname re-resolved to 127.0.0.1 (DNS rebinding) is same-origin to this
        listener and could otherwise read its served-agent list and Agent Card."""
        if not super().parse_request():
            return False
        adapter = self.adapter
        if adapter._security_context.localhost_only() and not security.is_loopback_host_header(
                self.headers.get("Host"), adapter._public_url):
            self._error(403, None, protocol.ERR_UNAUTHORIZED,
                        "Host must be a loopback name or the A2A_PUBLIC_URL host (no A2A token configured)")
            return False
        return True

    def _is_agent_surface(self) -> bool:
        """Does this path address a real agent surface (the root, ``/health``, ``/metrics``, a card)?

        Resolved against the **full** served table, so the answer does not depend on what this
        caller may see; it separates a denial (a surface that exists and is not granted) from a
        plain 404 for a path nobody serves, which must not inflate the denial counter.
        """
        path = urllib.parse.urlsplit(self.path or "/").path or "/"
        served = self.adapter._match_path(self.adapter._agents, path)
        return served["subpath"].rstrip("/") in ("", "/health", "/metrics",
                                                 "/.well-known/agent.json", "/.well-known/agent-card.json")

    def _note_grant_denial(self, identity: str, method: str) -> None:
        """Count and audit one request that resolved to a route this identity is not granted.

        Two surfaces, one call: the ``a2a_grants_denied_total`` counter plus the JSON-only
        per-peer map (``grants.record_denial``), and one ``grant`` line in
        ``~/.hermes/a2a_audit.jsonl``. The audit line names the slug the caller *asked for*
        (resolved against the full table, so an operator can see the real target); the peer only
        ever sees ``method not found``.
        """
        agent = self.adapter._requested_slug(self.path)
        grants.record_denial(identity)
        security.audit("grant", identity or "anonymous", "",
                       f"denied agent={agent} method={method} path={self.path}")

    def log_message(self, format, *args):
        logger.debug("A2A http: " + format, *args)  # silence the default stderr access log

    def _json(self, code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        for k, v in (("Content-Type", "application/json"), ("Content-Length", str(len(body)))):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _error(self, http_code: int, req_id: Any, code: int, message: str):
        self._json(http_code, _err(req_id, code, message))

    def _text(self, code: int, body: str, content_type: str = "text/plain; version=0.0.4; charset=utf-8"):
        """A plain-text response (the Prometheus exposition; see ``_wants_text_exposition``)."""
        payload = body.encode("utf-8")
        self.send_response(code)
        for k, v in (("Content-Type", content_type), ("Content-Length", str(len(payload)))):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(payload)

    def _wants_text_exposition(self) -> bool:
        """Whether this ``/metrics`` reader asked for the Prometheus text format.

        Prometheus sends ``Accept: application/openmetrics-text;…,text/plain;…``, so accepting
        either spelling is enough to serve it; a browser, ``curl`` or the plugin's own tools
        send ``*/*`` or no ``Accept`` at all and keep getting the JSON snapshot they always got.
        ``?format=prometheus|json`` overrides the header either way (handy for curl and for a
        scrape config that cannot set headers).
        """
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        forced = (query.get("format") or [""])[0].strip().lower()
        if forced in ("prometheus", "openmetrics", "text"):
            return True
        if forced == "json":
            return False
        accept = (self.headers.get("Accept") or "").lower()
        return "openmetrics-text" in accept or "text/plain" in accept

    def _client_ip(self) -> str:
        """The peer's address; an IPv4 peer of a dual-stack ``::`` bind keeps its plain IPv4 identity."""
        ip = self.client_address[0] if self.client_address else ""
        return ip.removeprefix("::ffff:") if ip.startswith("::ffff:") and "." in ip else ip

    def _request_public_url(self) -> str:
        """A2A_PUBLIC_URL > X-Forwarded-Host / Host (scheme from X-Forwarded-Proto) > "" (bind host).

        Empty means "caller has no info, fall back to bind host". See #41711.

        A2A_PUBLIC_URL is read from ``self.adapter`` (captured at construction time, inside profile
        scope) rather than os.getenv here: do_GET/do_POST run on ThreadingHTTPServer's per-connection
        OS threads, which never inherit the profile scope contextvar, so a secondary multiplex
        profile's own A2A_PUBLIC_URL would otherwise resolve to the default profile's env value.
        """
        explicit = self.adapter._public_url
        if explicit:
            return explicit
        host = (self.headers.get("X-Forwarded-Host", "") or self.headers.get("Host", "")).split(",")[0].strip()
        scheme = (self.headers.get("X-Forwarded-Proto", "") or "http").split(",")[0].strip()
        return f"{scheme}://{host}/" if host else ""

    def do_GET(self):
        adapter = self.adapter
        # Identity comes from the credential (or the socket in localhost-only mode); grants are
        # resolved against it for every route below (ADR-002).
        identity = adapter._security_context.authenticate(self.headers.get("Authorization"), self._client_ip())
        raw_path = urllib.parse.urlsplit(self.path or "/").path or "/"
        # /metrics answers unscoped for every caller, matched on the RAW path before routing: a
        # counter snapshot carries no agent topology. Its per-agent spelling (/apollo/metrics) is an
        # ordinary route and is gated like everything else.
        if raw_path == "/metrics":
            # A scraper cannot read JSON: serve Prometheus text when the client asks for it
            # (Accept: text/plain / application/openmetrics-text, or ?format=prometheus) and
            # the JSON snapshot otherwise, so nothing that reads this endpoint today changes.
            if self._wants_text_exposition():
                return self._text(200, protocol.prometheus_exposition(protocol.metrics.snapshot()))
            return self._json(200, protocol.metrics.snapshot())
        public_url = self._request_public_url() or None
        # ADR-002 Discovery amendment: the ROOT Agent Card (``/.well-known/agent-card.json`` and its
        # legacy spelling ``/.well-known/agent.json``) is public discovery and is served to every
        # caller, an unauthenticated one included. A2A clients read ``securitySchemes`` from it
        # *before* they hold a credential, so scope-gating it makes a grant-scoped server
        # undiscoverable (a 404 the client cannot tell from "no such endpoint"). It describes only
        # the root agent — no served-agent list, no other profile's name — so it discloses nothing a
        # caller could not already infer from the port being open. Per-agent cards
        # (``/<slug>/.well-known/...``) and every RPC stay grant-scoped, below.
        if raw_path.rstrip("/") in _ROOT_CARD_PATHS:
            return self._json(200, adapter._build_card(public_url))
        route = adapter._route_for_path(self.path, identity)
        agent = route["agent"]
        subpath = route["subpath"].rstrip("/") or "/"
        if agent is None:
            # The status/discovery front door is answered for every caller (like /metrics): it is
            # not an agent route and discloses only the caller's own granted view. Every *agent*
            # route the caller is not granted — a per-agent card, a root RPC — answers not found
            # (ADR-002 §c). The root card itself never reaches this branch (served above).
            if subpath in ("/", "/health"):
                return self._json(200, self._status_payload(identity, None, public_url))
            # A route this credential is not granted is a route this server does not serve on this
            # connection: byte-identical to a path that does not exist (ADR-002 §c). In particular
            # an ungranted /.well-known/agent-card.json is a 404, never the root card.
            # A card or metrics read on a route this peer is not granted is a real denial, counted
            # and audited; a path that merely 404s is not (the counter must not become a bot-traffic
            # meter). The front door above is discovery, so it is neither.
            if self._is_agent_surface():
                self._note_grant_denial(identity, "GET")
            return self._json(404, {"error": "not found"})
        if subpath in ("/.well-known/agent.json", "/.well-known/agent-card.json"):
            return self._json(200, adapter._build_card(public_url, agent=agent))
        if subpath == "/metrics":
            # Per-agent spelling: served, so gated like any other route on this prefix.
            if self._wants_text_exposition():
                return self._text(200, protocol.prometheus_exposition(protocol.metrics.snapshot()))
            return self._json(200, protocol.metrics.snapshot())
        if subpath not in ("/", "/health"):
            return self._json(404, {"error": "not found"})
        self._json(200, self._status_payload(identity, agent, public_url))

    def _status_payload(self, identity: Optional[str], agent: Optional[dict], public_url: Optional[str]) -> dict:
        """The ``GET /`` and ``GET /health`` body: liveness plus the caller's own served agents.

        Agent Cards are public; profile/tenant topology is not leaked on remote unauthenticated
        GETs, and with ADR-002 the list is the caller's granted view — never the whole table.
        """
        adapter = self.adapter
        payload = {"status": "ok", "agent": (agent or {}).get("name") or adapter.agent_name}
        if adapter._security_context.localhost_only() or identity is not None:
            payload["served_agents"] = adapter._served_agent_summary(public_url=public_url, identity=identity or "")
        return payload

    def do_POST(self):
        adapter = self.adapter
        # Identity comes from the credential (or the socket in localhost-only mode) — never the body.
        identity = adapter._security_context.authenticate(self.headers.get("Authorization"), self._client_ip())
        if identity is None:
            return self._error(401, None, protocol.ERR_UNAUTHORIZED, "unauthorized")
        if adapter._security_context.localhost_only() and (refusal := security.browser_post_refusal(self.headers)):
            return self._error(403, None, protocol.ERR_UNAUTHORIZED, refusal)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > _MAX_BODY:
                return self._error(413, None, protocol.ERR_PARSE, "payload too large")
            req = json.loads((self.rfile.read(length) if length else b"{}").decode("utf-8"))
        except Exception:
            return self._error(400, None, protocol.ERR_PARSE, "parse error")
        if not isinstance(req, dict):
            return self._error(400, None, protocol.ERR_INVALID_PARAMS, "JSON-RPC request must be an object")
        req_id, method = req.get("id"), str(req.get("method", ""))
        params = req["params"] if req.get("params") is not None else {}
        version = (self.headers.get("A2A-Version") or "").strip()
        route = adapter._route_for_request(self.path, params, identity) if isinstance(params, dict) else {}
        handler_name, is_v1 = _METHODS.get(method, ("", False))
        # Ordered, lazily-evaluated checks -> (http status, error code, message); first failure wins
        # (the rate limiter must not be consulted for requests rejected before it).
        checks = (
            (lambda: not isinstance(params, dict), 200, protocol.ERR_INVALID_PARAMS, "params must be an object"),
            (lambda: version and version not in {"1.0", "1.0.0"}, 200, protocol.ERR_INVALID_PARAMS, f"unsupported A2A-Version: {version}"),
            (lambda: route.get("error"), 400, protocol.ERR_INVALID_PARAMS, route.get("error")),
            (lambda: not adapter._rate_limiter.allow(identity), 429, protocol.ERR_RATE_LIMITED, "rate limit exceeded"),
            (lambda: not adapter._security_context.is_trusted_peer(identity), 403, protocol.ERR_UNTRUSTED_PEER, f"peer '{identity}' not trusted"),
        )
        for failed, http, code, msg in checks:
            if failed():
                if code == protocol.ERR_RATE_LIMITED:
                    protocol.metrics.rate_limit_triggers += 1
                return self._error(http, req_id, code, msg)
        agent = route["agent"]
        # ADR-002 grant gate: sits after trust and before method dispatch, so a granted route
        # reaches every method it serves while an ungranted one reaches none — and answers exactly
        # what a method this server does not serve answers at that path (-32601 at HTTP 200).
        # Rate limiting stays ahead of it, so a denied peer spends budget like any other peer.
        if agent is None:
            self._note_grant_denial(identity, method)
            return self._error(200, req_id, protocol.ERR_METHOD_NOT_FOUND, f"method not found: {method}")
        if not handler_name:
            return self._error(200, req_id, protocol.ERR_METHOD_NOT_FOUND, f"method not found: {method}")
        if handler_name == "_rpc_message_send":
            self._json(200, adapter._rpc_message_send(req_id, params, identity, agent=agent, v1_response=is_v1))
        elif handler_name == "_rpc_message_stream":
            adapter._rpc_message_stream(self, req_id, params, identity, agent=agent)
        elif handler_name == "_rpc_tasks_subscribe":
            adapter._rpc_tasks_subscribe(self, req_id, params, agent=agent, peer=identity)
        elif handler_name == "_rpc_memory_search":
            # Any granted route answers; the request's own `agents` scopes the search (ADR-002 §3).
            self._json(200, adapter._rpc_memory_search(req_id, params, agent=agent, peer=identity))
        elif handler_name.startswith(("_rpc_tasks_", "_rpc_session_", "_rpc_push_config_")):
            # Task, session, and push-config reads are scoped to the authenticated peer — never to
            # the body. A push config is per (task, peer): a task id alone is not a capability.
            self._json(200, getattr(adapter, handler_name)(req_id, params, agent=agent, peer=identity))
        else:  # remaining handlers take no peer scope
            self._json(200, getattr(adapter, handler_name)(req_id, params, agent=agent))


class A2AAdapter(BasePlatformAdapter):
    """Inbound A2A server adapter."""

    def __init__(self, config, **kwargs):
        super().__init__(config=config, platform=Platform("a2a"))
        extra = getattr(config, "extra", {}) or {}
        # Scope-aware: a secondary multiplex profile must not borrow the default profile's bridged
        # A2A_PORT (falls closed to the module default). advertised_toolsets is deliberately unscoped.
        # (advertised_toolsets has the same env-leak shape but is left unscoped here — see the "Scope note"
        # in this fix's PR description: open PR #98937 is actively rewriting this field's None-vs-empty-list
        # semantics.)
        self._security_context = security.A2ASecurityContext.capture(extra=extra)
        # ADR-002: the grant table is captured with the security context (once, at construction) —
        # a peer's granted set IS its view of the served-agent table, so every surface reads this.
        self._grants = self._security_context.grants
        _port_env = _get_scoped_secret("A2A_PORT")
        self.port = int(_port_env or extra.get("port", _DEFAULT_PORT))
        self.host = self._security_context.resolve_bind_host()
        self.agent_name = _default_agent_name()
        configured_toolsets = list(extra.get("advertised_toolsets") or []) or _get_scoped_secret("A2A_ADVERTISED_TOOLSETS", "").split(",")
        self._advertised_toolsets = [t.strip() for t in configured_toolsets if str(t).strip()]
        self._active_profile = _active_profile_name()
        # Captured here (construction runs inside _profile_runtime_scope), not read at request time:
        # do_GET/do_POST run on ThreadingHTTPServer's per-connection OS threads, which never inherit
        # the profile scope contextvar (same class as A2A_PORT above).
        self._public_url = _get_scoped_secret("A2A_PUBLIC_URL", "").strip()
        self._agents = self._load_served_agents(extra)
        self._httpd: Optional[ThreadingHTTPServer] = None
        # The (host, port) this adapter actually claimed in _LISTENERS, released on disconnect only
        # if it is still ours.
        self._listener_key: Optional[tuple[str, int]] = None
        self._server_thread = self._watchdog_thread = None  # type: Optional[threading.Thread]
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._watchdog_stop = threading.Event()
        # Per-adapter protocol state (not module-global).
        self.tasks, self._turns, self._rate_limiter = protocol.TaskStore(), protocol.TurnTracker(), protocol.RateLimiter()
        # Pending reply futures: task_id -> (context_id, Future). _pending_order keeps per-context
        # FIFO so adapter.send() — which only knows the context — resolves the oldest task.
        self._pending: dict[str, tuple[str, Future]] = {}
        self._pending_order: dict[str, deque[str]] = {}
        # task_id -> wall-clock deadline (admission + A2A_REPLY_TIMEOUT). A blocked RPC thread times
        # itself out; a non-blocking task (done-callback) and a turn the gateway DEFERRED have no
        # thread to do it, so the watchdog sweeps this map and fails them at the same window.
        self._pending_deadlines: dict[str, float] = {}
        # Request ownership outlives reply Futures and also covers synchronous profile forwards.
        self._active_tasks: set[str] = set()
        # Admission ids this process already forwarded; a resend of one is a retry, not a new turn.
        self._forwarded_inputs: OrderedDict[str, None] = OrderedDict()
        self._pending_lock = threading.Lock()
        # Bounded background pool (non-blocking runs + profile forwards): created on first use so an
        # adapter that only ever answers synchronously never pays for idle threads, and shut down in
        # disconnect(). *_forwards_* are the /metrics gauges below.
        self._forward_workers = _forward_workers()
        self._forward_capacity = self._forward_workers * (1 + _FORWARD_BACKLOG_PER_WORKER)
        self._forward_pool: Optional[ThreadPoolExecutor] = None
        self._forward_pool_lock = threading.Lock()
        self._forward_closed = False  # disconnect() shuts the pool; connect() reopens it
        self._forwards_active = 0
        self._forwards_outstanding = 0
        self._forwards_rejected = 0
        self._forward_stats_lock = threading.Lock()

        # Delegation sessions (ADR-001): limits now, registry lazily on first use so an adapter
        # that never sees traffic never creates the state file.
        self._session_limits = sessions.SessionLimits.resolve(extra, _get_scoped_secret)
        self._sessions: Optional[sessions.SessionManager] = None
        self._sessions_lock = threading.Lock()
        # Tests replace this to hand the thread-side end path a fake SessionDB (see
        # _open_profile_session_db); production resolves the profile's own state.db.
        self._session_db_opener: Optional[Any] = None
        self._connected = False

    # ---------------------------------------------------------------- delegation sessions

    @property
    def session_manager(self) -> sessions.SessionManager:
        """The session core for this adapter, created on first use (single instance per adapter)."""
        with self._sessions_lock:
            if self._sessions is None:
                self._sessions = sessions.SessionManager(
                    self._session_limits, sessions.SessionRegistry(), profile=self._active_profile,
                    cancel_run=self._cancel_session_runs, end_session=self._end_hermes_session,
                    # The sweep owns the expired/purged counters; this is how they reach /metrics.
                    on_sweep=self._publish_session_metrics)
                if self._connected:
                    self._sessions.start()
            return self._sessions

    def _session_meta(self, row: Optional[dict]) -> dict:
        """The ``metadata.hermes`` envelope a caller reads back off the Task."""
        if not row:
            return {}
        return {"mode": row["mode"], "expiresAt": sessions.iso(row["expires_at"]),
                "ephemeral": row["mode"] == sessions.MODE_EPHEMERAL}

    def _cancel_session_runs(self, row: dict) -> None:
        """Drop every A2A task still producing a reply for this session (close/expire path)."""
        chat_id = sessions.live_id_for(row)
        with self._pending_lock:
            task_ids = [tid for tid, (ctx, _fut) in self._pending.items() if ctx == chat_id]
        for tid in task_ids:
            self.tasks.complete(tid, protocol.STATE_CANCELED, "")
            self._resolve_task(tid, protocol.STATE_CANCELED, "")
            self._pop_pending(tid)

    def _end_hermes_session(self, row: dict) -> bool:
        """Retire the Hermes session behind a closed delegation session, via the gateway's own
        end path (``session_store`` → ``end_session``). Best effort: the run may never have opened
        a session, and a forwarded session belongs to another profile's gateway."""
        if row.get("agent"):
            return False  # forwarded sessions are owned by another profile's gateway
        chat_id = sessions.live_id_for(row)
        session_id = self._hermes_session_id(row)
        if not session_id:
            return False
        db = self._open_profile_session_db(self._active_profile)
        if db is None:
            return False
        try:
            db.end_session(session_id, "a2a_session_closed")
            return True
        except Exception:
            logger.debug("A2A: could not end Hermes session for %s", chat_id, exc_info=True)
            return False
        finally:
            with contextlib.suppress(Exception):
                db.close()

    def _hermes_session_id(self, row: dict) -> str:
        """The Hermes session id a local delegation session's chat_id routes to, or ''.

        ``peek_session_id`` only reads the gateway's routing index (a plain dict lookup), so it is
        safe from an HTTP or reaper thread; the row is also the durable answer once recorded.
        """
        if row.get("hermes_session_id"):
            return str(row["hermes_session_id"])
        runner = getattr(self._message_handler, "__self__", None)
        store = getattr(runner, "session_store", None)
        key_for_source = getattr(runner, "_session_key_for_source", None)
        if store is None or key_for_source is None:
            return ""
        try:
            source = self.build_source(chat_id=sessions.live_id_for(row), chat_name=f"a2a:{row.get('peer') or ''}",
                                       chat_type="dm", user_id=row.get("peer") or "", user_name=row.get("peer") or "")
            return str(store.peek_session_id(key_for_source(source)) or "")
        except Exception:
            logger.debug("A2A: could not resolve the Hermes session behind %s", row.get("skey"), exc_info=True)
            return ""

    def _open_profile_session_db(self, profile: str):
        """A writable ``SessionDB`` for ``profile``, resolved from that profile's home.

        This runs on the HTTP/reaper thread, which never inherits the profile scope contextvar, so
        ``SessionDB()`` would resolve the *launch* profile's state.db. Resolving the profile's home
        explicitly is the same rule the thread-side forwarding path follows.
        """
        if self._session_db_opener is not None:
            return self._session_db_opener(profile)
        home = _profile_home(profile)
        if not home:
            return None
        try:
            from hermes_state import SessionDB
            return SessionDB(Path(home) / "state.db")
        except Exception:
            logger.debug("A2A: session store unavailable for profile %r", profile, exc_info=True)
            return None

    def _remember_hermes_session(self, row: dict) -> None:
        """Record the Hermes session id behind a local session the first time we can see it."""
        if not row or row.get("agent") or row.get("hermes_session_id"):
            return
        session_id = self._hermes_session_id(row)
        if session_id:
            self.session_manager.registry.set_hermes_session(row, session_id)

    def _publish_session_metrics(self, counts: Optional[dict] = None) -> None:
        """Refresh the /metrics gauges from the registry (one grouped query) and fold in a sweep's
        counters. Callable from the reaper thread (see ``SessionManager.on_sweep``)."""
        m = protocol.metrics
        try:
            gauges = self.session_manager.registry.gauge_counts()
        except Exception:
            gauges = {}
        if gauges:
            m.sessions_active = {
                mode: sum(n for (row_mode, _state), n in gauges.items() if row_mode == mode)
                for mode in (sessions.MODE_EPHEMERAL, sessions.MODE_CONTINUAL)
            }
            m.sessions_idle = sum(n for (_mode, state), n in gauges.items() if state == sessions.IDLE)
        else:
            m.sessions_active = {sessions.MODE_EPHEMERAL: 0, sessions.MODE_CONTINUAL: 0}
            m.sessions_idle = 0
        for name, counter in (("expired", "a2a_sessions_expired_total"), ("purged", "a2a_sessions_purged_total"),
                              ("orphaned", "a2a_sessions_orphaned_total")):
            if counts and counts.get(name):
                setattr(m, counter, getattr(m, counter) + counts[name])

    @property
    def name(self) -> str:
        return "A2A"

    @property
    def authorization_is_upstream(self) -> bool:
        """Requests are authenticated in ``do_POST``; the gateway's A2A_ALLOWED_USERS list would
        otherwise reject peers (identity is a token-derived name or IP). Wrong credentials still 401.

        This is authorization delegated to the A2A bearer-token transport, not a fail-open: every request is
        401'd if the credential is wrong. Reported by kuangmi-bit (PR #41711 comment, Jun 27).
        """
        return True

    def _refuse_served_port(self, owner: str) -> None:
        """Report a port a sibling profile in this process already serves: one INFO line, and a
        NON-retryable fatal error so the secondary's reconnect loop stops instead of repeating
        ``[Errno 98]`` forever (live: profile tierprobe retried 8787 every 5 minutes)."""
        logger.info(
            "A2A: %s:%s is already served by profile %r in this process; not starting a second "
            "inbound listener for profile %r", self.host, self.port, owner, self._active_profile)
        self._set_fatal_error("port_served_in_process",
                              f"A2A {self.host}:{self.port} already served by profile {owner!r}",
                              retryable=False)

    async def connect(self, **_kwargs) -> bool:
        # Capture the gateway loop so the HTTP thread can marshal events via run_coroutine_threadsafe.
        self._loop = asyncio.get_running_loop()
        owner = _listener_owner(self.host, self.port)
        if owner is not None and owner != self._active_profile:
            # One listener per address per multiplexed gateway: this profile's env named a port a
            # sibling already serves. Answer once and never retry (a reconnect loop of EADDRINUSE
            # errors is what the live tierprobe profile did).
            self._refuse_served_port(owner)
            return False
        try:
            self._httpd = _http_server_class(self.host)((self.host, self.port), A2ARequestHandler)
        except OSError as e:
            # Lost a concurrent race for the same port to a sibling in this process: its claim may
            # not be visible yet, so re-read it before reporting a generic (retryable) bind failure.
            owner = _listener_owner(self.host, self.port)
            if owner is not None and owner != self._active_profile:
                self._refuse_served_port(owner)
                return False
            logger.error("A2A: could not bind %s:%s — %s", self.host, self.port, e)
            self._set_fatal_error("bind_failed", f"A2A bind failed: {e}", retryable=True)
            return False
        self._httpd.daemon_threads = True
        self._httpd.adapter = self  # type: ignore[attr-defined]
        # Claim the address that actually got bound (A2A_PORT=0 asks the OS for one), so the claim
        # and the release that follows a disconnect name the same key.
        bound_port = self._httpd.server_address[1]
        owner = _claim_listener((self.host, bound_port), self._active_profile)
        if owner is not None:
            with contextlib.suppress(Exception):
                self._httpd.server_close()
            self._httpd = None
            self._refuse_served_port(owner)
            return False
        self._listener_key = (self.host, bound_port)
        self._server_thread = _daemon_thread(self._httpd.serve_forever, "a2a-http")
        self._watchdog_stop.clear()  # disconnect sets it; reset for reconnection
        with self._forward_pool_lock:
            self._forward_closed = False  # a reconnect may submit background work again
        self._watchdog_thread = _daemon_thread(self._watchdog_loop, "a2a-watchdog")
        self._mark_connected()
        logger.info("A2A: serving Agent Card + JSON-RPC on http://%s:%s (%s) as %r; %d routed agent(s)", self.host, self.port,
                    "localhost-only" if self._security_context.localhost_only() else "REMOTE (bearer auth)", self.agent_name, len(self._agents))
        # ADR-002: the grant mode is never a guess in a log review (one line, from the table itself).
        logger.info("%s", self._grants.describe())
        sec = self._security_context
        if sec.dispatch_fails_closed():
            logger.error("A2A: exposed on non-loopback bind %s with no A2A_TRUSTED_PEERS; every dispatch will be refused (403). "
                         "Set A2A_TRUSTED_PEERS, or A2A_ALLOW_ALL_USERS=true for a trusted network.", self.host)
        self._wire_plugin_handlers(None)  # plugin-registered native handlers
        self._connected = True
        # Own the session reaper here (no system cron): start it with the listener.
        with self._sessions_lock:
            manager = self._sessions
        (self.session_manager if manager is None else manager).start()
        return True

    async def disconnect(self) -> None:
        self._connected = False
        self._mark_disconnected()
        self._watchdog_stop.set()
        if self._httpd is not None:
            with contextlib.suppress(Exception):
                self._httpd.shutdown()
                self._httpd.server_close()
            self._httpd = None
        _release_listener(self._listener_key, self._active_profile)
        self._listener_key = None
        # Fail any in-flight replies so blocked HTTP threads don't hang.
        with self._pending_lock:
            for tid in list(self._pending):
                self._resolve_locked(tid, protocol.STATE_FAILED, "[agent shutting down]")
            self._pending.clear()
            self._pending_order.clear()
            self._pending_deadlines.clear()
            self._active_tasks.clear()
        with self._sessions_lock:
            manager, self._sessions = self._sessions, None
        if manager is not None:
            manager.stop()
            # A registry's sqlite connection must be closed explicitly: its -wal only folds back on
            # a clean close, and the next connect (a reconnect) builds a fresh manager anyway.
            with contextlib.suppress(Exception):
                manager.registry.close()
        # Last: stop the background pool. In-flight forwards finish (they only resolve a Future the
        # shutdown above already failed); a queued one is dropped, and a later submit is refused.
        with self._forward_pool_lock:
            pool, self._forward_pool = self._forward_pool, None
            self._forward_closed = True
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
        self._publish_forward_metrics()

    def _watchdog_loop(self) -> None:
        """Background thread that fails orphaned tasks (keeps them queryable)."""
        while not self._watchdog_stop.wait(_WATCHDOG_INTERVAL):
            try:
                self._fail_orphans_once()
            except Exception:
                logger.debug("A2A: watchdog error", exc_info=True)

    def _fail_orphans_once(self) -> list[str]:
        """Fail stale tasks that no request still owns."""
        with self._pending_lock:
            active_tasks = set(self._active_tasks)
        self._expire_pending_once()
        timeout = _orphan_timeout()
        failed = self.tasks.fail_orphans(timeout, exclude=active_tasks)
        for tid in failed:
            logger.warning("A2A: orphaned task %s marked failed (timeout %gs)", tid, timeout)
            protocol.metrics.tasks_failed += 1
        return failed

    def _expire_pending_once(self) -> list[str]:
        """Fail reply Futures that outlived ``A2A_REPLY_TIMEOUT`` since admission.

        A blocked RPC thread times itself out (``_await_reply``), but two paths have no thread to
        do that: a non-blocking task (finished by a done-callback) and a turn the gateway DEFERRED
        for startup-restore replay. Without this sweep such a task would stay WORKING forever —
        ``tasks.fail_orphans`` cannot collect it either, because an admitted task is excluded as
        active. Same window as the HTTP wait, so no peer is ever promised a longer deadline.
        """
        now = time.time()
        expired: list[str] = []
        with self._pending_lock:
            due = [tid for tid, deadline in self._pending_deadlines.items() if deadline <= now]
            for tid in due:
                if self._resolve_locked(tid, protocol.STATE_FAILED, _REPLY_TIMEOUT_TEXT):
                    expired.append(tid)
                else:
                    self._pending_deadlines.pop(tid, None)  # the owner is already finalizing it
        for tid in expired:
            logger.warning("A2A: task %s did not reply within %gs; failing it", tid, _reply_timeout())
        return expired

    def _load_served_agents(self, extra: dict) -> dict[str, dict]:
        """Served-agent routing from ``platforms.a2a.extra.agents`` (top-level ``a2a_served_agents``
        fallback for scripts/tests). Root/default always maps to the live gateway session."""
        raw = extra.get("agents") or extra.get("served_agents")
        if raw is None:
            try:
                from hermes_cli.config import load_config
                cfg = load_config() or {}
            except Exception:
                cfg = {}
            cfg = cfg if isinstance(cfg, dict) else {}
            raw = cfg.get("a2a_served_agents") or (cfg.get("a2a") or {}).get("served_agents")
        # Scope-aware like port: a secondary profile must not inherit A2A_AGENT_DESCRIPTION.
        default_desc = _get_scoped_secret("A2A_AGENT_DESCRIPTION", _DEFAULT_DESCRIPTION)
        agents: dict[str, dict] = {"": {
            "slug": "", "path": "", "tenant": "", "profile": self._active_profile, "local": True,
            "name": self.agent_name, "description": default_desc, "advertised_toolsets": self._advertised_toolsets,
        }}
        reserved = {"health", "metrics", ".well-known"}
        tenants: dict[str, str] = {}
        items = raw.items() if isinstance(raw, dict) else enumerate(raw or []) if isinstance(raw, list) else []
        for key, val in items:
            if not isinstance(val, dict):
                continue
            slug = _clean_slug(str(val.get("slug") or val.get("id") or key))
            if not slug:
                continue
            path_segment = _clean_slug(str(val.get("path") or slug))
            if not path_segment or path_segment in reserved:
                logger.warning("A2A: ignoring served agent %r with reserved/invalid path %r", slug, path_segment)
                continue
            profile = str(val.get("profile") or slug).strip()
            toolsets = val.get("advertised_toolsets") or val.get("toolsets") or val.get("capabilities") or []
            if isinstance(toolsets, str):
                toolsets = [t.strip() for t in toolsets.split(",") if t.strip()]
            tenant = str(val.get("tenant") or slug).strip()
            if tenant:
                if tenant in tenants:
                    logger.warning("A2A: ignoring served agent %r with duplicate tenant %r already used by %r",
                                   slug, tenant, tenants[tenant])
                    continue
                tenants[tenant] = slug
            agents[slug] = {
                "slug": slug, "path": "/" + path_segment, "tenant": tenant, "profile": profile or slug,
                "local": bool(val.get("local")) or profile in ("", "default", self._active_profile),
                "name": str(val.get("name") or f"Hermes {slug}"),
                "description": str(val.get("description") or f"Hermes profile '{profile or slug}' exposed over A2A."),
                "advertised_toolsets": list(toolsets or []),
                "timeout": int(val.get("timeout") or _reply_timeout()),
            }
        return agents

    def _base_url(self, public_url: Optional[str]) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host  # IPv6 literal
        return (public_url or "").strip() or f"http://{host}:{self.port}/"

    def _served_agent_summary(self, public_url: Optional[str] = None, *, identity: Optional[str] = "") -> list[dict]:
        """Served agents as advertised on an authenticated GET / (ADR-001 / client dependency).

        ``description`` and ``capabilities`` are additive: the agent's own description and
        advertised toolsets, or the profile's description, or ``""``/``[]``. A peer needs them to
        pick a route without guessing from a slug.

        ADR-002: this is the caller's **granted** view, never the whole table — a peer cannot
        enumerate what it may not use, which is also what makes this the client's ``hermes_agents``.
        """
        view = self._grants.view(identity or "", self._agents)
        base = self._base_url(public_url)
        return [{"slug": a["slug"] or "default", "name": a.get("name"), "url": _join_url(base, a.get("path", "")),
                 "tenant": a.get("tenant") or None, "profile": a.get("profile"), "local": bool(a.get("local")),
                 "description": str(a.get("description") or ""),
                 "capabilities": [str(c) for c in (a.get("advertised_toolsets") or [])]}
                for a in view.values()]

    @staticmethod
    def _match_path(agents: dict[str, dict], path: str) -> dict:
        """Longest served prefix wins; the root agent is the fallback (``None`` when it is absent).

        ``agents`` is the *view* the caller may use, so "not granted" and "not served" resolve to
        the same ``{"agent": None}`` — the caller cannot tell them apart.
        """
        for agent in sorted(agents.values(), key=lambda a: len(a.get("path", "")), reverse=True):
            if (prefix := agent.get("path", "") or "") and (path == prefix or path.startswith(prefix + "/")):
                return {"agent": agent, "subpath": path[len(prefix):] or "/"}
        return {"agent": agents.get(""), "subpath": path}

    def _route_for_path(self, raw_path: str, identity: Optional[str] = "") -> dict:
        """Route a path against the caller's granted view (ADR-002 §b: one gate, at routing).

        ``identity`` defaults to an anonymous caller, which in token mode is granted only
        ``default_grants``; in localhost-only mode the view is the whole table, as before.
        """
        path = urllib.parse.urlsplit(raw_path or "/").path or "/"
        return self._match_path(self._grants.view(identity or "", self._agents), path)

    def _route_for_request(self, raw_path: str, params: dict, identity: Optional[str] = "") -> dict:
        route = self._route_for_path(raw_path, identity)
        agent = route["agent"]
        view = self._grants.view(identity or "", self._agents)
        tenant = str((params or {}).get("tenant") or "")
        # If no URL prefix chose a non-default agent, allow v1.0 tenant routing — over the granted
        # view only: a tenant belonging to an ungranted agent is not a match, and is not disclosed
        # as a mismatch either.
        if agent is not None and agent.get("slug") == "" and tenant and (
                matches := [a for a in view.values() if a.get("tenant") == tenant]):
            agent = matches[0]
            route = {"agent": agent, "subpath": route["subpath"]}
        expected = str((agent or {}).get("tenant") or "")
        if tenant and expected and tenant != expected:
            return {"error": f"tenant {tenant!r} does not match routed agent {agent.get('slug') or 'default'}"}
        return route

    def _requested_slug(self, raw_path: str) -> str:
        """The slug a gated path *named*, resolved against the full table — for the audit line only.

        The peer is answered ``method not found``; the operator's ``a2a_audit.jsonl`` still learns
        which route was attempted, or a denial would be unattributable.
        """
        path = urllib.parse.urlsplit(raw_path or "/").path or "/"
        agent = self._match_path(self._agents, path)["agent"] or {}
        return str(agent.get("slug") or "default")

    def _build_card(self, public_url: Optional[str] = None, agent: Optional[dict] = None) -> dict:
        # Per-request public URL beats the bind host so peers behind a reverse proxy can call back.
        agent = agent or self._agents[""]
        return protocol.build_agent_card(
            name=agent.get("name") or self.agent_name, url=_join_url(self._base_url(public_url), agent.get("path", "")),
            description=agent.get("description") or _DEFAULT_DESCRIPTION, skills=self._advertised_skills(agent),
            streaming=bool(agent.get("local", True)), push_notifications=True,
            auth_required=not self._security_context.localhost_only(), tenant=str(agent.get("tenant") or ""),
        )

    def _advertised_skills(self, agent: Optional[dict] = None) -> list[dict]:
        """Agent Card skills from the live tool registry, restricted by ``advertised_toolsets``;
        static fallback without a registry."""
        configured = (agent or {}).get("advertised_toolsets") if agent else self._advertised_toolsets
        try:
            from tools.registry import registry as tool_registry
            allowed = set(configured or []) or None
            mapping = {n: tool_registry.get_tool_names_for_toolset(n)
                       for n in tool_registry.get_registered_toolset_names() if allowed is None or n in allowed}
            if mapping:
                return protocol.skills_from_toolsets(mapping)
        except Exception:
            logger.debug("A2A: tool registry unavailable for Agent Card", exc_info=True)
        return protocol.skills_from_toolsets(configured or [])

    def _add_pending(self, task_id: str, session_id: str) -> Future:
        """Register a run's reply Future under its owner-scoped session id."""
        fut: Future = Future()
        # Computed outside the lock: the scoped read may touch the profile's env scope, and nothing
        # else in the pending path does I/O while holding it.
        deadline = time.time() + _reply_timeout()
        with self._pending_lock:
            self._active_tasks.add(task_id)
            self._pending[task_id] = (session_id, fut)
            self._pending_deadlines[task_id] = deadline
            self._pending_order.setdefault(session_id, deque()).append(task_id)
        return fut

    def _activate_task(self, task_id: str) -> None:
        with self._pending_lock:
            self._active_tasks.add(task_id)

    _MAX_FORWARDED_INPUTS = 1000

    def _note_forwarded_input(self, input_id: str) -> bool:
        """Record a forwarded admission id; True when this process already sent it (a retry)."""
        with self._pending_lock:
            seen = input_id in self._forwarded_inputs
            self._forwarded_inputs[input_id] = None
            self._forwarded_inputs.move_to_end(input_id)
            while len(self._forwarded_inputs) > self._MAX_FORWARDED_INPUTS:
                self._forwarded_inputs.popitem(last=False)
        return seen

    def _forget_forwarded_input(self, input_id: Optional[str]) -> None:
        """Drop a fresh id a pre-admission guard refused, so its resend is refused again."""
        with self._pending_lock:
            self._forwarded_inputs.pop(input_id, None)

    def _pop_pending(self, task_id: str) -> None:
        with self._pending_lock:
            self._active_tasks.discard(task_id)
            self._pending_deadlines.pop(task_id, None)
            entry = self._pending.pop(task_id, None)
            order = self._pending_order.get(entry[0]) if entry else None
            if order and task_id in order:
                order.remove(task_id)
            if order is not None and not order:
                self._pending_order.pop(entry[0], None)

    def _resolve_locked(self, task_id: str, state: str, text: str) -> bool:
        entry = self._pending.get(task_id)
        if not entry or entry[1].done():
            return False
        entry[1].set_result((state, text))
        return True

    def _resolve_task(self, task_id: str, state: str, text: str) -> bool:
        with self._pending_lock:
            return self._resolve_locked(task_id, state, text)

    def _resolve_oldest_for_context(self, session_id: str, state: str, text: str) -> bool:
        """Answer the oldest run of one owner-scoped session (the reply hook's chat_id)."""
        with self._pending_lock:
            return any(self._resolve_locked(tid, state, text) for tid in self._pending_order.get(session_id, ()))

    def _scope_for_agent(self, agent: Optional[dict]) -> tuple[str, str]:
        return tuple(str((agent or self._agents[""]).get(k) or "") for k in ("slug", "tenant"))

    def _end_task(self, rec: dict, state: str, text: str, stored_reply: str = "") -> tuple[dict, None]:
        """Complete a task immediately (rejected / not ready) and build its terminal Task."""
        self.tasks.complete(rec["task_id"], state, stored_reply)
        protocol.metrics.tasks_failed += state == protocol.STATE_FAILED
        self._settle_task(rec, state)
        return protocol.build_task(rec["task_id"], rec["context_id"], state, text, created_at=rec["created_iso"]), None

    def _settle_task(self, rec: dict, state: str) -> None:
        """Release a task record's session slot and let the session close or go idle."""
        self._settle_session(rec["task_id"], rec.get("peer", ""), str(rec.get("agent_slug") or ""),
                             rec["context_id"], state)

    def _settle_session(self, task_id: str, peer: str, agent_slug: str, handle: str, state: str) -> None:
        """Release a session's live-task slot and let the session close or go idle.

        The session is addressed by its owner-scoped id: the wire handle alone would name another
        peer's session whenever two peers picked the same legacy contextId. The task is released
        *before* ``finish``: the auto-close decision has to see the post-run state of the session,
        or it cancels a sibling run that is still in flight.
        """
        manager = self.session_manager
        session_id = sessions.live_id(peer, agent_slug, handle)
        manager.release_task(session_id, task_id)
        manager.note_task_state(task_id, state)
        if (row := manager.registry.get(peer, agent_slug, handle)) is not None:
            self._remember_hermes_session(row)
        manager.finish(session_id, state)
        self._publish_session_metrics()

    @staticmethod
    def _refusal_error(refusal: Optional[str], default: int = protocol.ERR_CONTEXT_NOT_FOUND) -> tuple[int, str]:
        """``(code, message)`` for a session refusal.

        The per-peer cap is the only refusal with its own contract code (ADR-001 §Wire contract);
        everything else is reported exactly like an unknown handle so existence never leaks.
        """
        if refusal == sessions.LIMIT_REFUSAL:
            return protocol.ERR_RATE_LIMITED, sessions.LIMIT_REFUSAL
        return default, refusal or sessions.NOT_FOUND_REFUSAL

    def _prepare_task(self, params: dict, peer: str, agent: Optional[dict] = None) -> tuple[Optional[dict], Optional[dict]]:
        """Validate, register, and dispatch an inbound message (HTTP worker thread). Returns
        (terminal_task, None) when it ends immediately, else (None, pending) with the future to
        wait on. Raises ``SessionRefused`` when the session cannot be used.

        Two identities matter here and they are not the same string: ``handle`` is what the peer
        sees as ``contextId`` (and what names its transcript), while ``session_id`` is the
        owner-scoped identity every internal cache, the turn counter and the gateway chat_id use.
        """
        agent = agent or self._agents[""]
        text = protocol.extract_text(params)
        forwarded = not agent.get("local", True)
        message_id = protocol.extract_message_id(params) if forwarded else ""
        # Delegation-session envelope (ADR-001): client idempotency key + mode.
        meta = protocol.extract_hermes_meta(params)
        request_id = meta.get("requestId", "")
        manager = self.session_manager
        agent_slug = str(agent.get("slug") or "")

        # A replayed request must not start a second run: answer with the task it already made.
        # The claim is keyed by the triple, and the task is read back *through this route*: a task
        # another served agent produced for the same request id is that route's, not ours.
        if request_id and (seen := manager.replay(peer, agent_slug, request_id)):
            existing = self.tasks.get(seen["task_id"], *self._scope_for_agent(agent))
            if existing is not None:
                return self._replayed_task(existing, agent), None
            replay = protocol.build_task(seen["task_id"], seen["handle"], seen["state"] or protocol.STATE_SUBMITTED)
            return protocol.with_session_meta(replay, self._session_meta(
                manager.registry.get(peer, agent_slug, seen["handle"]))), None

        context_id = protocol.extract_context_id(params)
        if not context_id and message_id and not request_id:
            # A retry of a first send repeats the messageId and omits the contextId it never
            # received; naming the context after the message reopens the same one.
            scope = "\0".join((*self._scope_for_agent(agent), peer))
            context_id = protocol.message_context_id(scope, message_id)
        row, refusal, _created = manager.resolve(peer, agent_slug, context_id, mode=meta.get("mode"))
        if row is None:
            # Unknown, closed, due, or another owner's handle: the answer never discloses which.
            # The per-peer cap is the one refusal that is not "not found" and says so.
            code, message = self._refusal_error(refusal)
            raise SessionRefused(code, message)
        handle, session_id = row["handle"], sessions.live_id_for(row)
        session_meta = self._session_meta(row)
        # A retry after a timeout must find its accepted work, not queue a second turn.
        input_id = ("a2a-msg:" + hashlib.sha256(f"{session_id}\0{message_id}".encode()).hexdigest()
                    if message_id else None)
        # The process LRU answers concurrent resends atomically; the durable context log answers
        # one whose id the LRU evicted or a restart forgot.
        retry = input_id is not None and (self._note_forwarded_input(input_id)
                                          or protocol.logged_input(handle, input_id, peer=peer, agent=agent_slug))
        task_id = protocol.new_task_id()
        # Claim (peer, agent route, requestId) atomically BEFORE the run is dispatched: two
        # concurrent retries both reach this line, exactly one wins, and the loser answers the
        # winner's task instead of starting a second run or overwriting the claim.
        claimed, claim = manager.claim_request(peer, agent_slug, request_id, task_id, handle)
        if not claimed:
            return self._claimed_replay(claim, row, agent), None
        # Promote the session before anything is dispatched, and refuse if it settled underneath
        # us (a concurrent close, or the sweep): a settled session is never resurrected by a send.
        if not manager.mark_running(row):
            raise SessionRefused(protocol.ERR_CONTEXT_NOT_FOUND, sessions.NOT_FOUND_REFUSAL)
        # The owner answers a resend from the accepted admission; it is not another turn of the loop.
        turn = 0 if retry else self._turns.track(session_id)
        max_turns = protocol.max_pingpong_turns()
        rec = self.tasks.create(task_id, handle, peer, *self._scope_for_agent(agent),
                                input_id=(input_id or task_id) if forwarded else "")
        manager.track_task(session_id, task_id)
        if not retry and (turn > max_turns or not text):
            self._forget_forwarded_input(input_id)
        if turn > max_turns:
            protocol.metrics.anti_loop_triggers += 1
            logger.warning("A2A: anti-loop triggered for context %s (turn %d > %d)", handle, turn, max_turns)
            return protocol.with_session_meta(self._end_task(rec, protocol.STATE_REJECTED,
                                                             f"Anti-loop protection: context {handle} exceeded "
                                                             f"{max_turns} turns. Start a new context or increase "
                                                             "A2A_MAX_PINGPONG_TURNS.")[0], session_meta), None
        if not text:
            return protocol.with_session_meta(
                self._end_task(rec, protocol.STATE_REJECTED, "Empty task — nothing to do.")[0], session_meta), None
        framed = security.wrap_inbound(peer, text)
        security.audit("inbound", peer, task_id, text)
        if not retry:
            protocol.persist_message(handle, "user", text, task_id, input_id=input_id or "",
                                     peer=peer, agent=agent_slug)
            protocol.metrics.inbound_total += 1
        self._register_inline_push(task_id, params, agent=agent, peer=peer)
        if forwarded:
            if self._non_blocking(params):
                # A non-blocking caller gets a working Task now; the forward finishes on a worker.
                pending = {"task_id": task_id, "context_id": handle, "session_id": session_id,
                           "peer": peer, "agent": agent_slug, "future": self._add_pending(task_id, session_id),
                           "created_iso": rec["created_iso"], "started": time.time(), "session": session_meta}
                self.tasks.set_state(task_id, protocol.STATE_WORKING)
                self._complete_in_background(pending)  # records the outcome when the forward resolves
                if not self._forward_in_background(pending, agent, handle, framed, input_id or task_id):
                    # Bounded pool is full: refuse cleanly instead of leaving the peer a task that
                    # never runs (and never records an outcome).
                    msg = self._busy_message()
                    self._pop_pending(task_id)
                    return protocol.with_session_meta(
                        self._end_task(rec, protocol.STATE_FAILED, msg, stored_reply=msg)[0], session_meta), None
                return None, pending
            self._activate_task(task_id)
            try:
                reply, state = self._forward_to_profile(agent, peer, handle, framed, input_id=input_id or task_id)
                self._record_outcome(task_id, handle, peer, state, reply)
                return protocol.with_session_meta(
                    protocol.build_task(task_id, handle, state, reply, created_at=rec["created_iso"]),
                    session_meta), None
            finally:
                self._pop_pending(task_id)
        if self._loop is None or self._message_handler is None:
            return protocol.with_session_meta(
                self._end_task(rec, protocol.STATE_FAILED, "Agent gateway not ready to accept A2A tasks.")[0],
                session_meta), None
        fut = self._add_pending(task_id, session_id)
        event = MessageEvent(text=framed, message_type=MessageType.TEXT, message_id=task_id,
                             source=self.build_source(chat_id=session_id, chat_name=f"a2a:{peer}", chat_type="dm", user_id=peer, user_name=peer))
        try:
            asyncio.run_coroutine_threadsafe(self.handle_message(event), self._loop)
        except Exception as e:
            msg = security.redact_outbound(f"Dispatch failed: {e}")
            try:
                return protocol.with_session_meta(
                    self._end_task(rec, protocol.STATE_FAILED, msg, stored_reply=msg)[0], session_meta), None
            finally:
                self._pop_pending(task_id)
        self.tasks.set_state(task_id, protocol.STATE_WORKING)
        return None, {"task_id": task_id, "context_id": handle, "session_id": session_id, "peer": peer,
                      "agent": agent_slug, "future": fut, "created_iso": rec["created_iso"],
                      "started": time.time(), "session": session_meta}

    def _claimed_replay(self, claim: Optional[dict], row: dict, agent: Optional[dict]) -> dict:
        """The answer a losing concurrent retry gives: the winner's task, never a second run.

        The claim carries the winner's task id, so this only has to tolerate the instant between
        that claim and the winner's task record existing. The task is read inside this route's
        scope: the claim is ours, so a record outside the scope is not the task we must answer.
        """
        winner = str((claim or {}).get("task_id") or "")
        deadline = time.time() + _CLAIM_WAIT
        while winner:
            if (existing := self.tasks.get(winner, *self._scope_for_agent(agent))) is not None:
                return self._replayed_task(existing, agent)
            if time.time() >= deadline:
                break
            time.sleep(0.01)
        replay = protocol.build_task(winner, row["handle"], (claim or {}).get("state") or protocol.STATE_SUBMITTED)
        return protocol.with_session_meta(replay, self._session_meta(row))

    def _replayed_task(self, rec: dict, agent: Optional[dict]) -> dict:
        """The task an idempotent replay answers with: same id, current state, no new run."""
        task = protocol.TaskStore.to_task(rec)
        row = self.session_manager.registry.get(rec["peer"], rec.get("agent_slug", ""), rec["context_id"])
        return protocol.with_session_meta(task, self._session_meta(row))

    def _forward_to_profile(self, agent: dict, peer: str, context_id: str, framed_text: str,
                            *, input_id: Optional[str] = None) -> tuple[str, str]:
        """Forward to the destination owner; never open its canonical database here.

        ``context_id`` stays the peer's own handle: the owner keys its session on the full
        (agent, tenant, peer, contextId) identity, so two peers sharing a legacy id never meet
        there either. Only this process needs the owner-scoped spelling (see ``_prepare_task``).
        """
        # ADR-002 belt and braces: the route is already gated, but this is the one function that
        # crosses a profile boundary, so it re-checks the grant in its own refusal style.
        if not self._grants.is_granted(peer, str(agent.get("slug") or "")):
            logger.warning("A2A: refusing to forward to %r for %r — route not granted",
                           agent.get("slug") or "default", peer)
            return "[route unavailable]", protocol.STATE_FAILED
        from gateway.session_a2a import forward_to_owner
        profile = str(agent.get("profile") or agent.get("slug") or "").strip()
        home = _profile_home(profile)
        if not home:
            return "[profile unavailable]", protocol.STATE_FAILED
        try:
            receipt = asyncio.run(forward_to_owner(
                home, agent=str(agent.get("slug") or profile or "agent"),
                tenant=str(agent.get("tenant") or ""), peer=peer, context_id=context_id,
                input_id=input_id or protocol.new_task_id(), text=framed_text,
                timeout=int(agent.get("timeout") or _reply_timeout())))
        except TimeoutError:
            return "[profile reply unverified; accepted work was not cancelled]", protocol.STATE_FAILED
        except Exception as exc:
            # Boundary for a network peer: the full error stays in the local log, the reply is redacted.
            logger.warning("A2A: dispatch to profile %r unverified", profile, exc_info=True)
            return security.redact_outbound(f"Profile dispatch unverified: {exc}"), protocol.STATE_FAILED
        result = receipt.get('result') or {}
        completed = receipt.get('outcome') == 'completed' and not result.get('failed')
        return (security.redact_outbound(result.get('final_response') or ''),
                protocol.STATE_COMPLETED if completed else protocol.STATE_FAILED)

    def _record_outcome(self, task_id: str, context_id: str, peer: str, state: str, reply: str,
                        started: Optional[float] = None) -> None:
        """Persist + audit + count a finished task, mark it terminal, and fire its push callback."""
        rec = self.tasks.get(task_id) or {}
        protocol.persist_message(context_id, "agent", reply, task_id, peer=peer, agent=rec.get("agent_slug", ""))
        security.audit("outbound", peer, task_id, reply)
        m = protocol.metrics
        if state in (protocol.STATE_COMPLETED, protocol.STATE_INPUT_REQUIRED):
            m.outbound_total, m.tasks_completed = m.outbound_total + 1, m.tasks_completed + 1
            if started is not None:
                m.record_latency(time.time() - started)
        else:
            m.tasks_failed += 1
        self.tasks.complete(task_id, state, reply)
        self._settle_session(task_id, peer, str(rec.get("agent_slug") or ""), context_id, state)
        self._send_push_notification(task_id, context_id, reply, state)

    def _finalize_task(self, pending: dict, state: str, reply: str) -> tuple[str, str]:
        """Record a dispatched task's outcome; returns (state, reply) after redaction and
        input-required detection (a leading marker flags a clarification request)."""
        task_id, context_id, peer = pending["task_id"], pending["context_id"], pending["peer"]
        try:
            reply = security.redact_outbound(reply or "")
            stripped = reply.lstrip()
            if state == protocol.STATE_COMPLETED and stripped.upper().startswith(protocol.INPUT_REQUIRED_MARKER):
                state, reply = protocol.STATE_INPUT_REQUIRED, stripped[len(protocol.INPUT_REQUIRED_MARKER):].strip()
            self._record_outcome(task_id, context_id, peer, state, reply, started=pending["started"])
            return state, reply
        finally:
            self._pop_pending(task_id)

    @staticmethod
    def _await_future(fut: Future, deadline: float, keepalive, on_timeout: tuple[str, str]) -> tuple[str, str]:
        """Block until ``fut`` resolves or ``deadline`` passes (-> ``on_timeout``). ``keepalive`` runs
        every _SSE_KEEPALIVE seconds while waiting; if it raises, the client is gone and we stop."""
        while True:
            try:
                return fut.result(timeout=_SSE_KEEPALIVE if keepalive else max(0.0, deadline - time.time()))
            except FuturesTimeout:
                if time.time() >= deadline:
                    return on_timeout
                if keepalive:
                    try:
                        keepalive()
                    except Exception:
                        return (protocol.STATE_FAILED, "[client disconnected]")
            except Exception:
                return on_timeout

    def _await_reply(self, pending: dict, keepalive=None) -> tuple[str, str]:
        return self._await_future(pending["future"], pending["started"] + _reply_timeout(), keepalive,
                                  (protocol.STATE_FAILED, _REPLY_TIMEOUT_TEXT))

    @staticmethod
    def _non_blocking(params: dict) -> bool:
        """``configuration.blocking == false`` (v1.0) or ``returnImmediately == true``."""
        cfg = params.get("configuration")
        if not isinstance(cfg, dict):
            return params.get("returnImmediately") is True
        blocking = cfg.get("blocking")
        return blocking is False or str(blocking).strip().lower() == "false" or cfg.get("returnImmediately") is True

    def _snapshot_task(self, pending: dict) -> dict:
        """The Task as it stands right now — what a non-blocking send returns."""
        rec = self.tasks.get(pending["task_id"]) or {}
        task = protocol.build_task(pending["task_id"], pending["context_id"],
                                   rec.get("state") or protocol.STATE_WORKING,
                                   rec.get("reply", ""), created_at=pending["created_iso"])
        return protocol.with_session_meta(task, pending.get("session") or {})

    # ---------------------------------------------------------------- bounded background pool

    def _forward_executor(self) -> ThreadPoolExecutor:
        """The background pool, created on first use (A2A_FORWARD_WORKERS threads)."""
        with self._forward_pool_lock:
            if self._forward_closed:
                raise RuntimeError("A2A background pool is shut down")
            if self._forward_pool is None:
                self._forward_pool = ThreadPoolExecutor(
                    max_workers=self._forward_workers, thread_name_prefix="a2a-bg")
            return self._forward_pool

    def _forward_stats(self) -> dict:
        with self._forward_stats_lock:
            return {"active": self._forwards_active,
                    "queued": max(0, self._forwards_outstanding - self._forwards_active),
                    "rejected": self._forwards_rejected}

    def _publish_forward_metrics(self) -> None:
        """Expose the pool on /metrics (gauges: active, queued; counter: rejected)."""
        stats = self._forward_stats()
        protocol.metrics.forwards_active = stats["active"]
        protocol.metrics.forwards_queued = stats["queued"]
        protocol.metrics.forwards_rejected = stats["rejected"]

    def _busy_message(self) -> str:
        stats = self._forward_stats()
        return _FORWARD_BUSY.format(running=stats["active"], queued=stats["queued"],
                                    workers=self._forward_workers)

    def _submit_background(self, run: Callable[[], None], name: str) -> bool:
        """Admit one unit of background work onto the bounded pool; False when the backlog is full.

        Refused work is counted (``forwards_rejected``/``a2a_forwards_rejected``) and the caller
        fails its task with ``_busy_message()`` — a bounded pool must say no, not queue forever.
        """
        with self._forward_stats_lock:
            if self._forwards_outstanding >= self._forward_capacity:
                self._forwards_rejected += 1
                refused = True
            else:
                self._forwards_outstanding += 1
                refused = False
        if refused:
            self._publish_forward_metrics()
            logger.warning("A2A: background pool full (%d workers, %d admitted); refusing %s",
                           self._forward_workers, self._forward_capacity, name)
            return False
        try:
            self._forward_executor().submit(self._run_background, run, name)
        except Exception as exc:  # a shut-down pool (disconnect raced the submit)
            with self._forward_stats_lock:
                self._forwards_outstanding -= 1
            self._publish_forward_metrics()
            logger.debug("A2A: %s not admitted: %s", name, exc)
            return False
        self._publish_forward_metrics()
        return True

    def _run_background(self, run: Callable[[], None], name: str) -> None:
        with self._forward_stats_lock:
            self._forwards_active += 1
        self._publish_forward_metrics()
        try:
            run()
        except Exception:
            logger.debug("A2A: background %s failed", name, exc_info=True)
        finally:
            with self._forward_stats_lock:
                self._forwards_active -= 1
                self._forwards_outstanding -= 1
            self._publish_forward_metrics()

    def _complete_in_background(self, pending: dict) -> None:
        """A non-blocking send still has to finish the task (tasks/get must not lie).

        No waiting thread: the outcome is recorded when the reply Future resolves — by ``send()``,
        the completion hook, a cancel, a forward worker, or the reply-timeout sweep — which is the
        same moment the old blocking waiter woke up.
        """
        def finished(fut: Future) -> None:
            try:
                state, reply = fut.result() if not fut.cancelled() else (
                    protocol.STATE_FAILED, "[cancelled]")
            except Exception as exc:
                state, reply = protocol.STATE_FAILED, security.redact_outbound(f"Background task failed: {exc}")
            self._finalize_off_thread(pending, state, reply)
        pending["future"].add_done_callback(finished)

    def _finalize_off_thread(self, pending: dict, state: str, reply: str) -> None:
        """Record a background task's outcome on a thread that does NOT hold ``_pending_lock``.

        A Future's done-callback runs inline in whichever thread resolved it, and every resolver
        (`_resolve_task`, `_resolve_locked` from `disconnect`, the sweep) holds ``_pending_lock``
        while calling ``set_result``. ``_finalize_task`` takes that same lock via ``_pop_pending``,
        so finalizing inline would deadlock a non-reentrant Lock. The gateway loop is the normal
        hop; a bare adapter (tests, a caller resolving from its own thread) gets a short-lived
        daemon thread instead.
        """
        def run() -> None:
            try:
                self._finalize_task(pending, state, reply)
            except Exception:
                logger.debug("A2A: background task completion failed", exc_info=True)

        loop = self._loop
        if loop is not None and loop.is_running():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(run)
                return
        _daemon_thread(run, "a2a-bg-finalize")

    def _forward_in_background(self, pending: dict, agent: dict, handle: str, framed_text: str,
                               input_id: str) -> bool:
        """Run a non-blocking forward on the bounded pool. False when it was refused (full).

        MCP callers time out at ~60s, so a forwarded delegation must not hold the HTTP response
        until the destination profile answers. The worker only resolves the pending Future: the
        outcome is recorded by whichever completion path is waiting on it
        (``_complete_in_background`` for a send, the stream handler for message/stream), so
        tasks/get, tasks/cancel, ephemeral auto-close and idempotent replay all behave as they do
        for a local run.
        """
        def run() -> None:
            try:
                reply, state = self._forward_to_profile(agent, pending["peer"], handle, framed_text,
                                                        input_id=input_id)
            except Exception as exc:  # the forward has its own boundary; this is the last one
                logger.debug("A2A: background forward failed", exc_info=True)
                reply, state = security.redact_outbound(f"Profile dispatch unverified: {exc}"), protocol.STATE_FAILED
            self._resolve_task(pending["task_id"], state, reply)
        return self._submit_background(run, "a2a-forward")


    def _rpc_message_send(self, req_id: Any, params: dict, peer: str, agent: Optional[dict] = None, v1_response: bool = False) -> dict:
        try:
            task, pending = self._prepare_task(params, peer, agent=agent)
        except SessionRefused as refused:
            return _err(req_id, refused.code, refused.message)
        if task is None:
            assert pending is not None  # no refusal and no terminal task => a pending run
            if self._non_blocking(params):
                self._complete_in_background(pending)
                task = self._snapshot_task(pending)
            else:
                state, reply = self._finalize_task(pending, *self._await_reply(pending))
                task = protocol.with_session_meta(
                    protocol.build_task(pending["task_id"], pending["context_id"], state, reply,
                                        created_at=pending["created_iso"]),
                    pending.get("session") or {})
        return _ok(req_id, protocol.send_message_response(task) if v1_response else task)

    @staticmethod
    def _sse_headers(handler) -> None:
        handler.send_response(200)
        for k, v in (("Content-Type", "text/event-stream"), ("Cache-Control", "no-cache")):
            handler.send_header(k, v)
        handler.end_headers()
        handler.close_connection = True  # v1.0: stream closure signals the terminal state

    @staticmethod
    def _sse_write(handler, chunk: str) -> None:
        handler.wfile.write(chunk.encode("utf-8"))
        handler.wfile.flush()

    @classmethod
    def _keepalive(cls, handler):
        return lambda: cls._sse_write(handler, ": keepalive\n\n")

    def _emit_terminal(self, handler, task_id: str, context_id: str, state: str, reply: str, req_id: Any = None) -> None:
        """Emit the final artifact/status events and the closure marker. ``req_id`` threads into the
        JSON-RPC SSE envelope (§9.4)."""
        completed = bool(reply) and state == protocol.STATE_COMPLETED
        events = ([protocol.artifact_update(task_id, context_id, reply)] if completed else []) + [
            protocol.status_update(task_id, context_id, state, "" if completed else reply)]
        for ev in events:
            self._sse_write(handler, protocol.sse_data(ev, req_id))
        self._sse_write(handler, protocol.sse_done())

    def _rpc_message_stream(self, handler, req_id: Any, params: dict, peer: str, agent: Optional[dict] = None) -> None:
        """message/stream as an SSE response of JSON-RPC-wrapped StreamResponse events (§9.4)."""
        protocol.metrics.streams_started += 1
        # Resolve the session before any SSE byte goes out: a refusal is a JSON-RPC error response.
        try:
            terminal, pending = self._prepare_task(params, peer, agent=agent)
        except SessionRefused as refused:
            return handler._json(200, _err(req_id, refused.code, refused.message))
        self._sse_headers(handler)
        pending = pending if terminal is None else None
        try:
            if terminal is not None:
                return self._emit_terminal(handler, terminal["id"], terminal["contextId"], terminal["status"]["state"],
                                           protocol.extract_text(terminal.get("status", {}).get("message", {}) or {}), req_id=req_id)
            assert pending is not None
            task_id, context_id = pending["task_id"], pending["context_id"]
            submitted = protocol.with_session_meta(
                protocol.build_task(task_id, context_id, protocol.STATE_SUBMITTED, created_at=pending["created_iso"]),
                pending.get("session") or {})
            self._sse_write(handler, protocol.sse_data(protocol.stream_task(submitted), req_id))
            self._sse_write(handler, protocol.sse_data(protocol.status_update(task_id, context_id, protocol.STATE_WORKING), req_id))
            state, reply = self._finalize_task(pending, *self._await_reply(pending, keepalive=self._keepalive(handler)))
            pending = None
            self._emit_terminal(handler, task_id, context_id, state, reply, req_id=req_id)
        except (BrokenPipeError, ConnectionResetError):
            if pending is not None:
                self._finalize_task(pending, protocol.STATE_FAILED, "[client disconnected]")
            logger.debug("A2A: stream client disconnected")

    def _rpc_tasks_subscribe(self, handler, req_id: Any, params: dict, agent: Optional[dict] = None,
                             peer: str = "") -> None:
        """Reconnect to an existing task's stream (v1.0 SubscribeToTask)."""
        task_id, rec, error = self._find_task(req_id, params, agent, peer)
        if error:
            return handler._json(200, error)
        self._sse_headers(handler)
        try:
            if (fut := self.tasks.watch(task_id, *self._scope_for_agent(agent))) is None:
                return self._sse_write(handler, protocol.sse_done())
            state, reply = self._await_future(fut, time.time() + _reply_timeout(), self._keepalive(handler),
                                              (rec["state"], rec.get("reply", "")))
            self._emit_terminal(handler, task_id, rec["context_id"], state, reply, req_id=req_id)
        except (BrokenPipeError, ConnectionResetError):
            logger.debug("A2A: subscribe client disconnected")

    def _find_task(self, req_id: Any, params: dict, agent: Optional[dict], peer: str = "") -> tuple[str, Optional[dict], Optional[dict]]:
        """(task_id, record, None) for a task this peer may see, else (task_id, None, jsonrpc_error)."""
        task_id = str(params.get("taskId") or params.get("id") or "")
        rec = self.tasks.get(task_id, *self._scope_for_agent(agent))
        if rec is not None and peer and rec.get("peer") != peer:
            rec = None  # another peer's task is not our task
        return task_id, rec, None if rec else _err(req_id, protocol.ERR_TASK_NOT_FOUND, f"task not found: {task_id}")

    def _rpc_tasks_get(self, req_id: Any, params: dict, agent: Optional[dict] = None, peer: str = "") -> dict:
        _task_id, rec, error = self._find_task(req_id, params, agent, peer)
        return error or _ok(req_id, protocol.TaskStore.to_task(rec))

    def _rpc_tasks_list(self, req_id: Any, params: dict, agent: Optional[dict] = None, peer: str = "") -> dict:
        offset = _to_int(params.get("pageToken") or 0, 0)
        page_size = _to_int(params.get("pageSize") or 50, 50)
        agent_slug, tenant = self._scope_for_agent(agent)
        # The peer filter belongs inside the store: filtering the returned page afterwards makes
        # page 1 empty (or short) and reports a totalSize that counts another peer's tasks.
        recs, next_offset, total = self.tasks.list(
            context_id=str(params.get("contextId") or ""), state=str(params.get("status") or params.get("state") or ""),
            page_size=page_size, offset=max(0, offset), agent_slug=agent_slug, tenant=tenant, peer=peer,
            with_total=True)
        include_artifacts = bool(params.get("includeArtifacts", False))
        return _ok(req_id, {"tasks": [protocol.TaskStore.to_task(r, include_artifacts=include_artifacts) for r in recs],
                            "nextPageToken": str(next_offset) if next_offset else "",
                            "pageSize": max(1, min(page_size, 100)), "totalSize": total})

    def _rpc_tasks_cancel(self, req_id: Any, params: dict, agent: Optional[dict] = None, peer: str = "") -> dict:
        task_id, rec, error = self._find_task(req_id, params, agent, peer)
        if error or rec is None:
            return error or _err(req_id, protocol.ERR_TASK_NOT_FOUND, f"task not found: {task_id}")
        if rec["state"] in protocol.TERMINAL_STATES:
            return _err(req_id, protocol.ERR_TASK_NOT_CANCELABLE, f"task {task_id} already {rec['state']}")
        self.tasks.complete(task_id, protocol.STATE_CANCELED, "")
        self._turns.reset(sessions.live_id(rec.get("peer", ""), str(rec.get("agent_slug") or ""), rec["context_id"]))
        self._resolve_task(task_id, protocol.STATE_CANCELED, "")
        self._settle_session(task_id, rec.get("peer", ""), str(rec.get("agent_slug") or ""),
                             rec["context_id"], protocol.STATE_CANCELED)
        rec = self.tasks.get(task_id, *self._scope_for_agent(agent)) or rec or {}
        return _ok(req_id, protocol.TaskStore.to_task(rec))

    # ---------------------------------------------------------------- hermes.session.*

    def _session_agent(self, agent: Optional[dict]) -> str:
        return str((agent or self._agents[""]).get("slug") or "")

    def _rpc_session_open(self, req_id: Any, params: dict, agent: Optional[dict] = None, peer: str = "") -> dict:
        """Open a session explicitly. Defaults to continual: the caller asked for one by hand."""
        ttl = sessions.duration(params.get("ttlSeconds"), 0.0) or None
        row, refusal = self.session_manager.open(
            peer, self._session_agent(agent), mode=str(params.get("mode") or sessions.MODE_CONTINUAL), ttl=ttl)
        if row is None:
            # Same codes as a send: a cap refusal is ERR_RATE_LIMITED, everything else is invalid.
            code, message = self._refusal_error(refusal, protocol.ERR_INVALID_PARAMS)
            return _err(req_id, code, message)
        self._publish_session_metrics()
        return _ok(req_id, {"contextId": row["handle"], "mode": row["mode"],
                            "expiresAt": sessions.iso(row["expires_at"])})

    def _rpc_session_close(self, req_id: Any, params: dict, agent: Optional[dict] = None, peer: str = "") -> dict:
        """Close a session: cancel what is still running, retire the Hermes session, forget it.

        Ownership is resolved from the row, never from the handle alone, and a session that is
        already due is expired here rather than resumed-and-closed.
        """
        handle = str(params.get("contextId") or "").strip()
        if not handle:
            return _err(req_id, protocol.ERR_INVALID_PARAMS, "contextId required")
        if self.session_manager.close_owned(peer, self._session_agent(agent), handle) is None:
            return _err(req_id, protocol.ERR_CONTEXT_NOT_FOUND, "context not found")
        self._publish_session_metrics()
        return _ok(req_id, {"closed": True})

    def _rpc_session_list(self, req_id: Any, params: dict, agent: Optional[dict] = None, peer: str = "") -> dict:
        """This caller's sessions on this agent route, after expiring only this caller's due rows.

        A list never sweeps the whole registry: ``reap()`` would expire — and purge — other peers'
        sessions because somebody asked to read their own.
        """
        manager = self.session_manager
        manager.expire_owned(peer, self._session_agent(agent))
        self._publish_session_metrics()
        page_size = max(1, min(_to_int(params.get("pageSize") or _SESSION_LIST_PAGE, _SESSION_LIST_PAGE),
                               _SESSION_LIST_PAGE))
        offset = max(0, _to_int(params.get("pageToken") or 0, 0))
        rows, total = manager.registry.list_sessions(peer, self._session_agent(agent), include_settled=True,
                                                     page_size=page_size, offset=offset, with_total=True)
        next_offset = offset + page_size if offset + page_size < total else 0
        return _ok(req_id, {"sessions": [
            {"contextId": r["handle"], "mode": r["mode"], "state": r["state"], "agent": r["agent"],
             "createdAt": sessions.iso(r["created_at"]), "lastActiveAt": sessions.iso(r["last_active_at"]),
             "expiresAt": sessions.iso(r["expires_at"])}
            for r in rows], "nextPageToken": str(next_offset) if next_offset else "",
            "totalSize": total})

    def _rpc_memory_search(self, req_id: Any, params: dict, agent: Optional[dict] = None, peer: str = "") -> dict:
        """``hermes.memory.search``: read-only cross-profile memory (ADR-002 §3).

        Served on **any granted route** — the route does not scope the search, the request's
        ``agents`` does. ``memory_rpc`` owns the search itself; a grants-only build (no
        ``memory_rpc`` module) answers exactly what this server answers for any method it does not
        serve, so the surface never advertises what the build cannot do.
        """
        try:
            from . import memory_rpc
        except ImportError:  # grants-only build
            return _err(req_id, protocol.ERR_METHOD_NOT_FOUND, "method not found: hermes.memory.search")
        return memory_rpc.handle(self, req_id, params, peer=peer, agent=agent)

    def _register_inline_push(self, task_id: str, params: dict, agent: Optional[dict] = None,
                              peer: str = "") -> None:
        """v1.0: message/send can carry configuration.taskPushNotificationConfig."""
        cfg = (params.get("configuration") or {}).get("taskPushNotificationConfig") or {}
        url = (cfg.get("url") or (cfg.get("pushNotificationConfig") or {}).get("url") or "") if isinstance(cfg, dict) else ""
        if url:
            self.tasks.set_push_config(task_id, str(url), *self._scope_for_agent(agent), peer=peer)

    def _rpc_push_config_create(self, req_id: Any, params: dict, agent: Optional[dict] = None,
                                peer: str = "") -> dict:
        task_id = str(params.get("taskId") or "")
        url = str((params.get("pushNotificationConfig") or params.get("config") or {}).get("url") or "")
        if not task_id or not url:
            return _err(req_id, protocol.ERR_INVALID_PARAMS, "taskId and pushNotificationConfig.url required")
        stored = self.tasks.set_push_config(task_id, url, *self._scope_for_agent(agent), peer=peer)
        return _ok(req_id, stored) if stored is not None else _err(req_id, protocol.ERR_TASK_NOT_FOUND, f"task not found: {task_id}")

    def _push_config_op(self, req_id: Any, params: dict, agent: Optional[dict], op, render,
                        peer: str = "") -> dict:
        """Shared get/list/delete: ``op(task_id, config_id, slug, tenant, peer)`` falsy => not found."""
        task_id = str(params.get("taskId") or "")
        if not task_id:
            return _err(req_id, protocol.ERR_INVALID_PARAMS, "taskId required")
        found = op(task_id, str(params.get("id") or params.get("configId") or ""),
                   *self._scope_for_agent(agent), peer=peer)
        return _ok(req_id, render(found)) if found else _err(req_id, protocol.ERR_TASK_NOT_FOUND, f"push config not found for task: {task_id}")

    def _rpc_push_config_get(self, req_id: Any, params: dict, agent: Optional[dict] = None,
                             peer: str = "") -> dict:
        return self._push_config_op(req_id, params, agent, self.tasks.get_push_config, lambda cfg: cfg, peer)

    def _rpc_push_config_list(self, req_id: Any, params: dict, agent: Optional[dict] = None,
                              peer: str = "") -> dict:
        def op(task_id, _config_id, *scope, **kw):
            # An empty list is a valid (non-error) result — but only for a task this peer can see,
            # hence the visibility check beside the ``[[]]`` sentinel the shared op reads as found.
            if self.tasks.get(task_id, *scope, **kw) is None:
                return None
            return self.tasks.list_push_configs(task_id, *scope, **kw) or [[]]
        return self._push_config_op(req_id, params, agent, op,
                                    lambda found: {"configs": [c for c in found if c], "nextPageToken": ""}, peer)

    def _rpc_push_config_delete(self, req_id: Any, params: dict, agent: Optional[dict] = None,
                                peer: str = "") -> dict:
        return self._push_config_op(req_id, params, agent, self.tasks.delete_push_config,
                                    lambda _: {"deleted": True}, peer)

    def _send_push_notification(self, task_id: str, context_id: str, reply: str, state: str) -> None:
        """POST a v1.0 StreamResponse payload to the task's registered callback (SSRF-checked URL)."""
        def fail(msg: str, *args) -> None:
            protocol.metrics.push_failed += 1
            logger.warning("A2A: push notification for task %s " + msg, task_id, *args)

        callback_url = self.tasks.pop_push_url(task_id)
        if not callback_url:
            return
        if not security.is_safe_callback_url(callback_url, localhost_mode=self._security_context.localhost_only()):
            return fail("blocked — unsafe callback URL: %s", callback_url)
        payload = protocol.status_update(task_id, context_id, state, (reply or "")[:2000])
        headers = {"Content-Type": "application/json"}
        if signature := self._security_context.sign_push_payload(payload):
            headers["X-A2A-Signature"] = signature
        try:
            req = urllib.request.Request(callback_url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=10) as resp:
                status = resp.status
        except Exception as e:
            return fail("failed: %s", e)
        if not 200 <= status < 300:
            return fail("got HTTP %d", status)
        protocol.metrics.push_sent += 1
        logger.debug("A2A: push notification sent for task %s", task_id)

    async def send(self, chat_id: str, content: str, reply_to: Optional[str] = None, metadata: Optional[dict[str, Any]] = None):
        """Fulfil the oldest pending reply Future for this context (``chat_id`` = A2A context id).
        Only sends carrying ``metadata['notify']`` (the base adapter's final-reply marker) satisfy
        the caller; progress/status/preview sends must not."""
        if not (metadata or {}).get("notify"):
            logger.debug("A2A: ignoring non-final send for context %s", chat_id)
        elif not self._resolve_oldest_for_context(chat_id, protocol.STATE_COMPLETED, content or ""):
            logger.debug("A2A: send() for context %s had no pending waiter", chat_id)  # late chunk / out-of-band
        return SendResult(success=True, message_id=str(int(time.time() * 1000)))

    async def send_typing(self, chat_id: str, metadata=None) -> None:
        return None

    async def get_chat_info(self, chat_id: str) -> dict[str, Any]:
        return {"name": f"a2a:{chat_id}", "type": "dm"}

    @staticmethod
    def _turn_not_started(event: MessageEvent) -> bool:
        """True while the gateway still holds this input instead of running it.

        ``gateway.run_startup`` queues inbound for replay while startup auto-resume runs, and its
        admission returns ``None`` for that input — which ``_process_message_background`` reads as
        "handled, nothing to send" and reports as ``ProcessingOutcome.SUCCESS``. Settling the task
        here would answer the peer with an empty completed task and drop the reply the replayed
        turn sends seconds later (live: A2A-LIVE-OK lost, `delegate[default] result=''`).
        """
        return bool(getattr(event, "_hermes_startup_restore_queued", False)
                    and not getattr(event, "_hermes_startup_restore_replay", False))

    async def on_processing_complete(self, event: MessageEvent, outcome: ProcessingOutcome) -> None:
        """Resolve the task future when processing ends without a reply send (failures,
        cancellations, empty runs, or a reply the gateway already streamed to the user) so the
        HTTP thread returns promptly."""
        task_id = str(getattr(event, "message_id", "") or "")
        if task_id and self._turn_not_started(event):
            # No turn ran, so its outcome says nothing about this task: leave the future pending
            # for the replayed turn (the orphan watchdog still fails a task whose replay is dropped).
            logger.debug("A2A: task %s deferred by the gateway; leaving it in flight", task_id)
            return
        if task_id:
            # A streamed turn never calls send() with notify=True (the gateway suppresses the
            # normal final send once streaming delivered the body), so the SUCCESS default must
            # not resolve with "" — that strands every A2A streaming reply as an empty completed
            # task (#116944). _streamed_final_response is the same stash _final_text_for_post_turn_hooks
            # reads for /goal and /loop.
            _streamed = getattr(event, "_streamed_final_response", "")
            default = (protocol.STATE_COMPLETED, _streamed if isinstance(_streamed, str) else "")
            self._resolve_task(task_id, *{
                ProcessingOutcome.FAILURE: (protocol.STATE_FAILED, "[agent processing failed]"),
                ProcessingOutcome.CANCELLED: (protocol.STATE_CANCELED, ""),
            }.get(outcome, default))
