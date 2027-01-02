"""A2A inbound adapter: stdlib http.server (daemon thread) serving the Agent Card, /metrics and
JSON-RPC (message/send, message/stream SSE, tasks/*, push-config CRUD). Inbound tasks are framed
(security.wrap_inbound) and routed into the LIVE gateway session. Completion callbacks own the
stored outcome; HTTP handlers only observe it. No token configured => binds 127.0.0.1 only."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import hashlib
import json
import logging
import os
import re
import socket
import threading
import time
import urllib.parse
from collections import OrderedDict, deque
from concurrent.futures import Future, TimeoutError as FuturesTimeout
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional

from agent.memory_provider import spawn_context_thread
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType, ProcessingOutcome
from gateway.config import Platform
from gateway.platforms._shared import coerce_port as _to_int, get_scoped_secret as _get_scoped_secret

from . import protocol, security
from .completion import CompletionIO
from .continuation import prepare_continuation, validate_identifiers

logger = logging.getLogger(__name__)
_delivery_task: ContextVar[str | None] = ContextVar("a2a_delivery_task", default="")


@dataclass(frozen=True)
class PendingAttempt:
    context_id: str
    watcher: protocol.AttemptWatcher
    attempt_id: str


_DEFAULT_PORT = 9900
# seconds: orphan grace floor / ceiling / watchdog period. The ceiling keeps the sweep
# meaningful when A2A_REPLY_TIMEOUT is absurd (1e18 would never fail an orphan).
_MIN_ORPHAN_TIMEOUT, _MAX_ORPHAN_TIMEOUT, _WATCHDOG_INTERVAL = 300, 86400, 60
_MAX_BODY = 1_048_576  # 1MB max request body — prevents DoS via memory exhaustion
_SSE_KEEPALIVE = 5  # seconds between SSE keepalive comments
_SUBSCRIBE_WRITE_TIMEOUT = 10
_DEFAULT_DESCRIPTION = "Hermes Agent — a general-purpose agent reachable over A2A."

_ok = protocol.jsonrpc_result
_err = protocol.jsonrpc_error
_UNSAFE_CONTEXT_ID = "contextId may only contain ASCII letters, digits, '-' and '_'. Omit contextId to start a new conversation."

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
)
# JSON-RPC method -> (adapter handler name, is_v1)
_METHODS: dict[str, tuple[str, bool]] = {
    m: (handler, i == 0) for handler, *methods in _METHOD_TABLE for i, m in enumerate(methods)
}


def _reply_timeout() -> float:
    """Grace for orphaned work and default forwarded-profile transport timeout."""
    try:
        return max(1.0, float(os.getenv("A2A_REPLY_TIMEOUT", "300")))
    except (ValueError, TypeError):
        return 300.0


def _orphan_timeout() -> float:
    """Orphan grace must never expire before a configured reply window, but stays bounded."""
    return min(float(_MAX_ORPHAN_TIMEOUT), max(float(_MIN_ORPHAN_TIMEOUT), _reply_timeout()))


def _default_agent_name() -> str:
    # Scope-aware: a secondary multiplex profile must not borrow the default profile's A2A_AGENT_NAME.
    name = _get_scoped_secret("A2A_AGENT_NAME", "").strip()
    if name:
        return name
    try:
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
    thread = spawn_context_thread(target, name=name)
    thread.start()
    return thread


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
        if adapter._security_context.localhost_only() and (
                refusal := security.other_user_refusal(self.client_address, self.server.server_address)):
            self._error(403, None, protocol.ERR_UNAUTHORIZED, refusal)
            return False
        return True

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
        route = adapter._route_for_path(self.path)
        agent = route["agent"]
        subpath = route["subpath"].rstrip("/") or "/"
        public_url = self._request_public_url() or None
        if subpath in ("/.well-known/agent.json", "/.well-known/agent-card.json"):
            return self._json(200, adapter._build_card(public_url, agent=agent))
        if subpath == "/metrics":
            # The counters add up every served profile's activity, so they need the same token as a POST.
            if adapter._security_context.authenticate(self.headers.get("Authorization"), self._client_ip()) is None:
                return self._error(401, None, protocol.ERR_UNAUTHORIZED, "unauthorized")
            return self._json(200, protocol.metrics.snapshot())
        if subpath not in ("/", "/health"):
            return self._json(404, {"error": "not found"})
        payload = {"status": "ok", "agent": agent.get("name") or adapter.agent_name}
        # Agent Cards are public; profile/tenant topology is not leaked on remote unauthenticated GETs.
        sec = adapter._security_context
        if sec.localhost_only() or sec.authenticate(self.headers.get("Authorization"), self._client_ip()) is not None:
            payload["served_agents"] = adapter._served_agent_summary(public_url=public_url)
        self._json(200, payload)

    def do_POST(self):
        return self.adapter._profile_context.copy().run(self._handle_post)

    def _handle_post(self):
        adapter = self.adapter
        # Identity comes from the credential (or the socket in localhost-only mode) — never the body.
        identity = adapter._security_context.authenticate(self.headers.get("Authorization"), self._client_ip())
        if identity is None:
            return self._error(401, None, protocol.ERR_UNAUTHORIZED, "unauthorized")
        if adapter._security_context.localhost_only() and (refusal := security.browser_post_refusal(self.headers)):
            return self._error(403, None, protocol.ERR_UNAUTHORIZED, refusal)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length < 0:  # rfile.read(-1) reads to EOF, skipping the _MAX_BODY cap
                return self._error(400, None, protocol.ERR_PARSE, "invalid Content-Length")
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
        route = adapter._route_for_request(self.path, params) if isinstance(params, dict) else {}
        handler_name, is_v1 = _METHODS.get(method, ("", False))
        # Ordered, lazily-evaluated checks -> (http status, error code, message); first failure wins
        # (the rate limiter must not be consulted for requests rejected before it).
        checks = (
            (lambda: not isinstance(params, dict), 200, protocol.ERR_INVALID_PARAMS, "params must be an object"),
            (lambda: version and version not in {"1.0", "1.0.0"}, 200, protocol.ERR_INVALID_PARAMS, f"unsupported A2A-Version: {version}"),
            (lambda: route.get("error"), 400, protocol.ERR_INVALID_PARAMS, route.get("error")),
            (lambda: not adapter._rate_limiter.allow(identity), 429, protocol.ERR_RATE_LIMITED, "rate limit exceeded"),
            (lambda: not adapter._security_context.is_trusted_peer(identity), 403, protocol.ERR_UNTRUSTED_PEER, f"peer '{identity}' not trusted"),
            (lambda: not handler_name, 200, protocol.ERR_METHOD_NOT_FOUND, f"method not found: {method}"),
        )
        for failed, http, code, msg in checks:
            if failed():
                if code == protocol.ERR_RATE_LIMITED:
                    protocol.metrics.rate_limit_triggers += 1
                return self._error(http, req_id, code, msg)
        agent = route["agent"]
        # Messages read and write this profile's conversation logs; this thread carries no profile scope.
        scope = adapter._scope_ctx.copy()
        if handler_name == "_rpc_message_send":
            self._json(200, scope.run(adapter._rpc_message_send, req_id, params, identity, agent=agent, v1_response=is_v1))
        elif handler_name == "_rpc_message_stream":
            scope.run(adapter._rpc_message_stream, self, req_id, params, identity, agent=agent)
        elif handler_name == "_rpc_tasks_subscribe":
            adapter._rpc_tasks_subscribe(self, req_id, params, agent=agent, peer=identity)
        else:  # plain JSON task / push-config queries, scoped to the caller's own tasks
            self._json(200, getattr(adapter, handler_name)(req_id, params, agent=agent, peer=identity))


class A2AAdapter(BasePlatformAdapter):
    """Inbound A2A server adapter."""

    SUPPORTS_MESSAGE_EDITING = False  # one answer per request: a streamed reply reached the caller without its start

    def __init__(self, config, **kwargs):
        super().__init__(config=config, platform=Platform("a2a"))
        extra = getattr(config, "extra", {}) or {}
        # Scope-aware: a secondary multiplex profile must not borrow the default profile's bridged
        # A2A_PORT (falls closed to the module default). advertised_toolsets is deliberately unscoped.
        # (advertised_toolsets has the same env-leak shape but is left unscoped here — see the "Scope note"
        # in this fix's PR description: open PR #98937 is actively rewriting this field's None-vs-empty-list
        # semantics.)
        self._security_context = security.A2ASecurityContext.capture()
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
        # Push callbacks are checked and sent from those threads too; run them in this scope so the
        # shared SSRF guard reads this profile's allow_private_urls / fake_ip_ranges.
        self._scope_ctx = contextvars.copy_context()
        self._agents = self._load_served_agents(extra)
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._server_thread: Optional[threading.Thread] = None
        self._watchdog_thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._watchdog_stop = threading.Event()
        # Per-adapter protocol state (not module-global).
        self.tasks = protocol.TaskStore(
            input_wait_timeout_seconds=extra.get("input_wait_timeout_seconds", 86400),
            task_retention_seconds=extra.get("task_retention_seconds", 86400))
        self._turns, self._rate_limiter = protocol.TurnTracker(), protocol.RateLimiter()
        # _pending_order keeps per-context
        # FIFO so adapter.send() — which only knows the context — resolves the oldest task.
        self._pending: dict[str, PendingAttempt] = {}
        self._pending_order: dict[str, deque[str]] = {}

        # Admission ids this process already forwarded; a resend of one is a retry, not a new turn.
        self._forwarded_inputs: OrderedDict[str, None] = OrderedDict()
        # contextId -> owner key, so two clients naming one new contextId cannot both be admitted
        # before either one's stamp reaches the conversation log.
        self._context_owners: OrderedDict[str, str] = OrderedDict()
        self._context_owners_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._profile_context = copy_context()
        self._completion_io = CompletionIO()
        self._admission_closed = False
        self._generation = 0
        self._local_lanes = {}
        self._attempt_tasks: dict[str, str] = {}
        # A finalizer can run while this thread holds _pending_lock.
        self._abandoned: deque[tuple[str, str]] = deque()

    @property
    def name(self) -> str:
        return "A2A"

    @property
    def authorization_is_upstream(self) -> bool:
        """Requests are authenticated in ``do_POST``; the gateway's own allowlists would
        otherwise reject peers (identity is a token-derived name or IP). Wrong credentials still 401.

        This is authorization delegated to the A2A bearer-token transport, not a fail-open: every request is
        401'd if the credential is wrong. Reported by kuangmi-bit (PR #41711 comment, Jun 27).
        """
        return True

    async def connect(self, **_kwargs) -> bool:
        # Capture the gateway loop so the HTTP thread can marshal events via run_coroutine_threadsafe.
        self._loop = asyncio.get_running_loop()
        if self._completion_io.closed:
            self._completion_io = CompletionIO()
        try:
            self._httpd = _http_server_class(self.host)((self.host, self.port), A2ARequestHandler)
        except OSError as e:
            logger.error("A2A: could not bind %s:%s — %s", self.host, self.port, e)
            self._set_fatal_error("bind_failed", f"A2A bind failed: {e}", retryable=True)
            return False
        self._httpd.daemon_threads = True
        self._httpd.adapter = self  # type: ignore[attr-defined]
        with self._pending_lock:
            self._admission_closed = False
            self._generation += 1
        self._server_thread = _daemon_thread(self._httpd.serve_forever, "a2a-http")
        self._watchdog_stop.clear()  # disconnect sets it; reset for reconnection
        self._watchdog_thread = _daemon_thread(self._watchdog_loop, "a2a-watchdog")
        self._mark_connected()
        logger.info("A2A: serving Agent Card + JSON-RPC on http://%s:%s (%s) as %r; %d routed agent(s)", self.host, self.port,
                    "localhost-only" if self._security_context.localhost_only() else "REMOTE (bearer auth)", self.agent_name, len(self._agents))
        sec = self._security_context
        if sec.localhost_only() and (note := security.unchecked_local_callers_note()):
            logger.warning("A2A: %s", note)
        if sec.unusable_peer_tokens:
            logger.error("A2A: A2A_PEER_TOKENS is set but has no name:token pair (expected \"alice:tok1,bob:tok2\"); %s",
                         "only the shared A2A_BEARER_TOKEN is accepted." if sec.bearer_token
                         else "every request is refused (401) until it is fixed.")
        if sec.dispatch_fails_closed():
            logger.error("A2A: exposed on non-loopback bind %s with no A2A_TRUSTED_PEERS; every dispatch will be refused (403). "
                         "Set A2A_TRUSTED_PEERS, or A2A_ALLOW_ALL_USERS=true for a trusted network.", self.host)
        self._wire_plugin_handlers(None)  # plugin-registered native handlers
        return True

    async def disconnect(self) -> None:
        with self._pending_lock:
            self._admission_closed = True
            self._generation += 1
            pending_ids = list(self._pending)
        self._mark_disconnected()
        self._watchdog_stop.set()
        if self._httpd is not None:
            with contextlib.suppress(Exception):
                self._httpd.shutdown()
                self._httpd.server_close()
            self._httpd = None
        for tid in pending_ids:
            self._resolve_task(tid, protocol.STATE_FAILED, "[agent shutting down]")
        with self._pending_lock:
            self._pending.clear()
            self._pending_order.clear()
            self._attempt_tasks.clear()
        await asyncio.to_thread(self._completion_io.close)

    def _watchdog_loop(self) -> None:
        """Background thread that fails orphaned tasks (keeps them queryable)."""
        while not self._watchdog_stop.wait(_WATCHDOG_INTERVAL):
            try:
                self._fail_orphans_once()
            except Exception:
                logger.debug("A2A: watchdog error", exc_info=True)

    def _fail_orphans_once(self) -> list[str]:
        """Fail stale records without an execution owner, independently of HTTP observers."""
        timeout = _orphan_timeout()
        with self._pending_lock:
            owned = set(self._pending)
        stale = self.tasks.stale_ids(timeout, exclude=owned, with_attempts=True)
        self._expire_waits()
        return [tid for tid, attempt_id in stale if self._resolve_task(
            tid, protocol.STATE_FAILED, "[task orphaned — no reply produced]", attempt_id=attempt_id)]

    def _expire_waits(self):
        for task_id, attempt_id, state in self.tasks.expired_waits():
            reason = "auth" if state == "TASK_STATE_AUTH_REQUIRED" else "input"
            self._resolve_task(task_id, protocol.STATE_CANCELED, f"[{reason} wait expired]",
                               attempt_id=attempt_id, expired_only=True)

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

    def _served_agent_summary(self, public_url: Optional[str] = None) -> list[dict]:
        base = self._base_url(public_url)
        return [{"slug": a["slug"] or "default", "name": a.get("name"), "url": _join_url(base, a.get("path", "")),
                 "tenant": a.get("tenant") or None, "profile": a.get("profile"), "local": bool(a.get("local"))}
                for a in self._agents.values()]

    def _route_for_path(self, raw_path: str) -> dict:
        path = urllib.parse.urlsplit(raw_path or "/").path or "/"
        # Longest prefix wins. Default/root agent is the fallback.
        for agent in sorted(self._agents.values(), key=lambda a: len(a.get("path", "")), reverse=True):
            if (prefix := agent.get("path", "") or "") and (path == prefix or path.startswith(prefix + "/")):
                return {"agent": agent, "subpath": path[len(prefix):] or "/"}
        return {"agent": self._agents[""], "subpath": path}

    def _route_for_request(self, raw_path: str, params: dict) -> dict:
        route = self._route_for_path(raw_path)
        agent = route["agent"]
        tenant = str((params or {}).get("tenant") or "")
        # If no URL prefix chose a non-default agent, allow v1.0 tenant routing.
        if agent.get("slug") == "" and tenant and (matches := [a for a in self._agents.values() if a.get("tenant") == tenant]):
            agent = matches[0]
            route = {"agent": agent, "subpath": route["subpath"]}
        expected = str(agent.get("tenant") or "")
        if tenant and expected and tenant != expected:
            return {"error": f"tenant {tenant!r} does not match routed agent {agent.get('slug') or 'default'}"}
        return route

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

    def _add_pending(self, task_id: str, context_id: str, generation=None, *,
                     observer: protocol.AttemptWatcher | None = None) -> protocol.AttemptWatcher | dict | None:
        def admit(fut):
            if (self._admission_closed or (generation is not None and generation != self._generation)
                    or not self._completion_io.reserve(task_id)):
                return False
            self._register_pending(task_id, context_id, task_id, fut)
            return True
        with self._pending_lock:
            return self.tasks.admit_initial(task_id, admit, observer)

    def _register_pending(self, task_id: str, context_id: str, attempt_id: str, watcher: protocol.AttemptWatcher) -> None:
        if previous := self._pending.get(task_id):
            self._attempt_tasks.pop(previous.attempt_id, None)
        else:
            self._pending_order.setdefault(context_id, deque()).append(task_id)
        self._pending[task_id] = PendingAttempt(context_id, watcher, attempt_id)
        self._attempt_tasks[attempt_id] = task_id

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

    def _forget_forwarded_input(self, input_id: str) -> None:
        """Drop a fresh id a pre-admission guard refused, so its resend is refused again."""
        with self._pending_lock:
            self._forwarded_inputs.pop(input_id, None)

    _MAX_CONTEXT_OWNERS = 10000

    def _claim_context(self, context_id: str, owner: str, *, record: bool) -> Optional[str]:
        """None when ``owner`` may use ``context_id``: it already owns it, or nobody does and its
        claim is now on disk (with ``record``; without, an unowned context is used as it is).
        Otherwise the rejection text. Check and claim are one step under the lock, and the cache
        only holds owners already in the log (or, without ``record``, the one owner every caller
        shares), so evicting one loses nothing."""
        with self._context_owners_lock:
            held = self._context_owners.get(context_id)
            if held is None:
                try:
                    held = protocol.context_owner(context_id)
                    if held is None:
                        if record:
                            protocol.stamp_owner(context_id, owner)
                        held = owner
                except (OSError, ValueError):
                    logger.warning("A2A: owner of context %s unreadable or unrecordable; refusing", context_id, exc_info=True)
                    return "This conversation is unavailable right now. Omit contextId to start a new one."
            self._context_owners[context_id] = held
            self._context_owners.move_to_end(context_id)
            while len(self._context_owners) > self._MAX_CONTEXT_OWNERS:
                self._context_owners.popitem(last=False)
        return None if held == owner else "This contextId belongs to another client. Omit contextId to start a new conversation."

    def _pop_pending(self, task_id: str, attempt_id=None) -> None:
        with self._pending_lock:
            entry = self._pending.get(task_id)
            if entry is None or (attempt_id is not None and entry.attempt_id != attempt_id):
                return
            del self._pending[task_id]
            del self._attempt_tasks[entry.attempt_id]
            order = self._pending_order[entry.context_id]
            order.remove(task_id)
            if not order:
                del self._pending_order[entry.context_id]

    def _resolve_task(self, task_id: str, state: str, text: str, *, attempt_id=None, expired_only=False) -> bool:
        return self._settle_task(task_id, state, text, attempt_id=attempt_id, expired_only=expired_only) is not None

    def _settle_task(self, task_id: str, state: str, text: str, *, attempt_id=None, expired_only=False,
                     scope: protocol.TaskScope | None = None) -> Optional[dict]:
        text = security.redact_outbound(text or "")
        stripped = text.lstrip()
        if state == protocol.STATE_COMPLETED and stripped.upper().startswith(protocol.INPUT_REQUIRED_MARKER):
            state, text = protocol.STATE_INPUT_REQUIRED, stripped[len(protocol.INPUT_REQUIRED_MARKER):].strip()
        rec = self.tasks.complete(task_id, state, text, consume_push=True, attempt_id=attempt_id, expired_only=expired_only, scope=scope,
                                  record_outcome=lambda outcome: self._profile_context.copy().run(
                                      self._completion_io.record, self._outcome_io, outcome))
        if rec is None:
            return None
        m = protocol.metrics
        if state in (protocol.STATE_COMPLETED, protocol.STATE_INPUT_REQUIRED):
            m.outbound_total += 1
            m.tasks_completed += 1
            m.record_latency(time.time() - rec["created_at"])
        elif state == protocol.STATE_FAILED:
            m.tasks_failed += 1
        if state not in (protocol.STATE_FAILED, protocol.STATE_CANCELED):
            self._pop_pending(task_id, rec["attempt_id"])
        if rec.get("push_url") and not self._completion_io.submit(self._push_outcome, rec):
            protocol.metrics.push_failed += 1
        return rec

    def _resolve_delivery(self, reference, state, text):
        self._drain_abandoned()
        with self._pending_lock:
            task_id = self._attempt_tasks.get(reference, reference)
        return self._resolve_task(task_id, state, text, attempt_id=reference)

    def _finish_delivery(self, event):
        task_id = getattr(event, "_a2a_task_id", event.message_id)
        self._pop_pending(task_id, event.message_id)

    def _resolve_oldest_for_context(self, context_id: str, state: str, text: str) -> bool:
        self._drain_abandoned()
        with self._pending_lock:
            task_id = next(iter(self._pending_order.get(context_id, ())), "")
        return self._resolve_task(task_id, state, text, attempt_id=task_id) if task_id else False

    def _drain_abandoned(self) -> None:
        while self._abandoned:
            attempt_id, context_id = self._abandoned.popleft()
            with self._pending_lock:
                task_id = self._attempt_tasks.get(attempt_id, "")
                entry = self._pending.get(task_id)
            if entry is not None and entry.attempt_id == attempt_id and entry.context_id == context_id:
                self._resolve_task(task_id, protocol.STATE_FAILED, "[agent processing abandoned]", attempt_id=attempt_id)
                self._pop_pending(task_id, attempt_id)

    def _scope_for_agent(self, agent: Optional[dict]) -> tuple[str, str]:
        row = agent or self._agents[""]
        return (str(row.get("slug") or ""), str(row.get("tenant") or ""))

    def _task_scope(self, agent: Optional[dict], peer: str) -> protocol.TaskScope:
        """(slug, tenant, owner): what a request from ``peer`` may see of the task store."""
        return protocol.TaskScope(*self._scope_for_agent(agent), self._security_context.owner_key(peer))

    def _end_task(self, rec: dict, state: str, text: str, stored_reply: str = "", *,
                  observer: protocol.AttemptWatcher | None = None) -> tuple[dict, None]:
        """Complete a task immediately (rejected / not ready) and build its terminal Task."""
        with self._pending_lock:
            pending = self._pending.get(rec["task_id"])
            admitted = pending is not None and pending.attempt_id == rec["attempt_id"]
        if admitted:
            self._resolve_task(rec["task_id"], state, stored_reply or text, attempt_id=rec["attempt_id"])
            self._pop_pending(rec["task_id"], rec["attempt_id"])
            outcome = observer.outcome if observer is not None else None
            return protocol.TaskStore.to_task(outcome.snapshot if outcome else (self.tasks.get(rec["task_id"]) or rec)), None
        settled = self.tasks.complete(rec["task_id"], state, stored_reply, attempt_id=rec["attempt_id"])
        if settled is None and observer is not None and observer.outcome is not None:
            return protocol.TaskStore.to_task(observer.outcome.snapshot), None
        protocol.metrics.tasks_failed += state == protocol.STATE_FAILED
        if settled is not None:
            return protocol.TaskStore.to_task(dict(settled, reply=text)), None
        return protocol.build_task(rec["task_id"], rec["context_id"], state, text, created_at=rec["created_iso"]), None

    def _prepare_task(self, params: dict, peer: str, agent: Optional[dict] = None) -> tuple[Optional[dict], Optional[dict]]:
        """Validate, register, and dispatch an inbound message (HTTP worker thread). Returns
        (terminal_task, None) when it ends immediately, else (None, pending) with the future to wait on."""
        agent = agent or self._agents[""]
        generation = self._generation
        error = validate_identifiers(params)
        if error:
            return {"error": error}, None
        config = params
        for field in ("configuration", "taskPushNotificationConfig", "pushNotificationConfig"):
            config = config.get(field)
            if config is None:
                break
            if not isinstance(config, dict):
                return {"error": {"code": protocol.ERR_INVALID_PARAMS, "message": f"{field} must be an object"}}, None
        if "taskId" in (params.get("message") or {}):
            return prepare_continuation(self, params, peer, agent, generation)
        text = protocol.extract_text(params)
        forwarded = not agent.get("local", True)
        message_id = protocol.extract_message_id(params) if forwarded else ""
        context_id = protocol.extract_context_id(params)
        scope = self._task_scope(agent, peer)
        if not context_id:
            # A retry of a first send repeats the messageId and omits the contextId it never received.
            route_peer = "\0".join((scope.agent_slug, scope.tenant, peer))
            context_id = protocol.message_context_id(route_peer, message_id) if message_id else protocol.new_context_id()
        refusal = ("Empty task — nothing to do." if not text
                   else _UNSAFE_CONTEXT_ID if not protocol.is_file_safe_context_id(context_id) else None)
        # A retry after a timeout must find its accepted work, not queue a second turn.
        input_id = "a2a-msg:" + hashlib.sha256(f"{context_id}\0{message_id}".encode()).hexdigest() if message_id else ""
        observer = protocol.AttemptWatcher()
        task_id = protocol.new_task_id()
        rec = None
        if not refusal:
            with self.tasks.reserve_initial(task_id, scope.owner) as allowed:
                if not allowed:
                    return {"error": {"code": protocol.ERR_RATE_LIMITED, "message": "Unfinished task quota exhausted."}}, None
                refusal = self._claim_context(context_id, scope.owner, record=bool(self._security_context.peer_tokens))
                if not refusal:
                    rec = self.tasks.create(task_id, context_id, peer, scope.agent_slug, scope.tenant,
                                            input_id=(input_id or task_id) if forwarded else "", owner=scope.owner, observer=observer)
        if rec is None:
            rejected = self.tasks.create(task_id, context_id, peer, scope.agent_slug, scope.tenant, owner=scope.owner, rejected=True)
            return protocol.TaskStore.to_task(dict(rejected, reply=refusal)), None

        # The process LRU answers concurrent resends atomically; the durable context log answers
        # one whose id the LRU evicted or a restart forgot.
        retry = input_id and (self._note_forwarded_input(input_id) or protocol.logged_input(context_id, input_id))
        # The owner answers a resend from the accepted admission; it is not another turn of the loop.
        turn = 0 if retry else self._turns.track(context_id)
        max_turns = protocol.max_pingpong_turns()
        if input_id and not retry and turn > max_turns:
            self._forget_forwarded_input(input_id)
        if turn > max_turns:
            protocol.metrics.anti_loop_triggers += 1
            logger.warning("A2A: anti-loop triggered for context %s (turn %d > %d)", context_id, turn, max_turns)
            return self._end_task(rec, protocol.STATE_REJECTED, f"Anti-loop protection: context {context_id} exceeded "
                                  f"{max_turns} turns. Start a new context or increase A2A_MAX_PINGPONG_TURNS.", observer=observer)
        framed = security.wrap_inbound(peer, text)
        security.audit("inbound", peer, task_id, text)
        if not retry:
            protocol.persist_message(context_id, "user", text, task_id, input_id=input_id)
            protocol.metrics.inbound_total += 1
        self._register_inline_push(task_id, params, agent=agent, peer=peer)
        return self._dispatch_prepared(rec, params, peer, agent, framed, generation, input_id or task_id, observer=observer)

    def _dispatch_prepared(self, rec, params, peer, agent, framed, generation, input_id, future=None, observer=None,
                           *, recorded: Future[bool] | None = None):
        task_id, context_id, attempt_id = rec["task_id"], rec["context_id"], rec["attempt_id"]
        fut = future if future is not None else self._add_pending(task_id, context_id, generation, observer=observer)
        if fut is None:
            return self._end_task(rec, protocol.STATE_FAILED, "Agent unavailable or completion recording capacity exhausted.", observer=observer)
        if isinstance(fut, dict):
            return protocol.TaskStore.to_task(fut), None
        if (outcome := fut.outcome) is not None:
            self._pop_pending(task_id, attempt_id)
            return protocol.TaskStore.to_task(outcome.snapshot), None
        if not agent.get("local", True):
            if self._loop is not None:
                try:
                    args = (task_id, agent, peer, context_id, framed, input_id, attempt_id)
                    extra = () if recorded is None else (recorded,)
                    self._schedule_dispatch(self._dispatch_forward(*args, *extra))
                except RuntimeError:
                    return self._end_task(rec, protocol.STATE_FAILED, "Agent gateway not ready to accept A2A tasks.", observer=fut)
                return None, {"task_id": task_id, "context_id": context_id, "peer": peer,
                              "future": fut, "created_iso": rec["created_iso"], "started": rec["created_at"], "initial_snapshot": rec}

            try:
                if recorded is not None:
                    try:
                        input_saved = recorded.result()
                    except Exception:
                        logger.exception("A2A: continuation recording failed")
                        input_saved = False
                    if not input_saved:
                        return self._end_task(rec, protocol.STATE_FAILED, "Could not record continuation input.", observer=fut)
                if self.tasks.handoff_forward(task_id, attempt_id):
                    try:
                        reply, state = self._forward_to_profile(agent, peer, context_id, framed, input_id=input_id or task_id)
                    except Exception:
                        logger.exception("A2A: forwarded dispatch unverified")
                        reply, state = "[profile reply unverified; accepted work was not cancelled]", protocol.STATE_FAILED
                    self._resolve_task(task_id, state, reply, attempt_id=attempt_id)
                return protocol.TaskStore.to_task((fut.outcome or fut.result()).snapshot), None
            finally:
                self._pop_pending(task_id, attempt_id)
        if self._loop is None or self._message_handler is None:
            return self._end_task(rec, protocol.STATE_FAILED, "Agent gateway not ready to accept A2A tasks.", observer=fut)
        event = MessageEvent(text=framed, message_type=MessageType.TEXT, message_id=attempt_id,
                              source=self.build_source(chat_id=context_id, chat_name=f"a2a:{peer}", chat_type="dm", user_id=peer, user_name=peer))
        event._a2a_task_id = task_id  # ty: ignore[missing-attribute]
        try:
            self.tasks.set_state(task_id, protocol.STATE_WORKING)
            extra = () if recorded is None else (recorded,)
            self._schedule_dispatch(self._dispatch_local(event, *extra))
        except Exception as e:
            logger.exception("A2A: task dispatch failed")
            msg = security.redact_outbound(f"Dispatch failed: {e}")
            try:
                return self._end_task(rec, protocol.STATE_FAILED, msg, stored_reply=msg, observer=fut)
            finally:
                self._pop_pending(task_id, attempt_id)
        return None, {"task_id": task_id, "context_id": context_id, "peer": peer, "future": fut, "created_iso": rec["created_iso"], "started": time.time(), "initial_snapshot": rec}

    def _schedule_dispatch(self, coroutine):
        try:
            loop = self._loop
            if loop is None:
                raise RuntimeError("A2A gateway loop is unavailable")
            asyncio.run_coroutine_threadsafe(coroutine, loop)
        except RuntimeError:
            coroutine.close()
            raise

    def _forward_to_profile(self, agent: dict, peer: str, context_id: str, framed_text: str,
                             *, input_id: Optional[str] = None) -> tuple[str, str]:
        return asyncio.run(self._forward_to_profile_async(agent, peer, context_id, framed_text, input_id=input_id))

    async def _await_recorded_input(self, recorded: Future[bool], task_id: str, attempt_id: str) -> bool:
        try:
            if await asyncio.shield(asyncio.wrap_future(recorded)):
                return True
        except asyncio.CancelledError:
            if self._resolve_task(task_id, protocol.STATE_FAILED, "Continuation dispatch cancelled before handoff.",
                                  attempt_id=attempt_id):
                self._pop_pending(task_id, attempt_id)
            raise
        except Exception:
            logger.exception("A2A: continuation recording failed")
        self._resolve_task(task_id, protocol.STATE_FAILED, "Could not record continuation input.", attempt_id=attempt_id)
        self._pop_pending(task_id, attempt_id)
        return False

    async def _dispatch_local(self, event, recorded: Future[bool] | None = None):
        context_id = event.source.chat_id
        lane = self._local_lanes.setdefault(context_id, [asyncio.Lock(), 0])
        lane[1] += 1
        token = _delivery_task.set(event.message_id)
        try:
            async with lane[0]:
                task_id = getattr(event, "_a2a_task_id", event.message_id)
                if recorded is not None and not await self._await_recorded_input(recorded, task_id, event.message_id):
                    return
                rec = self.tasks.get(task_id)
                if not rec or rec["attempt_id"] != event.message_id or rec["state"] in protocol.OBSERVABLE_OUTCOMES:
                    self._finish_delivery(event)
                    return
                await self.handle_message(event)
                if getattr(event, "_gateway_accepted", None) is False:
                    self._resolve_delivery(event.message_id, protocol.STATE_FAILED, "[gateway did not accept task]")
                    self._finish_delivery(event)
                owner = self._session_tasks.get(self._event_session_key(event))
                if owner is not None:
                    await asyncio.shield(owner)
        except Exception:
            logger.exception("A2A: local dispatch failed")
            self._resolve_delivery(event.message_id, protocol.STATE_FAILED, "[agent dispatch failed]")
            self._finish_delivery(event)
        finally:
            _delivery_task.reset(token)
            lane[1] -= 1
            if not lane[1]:
                self._local_lanes.pop(context_id, None)

    async def _dispatch_forward(self, task_id, agent, peer, context_id, framed_text, input_id, attempt_id,
                                recorded: Future[bool] | None = None):
        if recorded is not None and not await self._await_recorded_input(recorded, task_id, attempt_id):
            return
        if not self.tasks.handoff_forward(task_id, attempt_id):
            self._pop_pending(task_id, attempt_id)
            return
        try:
            reply, state = await self._forward_to_profile_async(agent, peer, context_id, framed_text, input_id=input_id)
        except Exception:
            logger.exception("A2A: forwarded dispatch unverified")
            reply, state = "[profile reply unverified; accepted work was not cancelled]", protocol.STATE_FAILED
        self._resolve_task(task_id, state, reply, attempt_id=attempt_id)
        self._pop_pending(task_id, attempt_id)

    async def _forward_to_profile_async(self, agent: dict, peer: str, context_id: str, framed_text: str,
                                       *, input_id: Optional[str] = None) -> tuple[str, str]:
        """Forward to the destination owner; never open its canonical database here."""
        from gateway.session_a2a import forward_to_owner
        profile = str(agent.get("profile") or agent.get("slug") or "").strip()
        home = _profile_home(profile)
        if not home:
            return "[profile unavailable]", protocol.STATE_FAILED
        try:
            receipt = await forward_to_owner(
                home, agent=str(agent.get("slug") or profile or "agent"),
                tenant=str(agent.get("tenant") or ""), peer=peer, context_id=context_id,
                input_id=input_id or protocol.new_task_id(), text=framed_text,
                timeout=int(agent.get("timeout") or _reply_timeout()))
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

    def _outcome_io(self, rec: dict) -> None:
        task_id, context_id, peer = rec["task_id"], rec["context_id"], rec["peer"]
        reply = rec["reply"]
        protocol.persist_message(context_id, "agent", reply, task_id)
        security.audit("outbound", peer, task_id, reply)

    def _push_outcome(self, rec: dict) -> None:
        if rec.get("push_url"):
            self._send_push_notification(rec["task_id"], rec["context_id"], rec["reply"], rec["state"], rec["push_url"])

    def _await_reply(self, pending: dict, keepalive=None) -> protocol.AttemptOutcome:
        while True:
            try:
                return pending["future"].result(timeout=_SSE_KEEPALIVE if keepalive else None)
            except FuturesTimeout:
                if keepalive is None:
                    raise
                keepalive()

    def _pending_snapshot(self, pending: dict, scope: protocol.TaskScope) -> dict:
        future = pending["future"]
        initial = pending["initial_snapshot"]
        current = self.tasks.get_scoped(initial["task_id"], scope)
        if (outcome := future.outcome) is not None:
            return outcome.snapshot
        if current and current["attempt_id"] == initial["attempt_id"]:
            return current
        return initial

    def _rpc_message_send(self, req_id: Any, params: dict, peer: str, agent: Optional[dict] = None, v1_response: bool = False) -> dict:
        task, pending = self._prepare_task(params, peer, agent=agent)
        if task is not None and "error" in task:
            return _err(req_id, task["error"]["code"], task["error"]["message"])
        if task is None:
            if pending is None:
                return _err(req_id, -32603, "failed to prepare task")
            snapshot = (self._pending_snapshot(pending, self._task_scope(agent, peer)) if (params.get("configuration") or {}).get("returnImmediately", False)
                        else self._await_reply(pending).snapshot)
            task = protocol.TaskStore.to_task(snapshot)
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
        pending = None
        try:
            terminal, pending = self._prepare_task(params, peer, agent=agent)
            if terminal is not None and "error" in terminal:
                return handler._json(200, _err(req_id, terminal["error"]["code"], terminal["error"]["message"]))
            self._sse_headers(handler)
            if terminal is not None:
                self._sse_write(handler, protocol.sse_data(protocol.stream_task(terminal), req_id))
                return self._emit_terminal(handler, terminal["id"], terminal["contextId"], terminal["status"]["state"],
                                           protocol.extract_text(terminal.get("status", {}).get("message", {}) or {}), req_id=req_id)
            if pending is None:
                return
            task_id, context_id = pending["task_id"], pending["context_id"]
            submitted = protocol.build_task(task_id, context_id, protocol.STATE_SUBMITTED, created_at=pending["created_iso"])
            self._sse_write(handler, protocol.sse_data(protocol.stream_task(submitted), req_id))
            if ((agent or self._agents[""]).get("local", True)
                    or self._pending_snapshot(pending, self._task_scope(agent, peer))["state"] == protocol.STATE_WORKING):
                self._sse_write(handler, protocol.sse_data(protocol.status_update(task_id, context_id, protocol.STATE_WORKING), req_id))
            state, reply = self._await_reply(pending, keepalive=self._keepalive(handler))
            self._emit_terminal(handler, task_id, context_id, state, reply, req_id=req_id)
        except (BrokenPipeError, ConnectionResetError):
            logger.debug("A2A: stream client disconnected")

    def _rpc_tasks_subscribe(self, handler, req_id: Any, params: dict, agent: Optional[dict] = None, *, peer: str) -> None:
        """Reconnect to an existing task's stream (v1.0 SubscribeToTask)."""
        task_id = str(params.get("taskId") or params.get("id") or "")
        with self.tasks.subscribe(task_id, self._task_scope(agent, peer)) as (observation, error):
            if observation is None:
                if error == protocol.ERR_RATE_LIMITED:
                    return handler._json(200, _err(req_id, error, "Subscription quota exhausted."))
                return handler._json(200, _err(req_id, protocol.ERR_TASK_NOT_FOUND, f"task not found: {task_id}"))
            rec, fut = observation
            if rec["state"] in protocol.TERMINAL_STATES:
                return handler._json(200, _err(req_id, protocol.ERR_UNSUPPORTED_OPERATION, "task is already terminal"))
            try:
                handler.connection.settimeout(_SUBSCRIBE_WRITE_TIMEOUT)
                self._sse_headers(handler)
                snapshot = protocol.TaskStore.to_task(rec)
                self._sse_write(handler, protocol.sse_data(protocol.stream_task(snapshot), req_id))
                state, reply = self._await_reply({"future": fut}, self._keepalive(handler))
                self._emit_terminal(handler, task_id, rec["context_id"], state, reply, req_id=req_id)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                logger.debug("A2A: subscribe client disconnected or timed out")

    def _find_task(self, req_id: Any, params: dict, agent: Optional[dict], peer: str) -> tuple[str, Optional[dict], Optional[dict]]:
        """(task_id, record, None) for a task visible to ``peer``, else (task_id, None, jsonrpc_error)."""
        task_id = str(params.get("taskId") or params.get("id") or "")
        rec = self.tasks.get_scoped(task_id, self._task_scope(agent, peer))
        return task_id, rec, None if rec else _err(req_id, protocol.ERR_TASK_NOT_FOUND, f"task not found: {task_id}")

    def _rpc_tasks_get(self, req_id: Any, params: dict, agent: Optional[dict] = None, *, peer: str) -> dict:
        self._expire_waits()
        _task_id, rec, error = self._find_task(req_id, params, agent, peer)
        return error or _ok(req_id, protocol.TaskStore.to_task(rec))

    def _rpc_tasks_list(self, req_id: Any, params: dict, agent: Optional[dict] = None, *, peer: str) -> dict:
        self._expire_waits()
        offset = _to_int(params.get("pageToken") or 0, 0)
        page_size = _to_int(params.get("pageSize") or 50, 50)
        recs, next_offset, total = self.tasks.list_scoped(
            self._task_scope(agent, peer),
            context_id=str(params.get("contextId") or ""), state=str(params.get("status") or params.get("state") or ""),
            page_size=page_size, offset=max(0, offset), with_total=True)
        include_artifacts = bool(params.get("includeArtifacts", False))
        return _ok(req_id, {"tasks": [protocol.TaskStore.to_task(r, include_artifacts=include_artifacts) for r in recs],
                            "nextPageToken": str(next_offset) if next_offset else "",
                            "pageSize": max(1, min(page_size, 100)), "totalSize": total})

    def _rpc_tasks_cancel(self, req_id: Any, params: dict, agent: Optional[dict] = None, *, peer: str) -> dict:
        task_id, rec, error = self._find_task(req_id, params, agent, peer)
        if error or rec is None:
            return error or _err(req_id, protocol.ERR_TASK_NOT_FOUND, f"task not found: {task_id}")
        if rec["state"] in protocol.TERMINAL_STATES:
            return _err(req_id, protocol.ERR_TASK_NOT_CANCELABLE, f"task {task_id} already {rec['state']}")
        scope = self._task_scope(agent, peer)
        outcome = self._settle_task(task_id, protocol.STATE_CANCELED, "", scope=scope)
        if not outcome:
            current = self.tasks.get_scoped(task_id, scope)
            if current and current["state"] not in protocol.TERMINAL_STATES:
                return _err(req_id, protocol.ERR_RATE_LIMITED, "Completion recording capacity exhausted; retry cancellation.")
            return _err(req_id, protocol.ERR_TASK_NOT_CANCELABLE, f"task {task_id} already finished")
        self._turns.reset(outcome["context_id"])
        return _ok(req_id, protocol.TaskStore.to_task(outcome))

    def _register_inline_push(self, task_id: str, params: dict, agent: Optional[dict] = None, *, peer: str) -> None:
        """v1.0: message/send can carry configuration.taskPushNotificationConfig."""
        cfg = (params.get("configuration") or {}).get("taskPushNotificationConfig") or {}
        url = (cfg.get("url") or (cfg.get("pushNotificationConfig") or {}).get("url") or "") if isinstance(cfg, dict) else ""
        if url:
            self.tasks.set_push_config(task_id, str(url), self._task_scope(agent, peer))

    def _rpc_push_config_create(self, req_id: Any, params: dict, agent: Optional[dict] = None, *, peer: str) -> dict:
        task_id = str(params.get("taskId") or "")
        url = str((params.get("pushNotificationConfig") or params.get("config") or {}).get("url") or "")
        if not task_id or not url:
            return _err(req_id, protocol.ERR_INVALID_PARAMS, "taskId and pushNotificationConfig.url required")
        stored = self.tasks.set_push_config(task_id, url, self._task_scope(agent, peer))
        return _ok(req_id, stored) if stored is not None else _err(req_id, protocol.ERR_TASK_NOT_FOUND, f"task not found: {task_id}")

    def _push_config_op(self, req_id: Any, params: dict, agent: Optional[dict], peer: str, op, render) -> dict:
        """Shared get/list/delete: ``op(task_id, config_id, scope)`` falsy => not found."""
        task_id = str(params.get("taskId") or "")
        if not task_id:
            return _err(req_id, protocol.ERR_INVALID_PARAMS, "taskId required")
        found = op(task_id, str(params.get("id") or params.get("configId") or ""), self._task_scope(agent, peer))
        return _ok(req_id, render(found)) if found else _err(req_id, protocol.ERR_TASK_NOT_FOUND, f"push config not found for task: {task_id}")

    def _rpc_push_config_get(self, req_id: Any, params: dict, agent: Optional[dict] = None, *, peer: str) -> dict:
        return self._push_config_op(req_id, params, agent, peer, self.tasks.get_push_config, lambda cfg: cfg)

    def _rpc_push_config_list(self, req_id: Any, params: dict, agent: Optional[dict] = None, *, peer: str) -> dict:
        # An empty list is a valid (non-error) result, hence the ``or [[]]`` sentinel through the shared op.
        return self._push_config_op(req_id, params, agent, peer, lambda tid, _cid, scope: self.tasks.list_push_configs(tid, scope) or [[]],
                                    lambda found: {"configs": [c for c in found if c], "nextPageToken": ""})

    def _rpc_push_config_delete(self, req_id: Any, params: dict, agent: Optional[dict] = None, *, peer: str) -> dict:
        return self._push_config_op(req_id, params, agent, peer, self.tasks.delete_push_config, lambda _: {"deleted": True})

    def _send_push_notification(self, task_id: str, context_id: str, reply: str, state: str, callback_url: str) -> None:
        """POST a v1.0 StreamResponse payload to the task's registered callback (SSRF-checked URL)."""
        def fail(msg: str, *args) -> None:
            protocol.metrics.push_failed += 1
            logger.warning("A2A: push notification for task %s " + msg, task_id, *args)

        scope, localhost_mode = self._scope_ctx.copy(), self._security_context.localhost_only()
        if not scope.run(security.is_safe_callback_url, callback_url, localhost_mode=localhost_mode):
            return fail("blocked — unsafe callback URL: %s", callback_url)
        payload = protocol.status_update(task_id, context_id, state, (reply or "")[:2000])
        headers = {"Content-Type": "application/json"}
        if signature := self._security_context.sign_push_payload(payload):
            headers["X-A2A-Signature"] = signature
        try:
            status = scope.run(security.post_callback, callback_url, json.dumps(payload).encode("utf-8"), headers,
                               localhost_mode=localhost_mode)
        except Exception as e:
            return fail("failed: %s", e)
        if not 200 <= status < 300:
            return fail("got HTTP %d", status)
        protocol.metrics.push_sent += 1
        logger.debug("A2A: push notification sent for task %s", task_id)

    async def send(self, chat_id: str, content: str, reply_to: Optional[str] = None, metadata: Optional[dict[str, Any]] = None):
        """Store the originating task's outcome (context FIFO for unanchored legacy sends).
        Only sends carrying ``metadata['notify']`` (the base adapter's final-reply marker) satisfy
        the caller; progress/status/preview sends must not."""
        if not (metadata or {}).get("notify"):
            logger.debug("A2A: ignoring non-final send for context %s", chat_id)
        else:
            task_id = reply_to or _delivery_task.get()
            if task_id:
                self._resolve_delivery(task_id, protocol.STATE_COMPLETED, content or "")
            else:
                self._resolve_oldest_for_context(chat_id, protocol.STATE_COMPLETED, content or "")
        return SendResult(success=True, message_id=str(int(time.time() * 1000)))

    async def send_typing(self, chat_id: str, metadata=None) -> None:
        return None

    async def get_chat_info(self, chat_id: str) -> dict[str, Any]:
        return {"name": f"a2a:{chat_id}", "type": "dm"}

    async def on_processing_start(self, event: MessageEvent) -> None:
        _delivery_task.set(event.message_id)

    def on_processing_abandoned(self, event: MessageEvent) -> None:
        """Finalizer path: note the attempt lock-free, then settle it on the owning loop."""
        attempt_id, source = str(getattr(event, "message_id", "") or ""), getattr(event, "source", None)
        if not attempt_id or source is None:
            return
        self._abandoned.append((attempt_id, str(getattr(source, "chat_id", "") or "")))
        loop = self._loop
        if loop is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):  # loop may close after the check
                loop.call_soon_threadsafe(self._drain_abandoned)

    async def on_processing_complete(self, event: MessageEvent, outcome: ProcessingOutcome) -> None:
        """Store the outcome when processing ends without a final send, including streamed replies."""
        task_id = str(getattr(event, "message_id", "") or "")
        if task_id:
            # A streamed turn never calls send() with notify=True (the gateway suppresses the
            # normal final send once streaming delivered the body), so the SUCCESS default must
            # not resolve with "" — that strands every A2A streaming reply as an empty completed
            # task (#116944). _streamed_final_response is the same stash _final_text_for_post_turn_hooks
            # reads for /goal and /loop.
            _streamed = getattr(event, "_streamed_final_response", "")
            default = (protocol.STATE_COMPLETED, _streamed if isinstance(_streamed, str) else "")
            self._resolve_delivery(task_id, *{
                ProcessingOutcome.FAILURE: (protocol.STATE_FAILED, "[agent processing failed]"),
                ProcessingOutcome.CANCELLED: (protocol.STATE_CANCELED, ""),
            }.get(outcome, default))
            self._finish_delivery(event)
