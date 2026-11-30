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
import socket
import re
import threading
import time
import urllib.parse
import urllib.request
from collections import OrderedDict, deque
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FuturesTimeout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType, ProcessingOutcome
from gateway.config import Platform
from gateway.platforms._shared import coerce_port as _to_int, get_scoped_secret as _get_scoped_secret

from . import protocol, security

logger = logging.getLogger(__name__)

_DEFAULT_PORT = 9900
# Outcomes that end the request thread's wait but not the task (see A2AAdapter._finish -> _park_task).
_TIMED_OUT = (protocol.STATE_FAILED, "[agent did not reply in time]")
_CLIENT_GONE = (protocol.STATE_FAILED, "[client disconnected]")
_STILL_WORKING = "[still working: poll tasks/get for the reply]"
# seconds: orphan grace floor / ceiling / watchdog period. The ceiling keeps the sweep
# meaningful when A2A_REPLY_TIMEOUT is absurd (1e18 would never fail an orphan).
_MIN_ORPHAN_TIMEOUT, _MAX_ORPHAN_TIMEOUT, _WATCHDOG_INTERVAL = 300, 86400, 60
# Job budget: how long a task may stay WORKING once its requester stopped waiting (reply window
# elapsed, or accept-then-poll accepted). Separate knob from A2A_REPLY_TIMEOUT on purpose — the reply
# window bounds ONE request, the job budget bounds the WORK. Doubling the reply window alone never
# made a 60-minute suite answerable; this does.
_JOB_TIMEOUT_DEFAULT, _MIN_JOB_TIMEOUT, _MAX_JOB_TIMEOUT = 3600, 60, 86400
_MAX_BODY = 1_048_576  # 1MB max request body — prevents DoS via memory exhaustion
_SSE_KEEPALIVE = 5  # seconds between SSE keepalive comments

_DEFAULT_DESCRIPTION = "Hermes Agent — a general-purpose agent reachable over A2A."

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
)
# JSON-RPC method -> (adapter handler name, is_v1)
_METHODS: dict[str, tuple[str, bool]] = {
    m: (handler, i == 0) for handler, *methods in _METHOD_TABLE for i, m in enumerate(methods)
}


def _reply_timeout() -> float:
    """Seconds to wait for the agent to answer an inbound task."""
    try:
        return max(1.0, float(os.getenv("A2A_REPLY_TIMEOUT", "300")))
    except (ValueError, TypeError):
        return 300.0


def _orphan_timeout() -> float:
    """Orphan grace must never expire before a configured reply window, but stays bounded."""
    return min(float(_MAX_ORPHAN_TIMEOUT), max(float(_MIN_ORPHAN_TIMEOUT), _reply_timeout()))


def _job_timeout() -> float:
    """Seconds a task may stay WORKING after its requester stopped waiting (A2A_JOB_TIMEOUT).
    The reply window bounds ONE request; this bounds the WORK — so a 60-minute suite can still land."""
    try:
        budget = float(os.getenv("A2A_JOB_TIMEOUT", str(_JOB_TIMEOUT_DEFAULT)))
    except (ValueError, TypeError):
        budget = float(_JOB_TIMEOUT_DEFAULT)
    return min(float(_MAX_JOB_TIMEOUT), max(float(_MIN_JOB_TIMEOUT), budget))


# What a poller reads when the adapter stops blocking on a reply (tasks/get status.message). The rule
# itself lives here so the *error hint* carries it: a requester hitting the ceiling is exactly the
# audience that never finds it in a doc.
_ASYNC_ACCEPTED_NOTE = (
    "Task accepted for asynchronous execution — this peer answers with the task id instead of holding "
    "the request for the whole job. Poll tasks/get until the state is terminal, or use tasks/subscribe / "
    "message/stream for live updates. Jobs that may outlive A2A_REPLY_TIMEOUT must be sent this way "
    "(configuration.returnImmediately=true, A2A v1.0; blocking=false, A2A v0.2) or handed off as a kanban "
    "card — never as a blocking message/send.")

# Sentinel reply used when a sweep (the job budget) tombstones a still-waiting task. It tells the
# late-finalize callback that the outcome is already recorded, so it is not counted a second time.
_SWEPT_REPLY = "[task already tombstoned by the A2A sweep]"

# Out-of-band signal from a *blocking* forwarded send whose owner accepted the turn but did not
# finish inside this request's reply window. This is a reply-slot sentinel, never a task state: the
# owner's admission ledger — not this thread's clock — owns the task from here on, so the caller
# parks it owner-backed instead of recording FAILED. NUL-prefixed so it cannot collide with any
# real final_response.
_FORWARDED_PENDING = "\x00a2a-forwarded-pending"

# What a poller reads when the owner's admission turns `unknown`: the owner restarted mid-turn and
# the turn is never replayed. Reporting the loss explicitly is what lets the caller decide to resend;
# mapping `unknown` to WORKING parks the caller forever, and no sweep ends it — the task is active,
# not parked, so the job budget never applies to it.
_OWNER_LOST_TURN_NOTE = (
    "Task failed: the owner restarted while this turn was running and it will not be replayed. "
    "Send the work again if you still need it.")


def _window_elapsed_note() -> str:
    return (
        f"A2A reply window ({_reply_timeout():.0f}s) elapsed while the agent was still working — the task is "
        "NOT failed and stays pollable via tasks/get; the reply lands there when the work finishes. Send jobs "
        "that may outlive the reply window with configuration.returnImmediately=true so you hold the task id "
        "from the start (see the A2A long-jobs docs).")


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
            return self._json(200, protocol.metrics.snapshot())
        if subpath not in ("/", "/health"):
            return self._json(404, {"error": "not found"})
        payload = {"status": "ok", "agent": agent.get("name") or adapter.agent_name,
                   # Timings an operator/requester can read live instead of guessing from .env files.
                   "reply_timeout_seconds": int(_reply_timeout()), "job_timeout_seconds": int(_job_timeout())}
        # Agent Cards are public; profile/tenant topology is not leaked on remote unauthenticated GETs.
        sec = adapter._security_context
        if sec.localhost_only() or sec.authenticate(self.headers.get("Authorization"), self._client_ip()) is not None:
            payload["served_agents"] = adapter._served_agent_summary(public_url=public_url)
        self._json(200, payload)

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
        if handler_name == "_rpc_message_send":
            self._json(200, adapter._rpc_message_send(req_id, params, identity, agent=agent, v1_response=is_v1))
        elif handler_name == "_rpc_message_stream":
            adapter._rpc_message_stream(self, req_id, params, identity, agent=agent)
        elif handler_name == "_rpc_tasks_subscribe":
            adapter._rpc_tasks_subscribe(self, req_id, params, agent=agent)
        else:  # plain JSON task / push-config queries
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
        self._agents = self._load_served_agents(extra)
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._server_thread = self._watchdog_thread = None  # type: Optional[threading.Thread]
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._watchdog_stop = threading.Event()
        # Per-adapter protocol state (not module-global).
        self.tasks, self._turns, self._rate_limiter = protocol.TaskStore(), protocol.TurnTracker(), protocol.RateLimiter()
        # Pending reply futures: task_id -> (context_id, Future). _pending_order keeps per-context
        # FIFO so adapter.send() — which only knows the context — resolves the oldest task.
        self._pending: dict[str, tuple[str, Future]] = {}
        self._pending_order: dict[str, deque[str]] = {}
        # Request ownership outlives reply Futures and also covers synchronous profile forwards.
        self._active_tasks: set[str] = set()
        # Admission ids this process already forwarded; a resend of one is a retry, not a new turn.
        self._forwarded_inputs: OrderedDict[str, None] = OrderedDict()
        # Parked tasks: the requester stopped waiting (reply window elapsed, or the call asked for
        # accept-then-poll) while the agent is still working. They stay in _active_tasks on purpose —
        # that membership is what keeps the orphan sweep off them and lets the late reply land — and
        # are bounded by _job_timeout() instead of the reply window. Maps task_id -> the pending
        # record, because the budget sweep needs that record to mark the task tombstoned before it
        # tears the pending entry down (otherwise its late reply steals the next reply on the context).
        self._parked: dict[str, dict] = {}
        self._pending_lock = threading.Lock()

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

    async def connect(self, **_kwargs) -> bool:
        # Capture the gateway loop so the HTTP thread can marshal events via run_coroutine_threadsafe.
        self._loop = asyncio.get_running_loop()
        try:
            self._httpd = _http_server_class(self.host)((self.host, self.port), A2ARequestHandler)
        except OSError as e:
            logger.error("A2A: could not bind %s:%s — %s", self.host, self.port, e)
            self._set_fatal_error("bind_failed", f"A2A bind failed: {e}", retryable=True)
            return False
        self._httpd.daemon_threads = True
        self._httpd.adapter = self  # type: ignore[attr-defined]
        self._server_thread = _daemon_thread(self._httpd.serve_forever, "a2a-http")
        self._watchdog_stop.clear()  # disconnect sets it; reset for reconnection
        self._watchdog_thread = _daemon_thread(self._watchdog_loop, "a2a-watchdog")
        self._mark_connected()
        logger.info("A2A: serving Agent Card + JSON-RPC on http://%s:%s (%s) as %r; %d routed agent(s)", self.host, self.port,
                    "localhost-only" if self._security_context.localhost_only() else "REMOTE (bearer auth)", self.agent_name, len(self._agents))
        sec = self._security_context
        if sec.dispatch_fails_closed():
            logger.error("A2A: exposed on non-loopback bind %s with no A2A_TRUSTED_PEERS; every dispatch will be refused (403). "
                         "Set A2A_TRUSTED_PEERS, or A2A_ALLOW_ALL_USERS=true for a trusted network.", self.host)
        self._wire_plugin_handlers(None)  # plugin-registered native handlers
        return True

    async def disconnect(self) -> None:
        self._mark_disconnected()
        self._watchdog_stop.set()
        if self._httpd is not None:
            with contextlib.suppress(Exception):
                self._httpd.shutdown()
                self._httpd.server_close()
            self._httpd = None
        # Fail any in-flight replies so blocked HTTP threads don't hang.
        with self._pending_lock:
            for tid in list(self._pending):
                self._resolve_locked(tid, protocol.STATE_FAILED, "[agent shutting down]")
            self._pending.clear()
            self._pending_order.clear()
            self._active_tasks.clear()
            self._parked.clear()

    def _watchdog_loop(self) -> None:
        """Background thread that fails orphaned tasks (keeps them queryable)."""
        while not self._watchdog_stop.wait(_WATCHDOG_INTERVAL):
            try:
                self._fail_orphans_once()
            except Exception:
                logger.debug("A2A: watchdog error", exc_info=True)

    def _refresh_owner_backed_once(self) -> None:
        """Drive forwarded tasks from the owner's ledger rather than from this process's clock.

        ``tasks/get`` refreshes on every poll, but a registered ``taskPushNotificationConfig`` never
        fires and ``tasks/subscribe`` keeps its stream on WORKING, so nothing else ends these tasks —
        the owner can be finished for hours while our copy says WORKING. Refreshing here wakes both.
        The refresh is idempotent: ``TaskStore.complete`` answers None once the task is terminal, so
        a task every tick sees as finished is recorded exactly once.
        """
        for rec in self.tasks.forwarded():
            try:
                self._refresh_forwarded_state(
                    rec, self._agents.get(rec.get("agent_slug") or "") or {}
                )
            except Exception:
                logger.debug(
                    "A2A: owner-ledger refresh for %s failed",
                    rec.get("task_id"),
                    exc_info=True,
                )

    def _fail_orphans_once(self) -> list[str]:
        """Fail stale tasks that no request still owns, plus parked tasks that outlived the job budget."""
        # A forwarded task's deadline lives in the owner's admission ledger, not in this process: only
        # an owner-ledger read ends it. Refresh those first, so a task the owner already finished
        # records its real outcome instead of being failed on our clock.
        self._refresh_owner_backed_once()
        with self._pending_lock:
            active_tasks = set(self._active_tasks)
            parked = set(self._parked)
        timeout = _orphan_timeout()
        # An INPUT_REQUIRED task is waiting on the human, not on a reply window: the short orphan grace
        # must not fail a clarification while it is being answered. It is not parked (its reply already
        # landed, so no late reply can arrive) and _finalize_task has already popped it from
        # _active_tasks — without this exclusion the 300s sweep is what kills it.
        awaiting_input = set(self.tasks.input_required())
        failed = self.tasks.fail_orphans(timeout, exclude=active_tasks | awaiting_input)
        for tid in failed:
            logger.warning("A2A: orphaned task %s marked failed (timeout %gs)", tid, timeout)
            self._drop_swept_pending(tid)
        # Parked tasks are deliberately excluded above (a live entry is what lets the late reply land),
        # so the job budget is the only thing that ever bounds them. The same budget is the only bound on
        # an unanswered clarification: it is off the short sweep, never off the clock.
        job = _job_timeout()
        expired = self.tasks.fail_orphans(job, exclude=active_tasks - parked, only=parked | awaiting_input,
                                          reason=f"[task exceeded A2A_JOB_TIMEOUT={job:.0f}s — no reply within the job budget]",
                                          force_terminal=True)
        for tid in expired:
            logger.warning("A2A: parked task %s marked failed (job budget %.0fs)", tid, job)
            # Full teardown, not just a _parked removal: a pending entry left here keeps the task id at
            # the HEAD of _pending_order[context_id], and adapter.send() resolves replies oldest-first —
            # so the tombstone would eat the *next* real reply on that (reused) context and lose that
            # task's answer too. Tombstone first (see _drop_swept_pending) so a reply already in flight
            # cannot resurrect the task behind our back.
            self._drop_swept_pending(tid)
        # A parked task that exhausts the job budget is a terminal failure like any other, so a
        # registered taskPushNotificationConfig must hear about it. _drop_swept_pending resolves the
        # waiter with the sweep sentinel, which makes the late-finalize path skip _record_outcome —
        # and _record_outcome is the only thing that pushes. Push here instead.
        for tid in expired:
            rec = self.tasks.get(tid)
            if rec is not None:
                self._send_push_notification(tid, rec["context_id"], rec.get("reply", ""),
                                             protocol.STATE_FAILED)
        failed += expired
        protocol.metrics.tasks_failed += len(failed)
        return failed

    def _drop_swept_pending(self, task_id: str) -> None:
        """Tear down a task the sweep just made terminal: cancel its waiter and drop every pending
        container entry. Idempotent — the task store already ignores a second terminal transition,
        so counting it twice is impossible.
        """
        with self._pending_lock:
            entry = self._pending.get(task_id)
        if entry is not None and not entry[1].done():
            # Resolve the waiter with a sentinel the late-finalize path recognises as "already
            # tombstoned": the store is authoritative, so the outcome is NOT recorded a second time.
            entry[1].set_result((protocol.STATE_FAILED, _SWEPT_REPLY))
        self._pop_pending(task_id)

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

    def _add_pending(self, task_id: str, context_id: str) -> Future:
        fut: Future = Future()
        with self._pending_lock:
            self._active_tasks.add(task_id)
            self._pending[task_id] = (context_id, fut)
            self._pending_order.setdefault(context_id, deque()).append(task_id)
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
            self._parked.pop(task_id, None)
            entry = self._pending.pop(task_id, None)
            order = self._pending_order.get(entry[0]) if entry else None
            if order and task_id in order:
                order.remove(task_id)
            if order is not None and not order:
                self._pending_order.pop(entry[0], None)

    def _park_task(self, pending: dict, note: str) -> dict:
        """Stop waiting for a reply WITHOUT failing the task. The requester gets a WORKING task it can
        poll, and the eventual reply still lands in the task store (audit, push, tasks/get) instead of
        dying with the HTTP thread — which is exactly what a reply-window expiry used to do to a long
        job's result."""
        task_id = pending["task_id"]
        if pending["future"].done():
            # The agent answered in the same breath as the deadline (or the sweep tombstoned it):
            # the real outcome is already available, so park nothing — reporting WORKING here would
            # tell the caller to poll a task that is finished. Caller checks done() first in the
            # blocking path; this keeps the accept-then-poll path consistent with it.
            try:
                state, reply = pending["future"].result()
            except Exception:
                state, reply = protocol.STATE_FAILED, "[agent reply lost]"
            state, reply = self._finalize_task(pending, state, reply)
            return protocol.build_task(task_id, pending["context_id"], state, reply,
                                       created_at=pending["created_iso"])
        with self._pending_lock:
            self._parked[task_id] = pending
        self._attach_late_finalize(pending)
        self.tasks.set_state(task_id, protocol.STATE_WORKING)
        self.tasks.note(task_id, note)
        logger.info("A2A: task %s parked (reply window / accept-then-poll) — result lands on completion", task_id)
        return protocol.build_task(task_id, pending["context_id"], protocol.STATE_WORKING, note,
                                   created_at=pending["created_iso"])

    def _attach_late_finalize(self, pending: dict) -> None:
        """Hand the task's outcome to whoever resolves its future once no HTTP thread waits on it.
        Resolvers run in the gateway's event loop (adapter.send / on_processing_complete), so the
        finalization itself — sqlite, audit jsonl, push POST — runs on a throwaway worker thread."""
        if pending.get("late_finalizer"):
            return
        pending["late_finalizer"] = True

        def _land(fut: Future, owned: Optional[dict] = None) -> None:
            owned = owned if owned is not None else dict(pending)
            try:
                state, reply = fut.result()
            except Exception:
                state, reply = protocol.STATE_FAILED, "[agent reply lost]"
            if reply == _SWEPT_REPLY:
                # The job-budget sweep already tombstoned this task and counted it failed. Its pending
                # entry is gone, so re-recording the outcome here would count the SAME task as both
                # failed and completed. _pop_pending() is already idempotent, so just leave it.
                return
            threading.Thread(target=self._finalize_task, args=(owned, state, reply),
                             name="a2a-late-finalize", daemon=True).start()

        pending["future"].add_done_callback(_land)

    def _resolve_locked(self, task_id: str, state: str, text: str) -> bool:
        entry = self._pending.get(task_id)
        if not entry or entry[1].done():
            return False
        entry[1].set_result((state, text))
        return True

    def _resolve_task(self, task_id: str, state: str, text: str) -> bool:
        with self._pending_lock:
            return self._resolve_locked(task_id, state, text)

    def _resolve_oldest_for_context(self, context_id: str, state: str, text: str) -> bool:
        with self._pending_lock:
            return any(self._resolve_locked(tid, state, text) for tid in self._pending_order.get(context_id, ()))

    def _scope_for_agent(self, agent: Optional[dict]) -> tuple[str, str]:
        return tuple(str((agent or self._agents[""]).get(k) or "") for k in ("slug", "tenant"))

    def _end_task(self, rec: dict, state: str, text: str, stored_reply: str = "") -> tuple[dict, None]:
        """Complete a task immediately (rejected / not ready) and build its terminal Task."""
        self.tasks.complete(rec["task_id"], state, stored_reply)
        # Same terminal invariant as `_record_outcome`: a terminal task's tuple addresses nothing live.
        protocol.drop_task_identity(rec["task_id"])
        protocol.metrics.tasks_failed += state == protocol.STATE_FAILED
        return protocol.build_task(rec["task_id"], rec["context_id"], state, text, created_at=rec["created_iso"]), None

    def _prepare_task(self, params: dict, peer: str, agent: Optional[dict] = None) -> tuple[Optional[dict], Optional[dict]]:
        """Validate, register, and dispatch an inbound message (HTTP worker thread). Returns
        (terminal_task, None) when it ends immediately, else (None, pending) with the future to wait on."""
        agent = agent or self._agents[""]
        text = protocol.extract_text(params)
        forwarded = not agent.get("local", True)
        message_id = protocol.extract_message_id(params) if forwarded else ""
        context_id = protocol.extract_context_id(params)
        if not context_id:
            # A retry of a first send repeats the messageId and omits the contextId it never received.
            scope = "\0".join((*self._scope_for_agent(agent), peer))
            context_id = protocol.message_context_id(scope, message_id) if message_id else protocol.new_context_id()
        # A retry after a timeout must find its accepted work, not queue a second turn.
        input_id = ("a2a-msg:" + hashlib.sha256(f"{context_id}\0{message_id}".encode()).hexdigest()
                    if message_id else None)
        # The process LRU answers concurrent resends atomically; the durable context log answers
        # one whose id the LRU evicted or a restart forgot.
        retry = input_id is not None and (self._note_forwarded_input(input_id)
                                          or protocol.logged_input(context_id, input_id))
        task_id = protocol.new_task_id()
        # The owner answers a resend from the accepted admission; it is not another turn of the loop.
        turn = 0 if retry else self._turns.track(context_id)
        max_turns = protocol.max_pingpong_turns()
        rec = self.tasks.create(task_id, context_id, peer, *self._scope_for_agent(agent),
                                input_id=(input_id or task_id) if forwarded else "")
        if not retry and (turn > max_turns or not text):
            self._forget_forwarded_input(input_id)
        if turn > max_turns:
            protocol.metrics.anti_loop_triggers += 1
            logger.warning("A2A: anti-loop triggered for context %s (turn %d > %d)", context_id, turn, max_turns)
            return self._end_task(rec, protocol.STATE_REJECTED, f"Anti-loop protection: context {context_id} exceeded "
                                  f"{max_turns} turns. Start a new context or increase A2A_MAX_PINGPONG_TURNS.")
        if not text:
            return self._end_task(rec, protocol.STATE_REJECTED, "Empty task — nothing to do.")
        framed = security.wrap_inbound(peer, text)
        security.audit("inbound", peer, task_id, text)
        if not retry:
            protocol.persist_message(context_id, "user", text, task_id, input_id=input_id or "")
            protocol.metrics.inbound_total += 1
        self._register_inline_push(task_id, params, agent=agent)
        if forwarded:
            self._activate_task(task_id)
            if self._return_immediately(params):
                # Accept-then-poll on a forwarded route — the path in the #91687 field report. Take
                # the first durable receipt and keep the task identity, so a job longer than the reply
                # window never rides on this request thread; tasks/get reads the owner ledger from here.
                return self._forward_accept(rec, task_id, context_id, peer, agent, framed,
                                            input_id or task_id), None
            parked_owner_backed = False
            try:
                reply, state = self._forward_to_profile(agent, peer, context_id, framed, input_id=input_id or task_id)
                if reply == _FORWARDED_PENDING:
                    # Owner accepted, job outlived this request's reply window. Park it exactly like
                    # accept-then-poll: keep it active + WORKING, persist the identity, and let the
                    # watchdog's ledger refresh record the real result. The blocking caller gets an
                    # async-accept hint instead of a false FAILED its owner can never answer.
                    self.tasks.set_state(task_id, protocol.STATE_WORKING)
                    self.tasks.note(task_id, _ASYNC_ACCEPTED_NOTE)
                    protocol.persist_task_identity(rec)
                    parked_owner_backed = True
                    return protocol.build_task(task_id, context_id, protocol.STATE_WORKING,
                                               _ASYNC_ACCEPTED_NOTE, created_at=rec["created_iso"]), None
                self._record_outcome(task_id, context_id, peer, state, reply)
                return protocol.build_task(task_id, context_id, state, reply, created_at=rec["created_iso"]), None
            finally:
                # A parked forwarded task must stay in _active_tasks: that set is the exemption from
                # the short orphan sweep, whose deadline is the owner's ledger, not our clock.
                if not parked_owner_backed:
                    self._pop_pending(task_id)
        if self._loop is None or self._message_handler is None:
            return self._end_task(rec, protocol.STATE_FAILED, "Agent gateway not ready to accept A2A tasks.")
        fut = self._add_pending(task_id, context_id)
        event = MessageEvent(text=framed, message_type=MessageType.TEXT, message_id=task_id,
                             source=self.build_source(chat_id=context_id, chat_name=f"a2a:{peer}", chat_type="dm", user_id=peer, user_name=peer))
        try:
            asyncio.run_coroutine_threadsafe(self.handle_message(event), self._loop)
        except Exception as e:
            msg = security.redact_outbound(f"Dispatch failed: {e}")
            try:
                return self._end_task(rec, protocol.STATE_FAILED, msg, stored_reply=msg)
            finally:
                self._pop_pending(task_id)
        self.tasks.set_state(task_id, protocol.STATE_WORKING)
        return None, {"task_id": task_id, "context_id": context_id, "peer": peer, "future": fut, "created_iso": rec["created_iso"], "started": time.time()}

    def _forward_to_profile(self, agent: dict, peer: str, context_id: str, framed_text: str,
                            *, input_id: Optional[str] = None) -> tuple[str, str]:
        """Forward to the destination owner; never open its canonical database here."""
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
            # a2a.forward (wait=True) timed out: the owner accepted the turn but the job outlived
            # this request's reply window. Do NOT report FAILED — the work is still live in the
            # owner's admission ledger. Signal the caller to park it owner-backed (persist identity,
            # stay WORKING) so the watchdog's ledger refresh lands the eventual result.
            return _FORWARDED_PENDING, protocol.STATE_WORKING
        except Exception as exc:
            # Boundary for a network peer: the full error stays in the local log, the reply is redacted.
            logger.warning("A2A: dispatch to profile %r unverified", profile, exc_info=True)
            return security.redact_outbound(f"Profile dispatch unverified: {exc}"), protocol.STATE_FAILED
        result = receipt.get('result') or {}
        completed = receipt.get('outcome') == 'completed' and not result.get('failed')
        return (security.redact_outbound(result.get('final_response') or ''),
                protocol.STATE_COMPLETED if completed else protocol.STATE_FAILED)

    def _forward_accept(self, rec: dict, task_id: str, context_id: str, peer: str,
                        agent: dict, framed_text: str, input_id: str) -> dict:
        """Accept-then-poll on a forwarded route: hand the caller the first durable receipt.

        The owner's admission IS the task state from here on (read back through ``a2a.status``), so
        neither the reply window nor an age budget applies: the task stays WORKING until the ledger
        says otherwise. A receipt already terminal is recorded as any other outcome.
        """
        from gateway.session_a2a import forward_to_owner
        profile = str(agent.get("profile") or agent.get("slug") or "").strip()
        home = _profile_home(profile)
        if not home:
            return self._end_task(rec, protocol.STATE_FAILED, "[profile unavailable]")[0]
        try:
            receipt = asyncio.run(forward_to_owner(
                home, agent=str(agent.get("slug") or profile or "agent"),
                tenant=str(agent.get("tenant") or ""), peer=peer, context_id=context_id,
                input_id=input_id, text=framed_text,
                timeout=int(agent.get("timeout") or _reply_timeout()), wait=False))
        except Exception as exc:
            # Boundary for a network peer: the full error stays in the local log, the reply is redacted.
            logger.warning("A2A: forwarded accept for profile %r unverified", profile, exc_info=True)
            return self._end_task(rec, protocol.STATE_FAILED,
                                  security.redact_outbound(f"Profile dispatch unverified: {exc}"))[0]
        if str(receipt.get("status") or "") == "terminal":
            result = receipt.get("result") or {}
            completed = receipt.get("outcome") == "completed" and not result.get("failed")
            reply = security.redact_outbound(result.get("final_response") or "")
            outcome = protocol.STATE_COMPLETED if completed else protocol.STATE_FAILED
            self._record_outcome(task_id, context_id, peer, outcome, reply)
            return protocol.build_task(task_id, context_id, outcome, reply, created_at=rec["created_iso"])
        self.tasks.set_state(task_id, protocol.STATE_WORKING)
        self.tasks.note(task_id, _ASYNC_ACCEPTED_NOTE)
        # The owner accepted, so the tuple must outlive this process: a restart otherwise answers
        # tasks/get with "not found" for work that is still running.
        protocol.persist_task_identity(rec)
        return protocol.build_task(task_id, context_id, protocol.STATE_WORKING, _ASYNC_ACCEPTED_NOTE,
                                   created_at=rec["created_iso"])

    def _refresh_forwarded_state(self, rec: Optional[dict], agent: Optional[dict]) -> Optional[dict]:
        """Map a forwarded task's state from the owner's admission ledger (accept-then-poll).

        The plugin never opens the served profile's database — it asks the owner (``a2a.status``) and
        maps ``queued`` -> SUBMITTED, ``started`` -> WORKING, ``unknown`` -> FAILED (the owner lost the
        turn), ``terminal`` -> its outcome. A task with no stored identity, an unreachable owner, or a
        missing admission keeps its state.
        """
        if rec is None or not rec.get("input_id") or rec.get("state") in protocol.TERMINAL_STATES:
            return rec
        from gateway.session_a2a import status_from_owner
        # The destination is the identity's own slug/tenant, not the caller's agent dict: the root
        # endpoint is a passthrough, and asking the root profile's owner for another profile's
        # admission finds nothing — so a poll through it parks the caller forever.
        agent = self._agents.get(rec.get("agent_slug") or "") or {}
        home = _profile_home(str(rec.get("agent_slug") or "").strip())
        if not home:
            return rec
        try:
            state = asyncio.run(status_from_owner(
                home, agent=rec.get("agent_slug") or "agent",
                tenant=rec.get("tenant") or "", peer=rec["peer"], context_id=rec["context_id"],
                input_id=rec["input_id"], timeout=int(agent.get("timeout") or _reply_timeout())))
        except Exception:
            logger.debug("A2A: forwarded status read for %s failed", rec.get("task_id"), exc_info=True)
            return rec
        ledger = str(state.get("status") or "")
        task_id = rec["task_id"]
        if ledger == "queued":
            self.tasks.set_state(task_id, protocol.STATE_SUBMITTED)
        elif ledger == "started":
            self.tasks.set_state(task_id, protocol.STATE_WORKING)
            self.tasks.note(task_id, _ASYNC_ACCEPTED_NOTE)
        elif ledger == "unknown":
            # The owner restarted mid-turn: recover_session_inputs turns `started` into `unknown` and it
            # stays there — only an operator's resolve_unknown, or the last viewer closing the session,
            # ends it, and an A2A forward has no viewer. Reported as WORKING the caller would poll
            # forever, and no sweep would end it: the task is active, not parked, so the job budget
            # never applies. Report the loss explicitly instead, so the caller can decide to resend.
            self._record_outcome(task_id, rec["context_id"], rec["peer"], protocol.STATE_FAILED,
                                 _OWNER_LOST_TURN_NOTE)
        elif ledger == "terminal":
            result = state.get("result") or {}
            completed = state.get("outcome") == "completed" and not result.get("failed")
            reply = security.redact_outbound(result.get("final_response") or "")
            outcome = protocol.STATE_COMPLETED if completed else protocol.STATE_FAILED
            self._record_outcome(task_id, rec["context_id"], rec["peer"], outcome, reply)
        else:  # missing: no admission under this identity — leave the task as it stands
            return rec
        return self.tasks.get(task_id) or rec

    def _record_outcome(self, task_id: str, context_id: str, peer: str, state: str, reply: str,
                        started: Optional[float] = None) -> None:
        """Persist + audit + count a finished task, mark it terminal, and fire its push callback.

        Idempotent, and gated on the store's own transition: ``TaskStore.complete`` is atomic and
        answers None once the task is terminal, so only the caller that actually finished the task
        writes the conversation-log line, the audit row and the metric. Two concurrent polls of a
        forwarded task — or a poll after a restart — both read the same terminal ledger state, and
        without this gate each of them recorded the outcome again.
        """
        if self.tasks.complete(task_id, state, reply) is None:
            return
        # A forwarded task is activated on accept so the short orphan sweep cannot fail work whose
        # deadline lives in the owner's ledger. Once THAT ledger records the terminal outcome here,
        # the id is no longer an active exclusion — drop it, or it accumulates for the process life.
        # (_pop_pending discards it on local/accept paths; this covers ledger refresh, which records
        # the outcome without popping. Every caller runs outside _pending_lock.)
        with self._pending_lock:
            self._active_tasks.discard(task_id)
        # Terminal: the tuple no longer addresses anything live, so a restart must not rebuild a
        # SUBMITTED task from it. Local tasks never had one, so this is a no-op for them.
        protocol.drop_task_identity(task_id)
        protocol.persist_message(context_id, "agent", reply, task_id)
        security.audit("outbound", peer, task_id, reply)
        m = protocol.metrics
        if state in (protocol.STATE_COMPLETED, protocol.STATE_INPUT_REQUIRED):
            m.outbound_total, m.tasks_completed = m.outbound_total + 1, m.tasks_completed + 1
            if started is not None:
                m.record_latency(time.time() - started)
        else:
            m.tasks_failed += 1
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
                        return _CLIENT_GONE
            except Exception:
                return on_timeout

    def _await_reply(self, pending: dict, keepalive=None) -> tuple[str, str]:
        return self._await_future(pending["future"], pending["started"] + _reply_timeout(), keepalive, _TIMED_OUT)

    def _finish(self, pending: dict, keepalive=None) -> tuple[str, str]:
        """Wait up to A2A_REPLY_TIMEOUT; past it, or once the stream client is gone, PARK the task
        instead of failing it (see _park_task). One budget bounds a parked task: A2A_JOB_TIMEOUT."""
        out = self._await_reply(pending, keepalive)
        if out is _TIMED_OUT or out is _CLIENT_GONE:
            note = _window_elapsed_note() if out is _TIMED_OUT else _STILL_WORKING
            # The park IS the handoff: `_park_task` registers the late finalizer that ends the task
            # once the agent answers, and `_pop_pending` only runs after that registration. If the
            # registration itself fails the task has no watcher, so it must take the ordinary cleanup
            # path (record + pop) rather than be left in _pending with nothing able to end it.
            try:
                task = self._park_task(pending, note)
            except Exception:
                logger.warning("A2A: park handoff failed for %s; recording the failure",
                               pending["task_id"], exc_info=True)
                return self._finalize_task(pending, protocol.STATE_FAILED, "[agent reply lost]")
            status = task.get("status", {})
            return status.get("state", protocol.STATE_WORKING), protocol.extract_text(status.get("message", {}) or {})
        return self._finalize_task(pending, *out)

    @staticmethod
    def _return_immediately(params: dict) -> bool:
        """Accept-then-poll: v1.0 ``configuration.returnImmediately=true`` (spec default is blocking),
        v0.2 ``configuration.blocking=false`` with the inverted polarity."""
        cfg = params.get("configuration")
        if not isinstance(cfg, dict):
            return False
        return cfg.get("returnImmediately") is True or cfg.get("blocking") is False

    def _rpc_message_send(self, req_id: Any, params: dict, peer: str, agent: Optional[dict] = None, v1_response: bool = False) -> dict:
        task, pending = self._prepare_task(params, peer, agent=agent)
        if task is None:
            if self._return_immediately(params):
                # Accept-then-poll: hold the task id from the start so a long job never rides on a reply window.
                task = self._park_task(pending, _ASYNC_ACCEPTED_NOTE)
            else:
                state, reply = self._finish(pending)
                task = protocol.build_task(pending["task_id"], pending["context_id"], state, reply,
                                           created_at=pending["created_iso"])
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
        self._sse_headers(handler)
        pending = None
        try:
            terminal, pending = self._prepare_task(params, peer, agent=agent)
            if terminal is not None:
                return self._emit_terminal(handler, terminal["id"], terminal["contextId"], terminal["status"]["state"],
                                           protocol.extract_text(terminal.get("status", {}).get("message", {}) or {}), req_id=req_id)
            task_id, context_id = pending["task_id"], pending["context_id"]
            submitted = protocol.build_task(task_id, context_id, protocol.STATE_SUBMITTED, created_at=pending["created_iso"])
            self._sse_write(handler, protocol.sse_data(protocol.stream_task(submitted), req_id))
            self._sse_write(handler, protocol.sse_data(protocol.status_update(task_id, context_id, protocol.STATE_WORKING), req_id=req_id))
            state, reply = self._finish(pending, keepalive=self._keepalive(handler))
            pending = None  # a parked task ends the stream on WORKING; the client follows it via tasks/get
            self._emit_terminal(handler, task_id, context_id, state, reply, req_id=req_id)
        except (BrokenPipeError, ConnectionResetError):
            if pending is not None:
                # Client left mid-stream: park rather than fail, so the work and its result survive the socket.
                self._park_task(pending, _STILL_WORKING)
            logger.debug("A2A: stream client disconnected")

    def _rpc_tasks_subscribe(self, handler, req_id: Any, params: dict, agent: Optional[dict] = None) -> None:
        """Reconnect to an existing task's stream (v1.0 SubscribeToTask)."""
        task_id, rec, error = self._find_task(req_id, params, agent)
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

    def _find_task(self, req_id: Any, params: dict, agent: Optional[dict]) -> tuple[str, Optional[dict], Optional[dict]]:
        """(task_id, record, None) for a visible task, else (task_id, None, jsonrpc_error)."""
        task_id = str(params.get("taskId") or params.get("id") or "")
        rec = self.tasks.get(task_id, *self._scope_for_agent(agent))
        if rec is None:
            rec = self._restore_task(task_id, agent)
        return task_id, rec, None if rec else _err(req_id, protocol.ERR_TASK_NOT_FOUND, f"task not found: {task_id}")

    def _restore_task(self, task_id: str, agent: Optional[dict]) -> Optional[dict]:
        """Rebuild a forwarded task a restart dropped, from the identity it persisted on disk.

        The identity tuple is what addresses the owner's admission, so without it a tasks/get after a
        restart answers "not found" for work that may still be running. The record comes back in
        SUBMITTED state and tasks/get then refreshes it from the ledger, so the caller reads the real
        state rather than a guess. A task with no persisted identity (a local task, or one we never
        forwarded) stays not-found, exactly as before.
        """
        identity = protocol.load_task_identity(task_id)
        if not identity or identity.get("task_id") != task_id or not identity.get("input_id"):
            return None
        if not protocol.TaskStore._in_scope(identity, *self._scope_for_agent(agent)):
            return None
        rec = self.tasks.create(task_id, identity.get("context_id") or "", identity.get("peer") or "",
                                identity.get("agent_slug") or "", identity.get("tenant") or "",
                                input_id=identity["input_id"])
        # A restored task is owner-backed: its deadline lives in the owner's ledger, not here, so the
        # age sweep must not fail it. The watchdog's ledger refresh is what ends it.
        self._activate_task(task_id)
        protocol.keep_task_identity(task_id)
        return rec

    def _rpc_tasks_get(self, req_id: Any, params: dict, agent: Optional[dict] = None) -> dict:
        _task_id, rec, error = self._find_task(req_id, params, agent)
        if error:
            return error
        # A forwarded task's truth is the owner's admission ledger: refresh it before answering, so a
        # poller sees SUBMITTED/WORKING/terminal without the plugin ever opening the served database.
        rec = self._refresh_forwarded_state(rec, agent) or rec
        return _ok(req_id, protocol.TaskStore.to_task(rec))

    def _rpc_tasks_list(self, req_id: Any, params: dict, agent: Optional[dict] = None) -> dict:
        offset = _to_int(params.get("pageToken") or 0, 0)
        page_size = _to_int(params.get("pageSize") or 50, 50)
        agent_slug, tenant = self._scope_for_agent(agent)
        recs, next_offset, total = self.tasks.list(
            context_id=str(params.get("contextId") or ""), state=str(params.get("status") or params.get("state") or ""),
            page_size=page_size, offset=max(0, offset), agent_slug=agent_slug, tenant=tenant, with_total=True)
        include_artifacts = bool(params.get("includeArtifacts", False))
        return _ok(req_id, {"tasks": [protocol.TaskStore.to_task(r, include_artifacts=include_artifacts) for r in recs],
                            "nextPageToken": str(next_offset) if next_offset else "",
                            "pageSize": max(1, min(page_size, 100)), "totalSize": total})

    def _rpc_tasks_cancel(self, req_id: Any, params: dict, agent: Optional[dict] = None) -> dict:
        task_id, rec, error = self._find_task(req_id, params, agent)
        if error:
            return error
        if rec["state"] in protocol.TERMINAL_STATES:
            return _err(req_id, protocol.ERR_TASK_NOT_CANCELABLE, f"task {task_id} already {rec['state']}")
        # An explicit cancel must be able to end a clarification: the barrier in complete() refuses to
        # re-settle an INPUT_REQUIRED task on an ordinary completion, and a cancel is not ordinary.
        self.tasks.complete(task_id, protocol.STATE_CANCELED, "", force_terminal=True)
        self._turns.reset(rec["context_id"])
        self._resolve_task(task_id, protocol.STATE_CANCELED, "")
        rec = self.tasks.get(task_id, *self._scope_for_agent(agent)) or rec
        return _ok(req_id, protocol.TaskStore.to_task(rec))

    def _register_inline_push(self, task_id: str, params: dict, agent: Optional[dict] = None) -> None:
        """v1.0: message/send can carry configuration.taskPushNotificationConfig."""
        cfg = (params.get("configuration") or {}).get("taskPushNotificationConfig") or {}
        url = (cfg.get("url") or (cfg.get("pushNotificationConfig") or {}).get("url") or "") if isinstance(cfg, dict) else ""
        if url:
            self.tasks.set_push_config(task_id, str(url), *self._scope_for_agent(agent))

    def _rpc_push_config_create(self, req_id: Any, params: dict, agent: Optional[dict] = None) -> dict:
        task_id = str(params.get("taskId") or "")
        url = str((params.get("pushNotificationConfig") or params.get("config") or {}).get("url") or "")
        if not task_id or not url:
            return _err(req_id, protocol.ERR_INVALID_PARAMS, "taskId and pushNotificationConfig.url required")
        stored = self.tasks.set_push_config(task_id, url, *self._scope_for_agent(agent))
        return _ok(req_id, stored) if stored is not None else _err(req_id, protocol.ERR_TASK_NOT_FOUND, f"task not found: {task_id}")

    def _push_config_op(self, req_id: Any, params: dict, agent: Optional[dict], op, render) -> dict:
        """Shared get/list/delete: ``op(task_id, config_id, slug, tenant)`` falsy => not found."""
        task_id = str(params.get("taskId") or "")
        if not task_id:
            return _err(req_id, protocol.ERR_INVALID_PARAMS, "taskId required")
        found = op(task_id, str(params.get("id") or params.get("configId") or ""), *self._scope_for_agent(agent))
        return _ok(req_id, render(found)) if found else _err(req_id, protocol.ERR_TASK_NOT_FOUND, f"push config not found for task: {task_id}")

    def _rpc_push_config_get(self, req_id: Any, params: dict, agent: Optional[dict] = None) -> dict:
        return self._push_config_op(req_id, params, agent, self.tasks.get_push_config, lambda cfg: cfg)

    def _rpc_push_config_list(self, req_id: Any, params: dict, agent: Optional[dict] = None) -> dict:
        # An empty list is a valid (non-error) result, hence the ``or [[]]`` sentinel through the shared op.
        return self._push_config_op(req_id, params, agent, lambda tid, _cid, *scope: self.tasks.list_push_configs(tid, *scope) or [[]],
                                    lambda found: {"configs": [c for c in found if c], "nextPageToken": ""})

    def _rpc_push_config_delete(self, req_id: Any, params: dict, agent: Optional[dict] = None) -> dict:
        return self._push_config_op(req_id, params, agent, self.tasks.delete_push_config, lambda _: {"deleted": True})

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

    async def on_processing_complete(self, event: MessageEvent, outcome: ProcessingOutcome) -> None:
        """Resolve the task future when processing ends without a reply send (failures,
        cancellations, empty runs, or a reply the gateway already streamed to the user) so the
        HTTP thread returns promptly."""
        task_id = str(getattr(event, "message_id", "") or "")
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
