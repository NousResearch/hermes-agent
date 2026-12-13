"""A2A protocol helpers — Agent Card, JSON-RPC framing, task store, conversation persistence.
Wire shape is A2A v1.0: SCREAMING_SNAKE_CASE states/roles; Parts and StreamResponse events are
discriminated by member presence (no ``kind``/``final``); SSE closure signals the terminal state.
Stdlib only. ``extract_text`` stays tolerant of v0.3 peers."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from collections import OrderedDict, defaultdict, deque
from concurrent.futures import Future
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Any, Optional

from gateway.platforms._shared import coerce_port as _coerce_int
from hermes_constants import get_hermes_home

PROTOCOL_VERSION = "1.0"

# A2A v1.0 task lifecycle states + message roles.
STATE_SUBMITTED, STATE_WORKING, STATE_INPUT_REQUIRED = "TASK_STATE_SUBMITTED", "TASK_STATE_WORKING", "TASK_STATE_INPUT_REQUIRED"
STATE_COMPLETED, STATE_FAILED = "TASK_STATE_COMPLETED", "TASK_STATE_FAILED"
STATE_CANCELED, STATE_REJECTED = "TASK_STATE_CANCELED", "TASK_STATE_REJECTED"
TERMINAL_STATES = frozenset({STATE_COMPLETED, STATE_FAILED, STATE_CANCELED, STATE_REJECTED})
ROLE_USER, ROLE_AGENT = "ROLE_USER", "ROLE_AGENT"

# A reply starting with this marker is a clarification request -> TASK_STATE_INPUT_REQUIRED (marker stripped).
INPUT_REQUIRED_MARKER = "[INPUT_REQUIRED]"

# JSON-RPC / A2A error codes. -32001..-32003 are A2A spec-defined; custom errors
# live at -32050..-32059 (implementation-defined space, clear of the A2A block).
ERR_PARSE, ERR_INVALID_PARAMS, ERR_METHOD_NOT_FOUND = -32700, -32602, -32601
ERR_TASK_NOT_FOUND, ERR_TASK_NOT_CANCELABLE = -32001, -32002  # A2A spec: TaskNotFoundError / TaskNotCancelableError
# A dead delegation session reports with the same wire code as a missing task (the frozen
# delegation-session contract pins -32001); the message distinguishes them.
ERR_CONTEXT_NOT_FOUND = ERR_TASK_NOT_FOUND
ERR_UNAUTHORIZED, ERR_RATE_LIMITED, ERR_UNTRUSTED_PEER = -32050, -32051, -32052

# Anti-loop: max inbound turns per context. A2A_MAX_PINGPONG_TURNS env, capped at 20.
_DEFAULT_MAX_PINGPONG, _HARD_MAX_PINGPONG = 5, 20
_RATE_LIMIT_DEFAULT, _RATE_WINDOW = 60, 60.0  # requests per minute, window seconds


def _env_int(name: str, default: int) -> int:
    return _coerce_int(os.getenv(name, default), default)


def max_pingpong_turns() -> int:
    v = _env_int("A2A_MAX_PINGPONG_TURNS", _DEFAULT_MAX_PINGPONG)
    return max(1, min(v, _HARD_MAX_PINGPONG))


def now_iso() -> str:
    """ISO 8601 UTC timestamp with millisecond precision (A2A v1.0)."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def build_agent_card(*, name: str, url: str, description: str, skills: Optional[list[dict]] = None,
                     streaming: bool = False, push_notifications: bool = False, auth_required: bool = False,
                     tenant: str = "") -> dict:
    """A2A v1.0 Agent Card. ``tenant`` is the optional multi-tenancy routing key on
    AgentInterface; when present, clients MUST echo it in request params."""
    iface: dict[str, Any] = {"url": url, "protocolBinding": "JSONRPC", "protocolVersion": PROTOCOL_VERSION, **({"tenant": tenant} if tenant else {})}
    card: dict[str, Any] = {
        "name": name,
        "description": description,
        "url": url,  # convenience for pre-1.0 clients; canonical is supportedInterfaces
        "version": "1.0.0",
        "provider": {"organization": os.getenv("A2A_PROVIDER_ORG", "Hermes Agent"), "url": os.getenv("A2A_PROVIDER_URL", "") or url},
        "supportedInterfaces": [iface],
        "capabilities": {"streaming": streaming, "pushNotifications": push_notifications,
                         "stateTransitionHistory": False, "extendedAgentCard": False},
        "defaultInputModes": ["text/plain"], "defaultOutputModes": ["text/plain"], "skills": skills or [],
    }
    if auth_required:
        card["securitySchemes"] = {"bearer": {"type": "http", "scheme": "bearer"}}
        card["security"] = [{"bearer": []}]
    return card


def skills_from_toolsets(toolsets: list[str] | dict[str, list[str]] | None) -> list[dict]:
    """A2A skill descriptors from toolset names or a toolset -> tool-names mapping (tool names
    become tags, max 10)."""
    if not isinstance(toolsets, dict):
        toolsets = {ts: [] for ts in set(toolsets or [])}
    skills = [{"id": f"toolset.{name}", "name": name, "description": f"Hermes '{name}' capabilities",
               "tags": [name] + [str(t) for t in (toolsets[name] or [])][:10]} for name in sorted(toolsets)]
    return skills or [{"id": "general", "name": "general", "description": "General-purpose conversational agent", "tags": ["general"]}]


def jsonrpc_result(req_id: Any, result: Any) -> dict:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def jsonrpc_error(req_id: Any, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def send_message_response(payload: dict) -> dict:
    """v1.0 SendMessageResponse oneof: exactly one of ``task`` / ``message``."""
    if isinstance(payload, dict) and payload.get("status") and payload.get("id"):
        return {"task": payload}
    return {"message": payload}


def unwrap_send_message_response(result: Any) -> Any:
    """Task/Message inside a v1.0 response; legacy bare payloads pass through."""
    if isinstance(result, dict):
        if isinstance(result.get("task"), dict):
            return result["task"]
        if isinstance(result.get("message"), dict):
            return result["message"]
    return result


def stream_task(task: dict) -> dict:
    """v1.0 StreamResponse with a task member."""
    return {"task": task}


def new_task_id() -> str:
    return "task-" + uuid.uuid4().hex[:16]


def new_context_id() -> str:
    return "ctx-" + uuid.uuid4().hex[:16]


def message_context_id(scope: str, message_id: str) -> str:
    """The context a first message without a ``contextId`` opens. Named by the message, so a retry
    of that send after a timeout reopens the same context instead of a fresh one."""
    return "ctx-" + hashlib.sha256(f"{scope}\0{message_id}".encode()).hexdigest()[:16]


def text_part(text: str) -> dict:
    """v1.0 text Part (member-presence discriminated, no ``kind``)."""
    return {"text": text, "mediaType": "text/plain"}


def text_message(role: str, text: str, context_id: str = "") -> dict:
    """A2A v1.0 Message with a single text Part."""
    msg: dict[str, Any] = {"role": role, "parts": [text_part(text)], "messageId": uuid.uuid4().hex}
    if context_id:
        msg["contextId"] = context_id
    return msg


def _file_note(fname: str, body: str, mtype: str) -> str:
    label = f"[file: {fname}]" if fname else "[file]"
    return f"{label} {body}" + (f" ({mtype})" if mtype else "")


def _json_or_str(data: Any) -> str:
    try:
        return json.dumps(data, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(data)


def extract_text(message_or_params: dict) -> str:
    """Concatenated text from an A2A Message / Task-result / params payload. v1.0, v0.3
    (``kind``) and pre-0.3 (``type``) Parts all carry ``text``; file Parts render as
    URL/filename (raw base64 noted, not decoded); data Parts render their JSON."""
    msg = message_or_params.get("message", message_or_params)
    chunks = []
    for part in msg.get("parts", []) if isinstance(msg, dict) else []:
        if not isinstance(part, dict):
            continue
        if isinstance(txt := part.get("text"), str):
            chunks.append(txt)
        elif isinstance(url := part.get("url"), str) and url:
            chunks.append(_file_note(part.get("filename") or part.get("name") or "", url,
                                     part.get("mediaType") or part.get("mimeType") or ""))
        elif isinstance(v03 := part.get("file"), dict) and isinstance(v03.get("fileWithUri"), str):
            chunks.append(_file_note(v03.get("name") or "", v03["fileWithUri"], v03.get("mimeType") or ""))
        elif isinstance(part.get("raw"), str):
            chunks.append(_file_note(part.get("filename") or "", f"{len(part['raw'])} bytes base64-encoded",
                                     part.get("mediaType") or ""))
        elif (data := part.get("data")) is not None:
            chunks.append(f"[data ({part.get('mediaType') or 'application/json'})]\n{_json_or_str(data)}")
    return "\n".join(chunks).strip()


def extract_message_id(params: dict) -> str:
    """v1.0 puts messageId inside the Message; a peer retrying a send repeats it."""
    msg = params.get("message") or {}
    return str(msg.get("messageId") or "") if isinstance(msg, dict) else ""


def extract_context_id(params: dict) -> str:
    """v1.0 puts contextId inside the Message; tolerate legacy top-level."""
    msg = params.get("message") or {}
    return (str(msg.get("contextId") or "") if isinstance(msg, dict) else "") or str(params.get("contextId") or "")


def extract_hermes_meta(params: dict) -> dict:
    """``message.metadata.hermes`` — the delegation-session envelope.

    Returns ``{"mode"?: str, "requestId"?: str}`` (requestId truncated to 128 chars, mode
    lowercased). A peer that flattened the envelope into ``metadata`` is tolerated; anything
    else yields ``{}`` so the session keeps its own defaults.
    """
    msg = params.get("message") or {}
    meta = msg.get("metadata") if isinstance(msg, dict) else None
    if not isinstance(meta, dict):
        return {}
    hermes = meta.get("hermes")
    if not isinstance(hermes, dict):
        if not any(k in meta for k in ("mode", "requestId", "request_id")):
            return {}
        hermes = meta
    out: dict[str, str] = {}
    if mode := str(hermes.get("mode") or "").strip().lower():
        out["mode"] = mode
    if rid := str(hermes.get("requestId") or hermes.get("request_id") or "").strip():
        out["requestId"] = rid[:128]
    return out


def with_session_meta(task: dict, hermes: dict) -> dict:
    """Attach the session envelope to a Task. `metadata` is our extension field: the v1.0 Task
    proto has no place for it, so strict parsers ignore it rather than reject the response."""
    if hermes:
        task["metadata"] = {"hermes": dict(hermes)}
    return task


def build_task(task_id: str, context_id: str, state: str, agent_text: str = "", *, created_at: str = "") -> dict:
    """A2A v1.0 Task. ``created_at`` is accepted but NOT serialized: the v1.0 Task proto has no
    createdAt and strict ProtoJSON parsers (a2a-sdk) reject unknown fields."""
    task: dict[str, Any] = {"id": task_id, "contextId": context_id, "status": {"state": state, "timestamp": now_iso()}}
    if agent_text:
        task["status"]["message"] = text_message(ROLE_AGENT, agent_text, context_id)
        if state == STATE_COMPLETED:
            task["artifacts"] = [{"artifactId": uuid.uuid4().hex, "parts": [text_part(agent_text)]}]
    return task


def status_update(task_id: str, context_id: str, state: str, text: str = "") -> dict:
    """v1.0 StreamResponse with a statusUpdate member."""
    status: dict[str, Any] = {"state": state, "timestamp": now_iso()}
    if text:
        status["message"] = text_message(ROLE_AGENT, text, context_id)
    return {"statusUpdate": {"taskId": task_id, "contextId": context_id, "status": status}}


def artifact_update(task_id: str, context_id: str, text: str) -> dict:
    """v1.0 StreamResponse with an artifactUpdate member."""
    artifact = {"artifactId": uuid.uuid4().hex, "parts": [text_part(text)]}
    return {"artifactUpdate": {"taskId": task_id, "contextId": context_id, "artifact": artifact}}


def sse_data(payload: dict, req_id: Any = None) -> str:
    """One StreamResponse as an SSE data frame. §9.4 requires a full JSON-RPC envelope (a2a-sdk
    breaks on bare StreamResponses); ``req_id=None`` is the legacy no-envelope fallback."""
    envelope = jsonrpc_result(req_id, payload) if req_id is not None else payload
    return f"data: {json.dumps(envelope, ensure_ascii=False)}\n\n"


def sse_done() -> str:
    """Stream-closure marker as an SSE *comment* — ``data: {}`` would make JSON-RPC clients parse."""
    return ": done\n\n"


class TurnTracker:
    """Counts inbound turns per context_id; beyond max_pingpong_turns() the adapter rejects."""

    _TTL = 3600  # prune contexts idle longer than 1 hour

    def __init__(self) -> None:
        self._turns: dict[str, tuple[int, float]] = {}  # context_id -> (count, last_seen)
        self._lock = threading.Lock()

    def track(self, context_id: str) -> int:
        """Increment and return the turn count; prunes stale contexts."""
        with self._lock:
            now = time.time()
            self._turns = {cid: v for cid, v in self._turns.items() if now - v[1] <= self._TTL}
            count = self._turns.get(context_id, (0, now))[0] + 1
            self._turns[context_id] = (count, now)
            return count

    def reset(self, context_id: str) -> None:
        with self._lock:
            self._turns.pop(context_id, None)


class RateLimiter:
    """Sliding-window request limiter, one bucket per authenticated identity."""

    def __init__(self) -> None:
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, identity: str) -> bool:
        with self._lock:
            limit = max(1, _env_int("A2A_RATE_LIMIT", _RATE_LIMIT_DEFAULT))
            now = time.time()
            bucket = self._buckets[identity]
            while bucket and now - bucket[0] > _RATE_WINDOW:
                bucket.popleft()
            if len(bucket) >= limit:
                return False
            bucket.append(now)
            return True


class Metrics:
    """Counters for A2A operations (module singleton ``metrics`` shared by the inbound adapter
    and outbound tools; not persisted)."""

    _COUNTERS = ("inbound_total", "outbound_total", "streams_started", "push_sent", "push_failed",
                 "tasks_completed", "tasks_failed", "anti_loop_triggers", "rate_limit_triggers",
                 "a2a_sessions_expired_total", "a2a_sessions_purged_total",
                 "a2a_sessions_orphaned_total",
                 # ADR-002 (grants + memory): counted per peer here, detailed in ``per_peer``.
                 "a2a_grants_denied_total", "a2a_memory_searches_total",
                 "a2a_memory_search_errors_total", "a2a_memory_search_truncated_total")

    #: Per-peer detail is JSON-only: peer names are not a fixed set, so a ``peer`` label would make
    #: the Prometheus cardinality unbounded. Bounded to the 64 least-recently-evicted identities.
    _PER_PEER_KEYS = ("searches", "hits", "denied", "errors")
    _PER_PEER_MAX = 64

    def __init__(self) -> None:
        for name in self._COUNTERS:
            setattr(self, name, 0)
        self._start_time = time.time()
        self._latencies: deque[float] = deque(maxlen=100)  # last 100 completed inbound tasks
        # Session gauges, published by the adapter's reaper (see sessions.SessionManager).
        self.sessions_active = {"ephemeral": 0, "continual": 0}
        self.sessions_idle = 0
        # Background-pool gauges/counter, published by the adapter (bounded forward workers).
        self.forwards_active = 0
        self.forwards_queued = 0
        self.forwards_rejected = 0
        # JSON-only per-peer detail (ADR-002): {identity: {searches, hits, denied, errors}}, bounded
        # and least-recently-seen evicted. Never a Prometheus label.
        self.per_peer: OrderedDict[str, dict[str, int]] = OrderedDict()
        self._per_peer_lock = threading.Lock()

    def per_peer_incr(self, identity: str, key: str, n: int = 1) -> None:
        """Bump one per-peer field for *identity* (bounded, least-recently-seen evicted).

        The identity is the authenticated peer, which for a shared ``A2A_BEARER_TOKEN`` is an
        address — so this map is detail for an operator reading ``/metrics`` as JSON, and the
        aggregate ``a2a_*_total`` counters are what a scrape graphs.
        """
        name = (str(identity or "").strip() or "-")[:200]
        with self._per_peer_lock:
            row = self.per_peer.pop(name, None)  # pop + re-insert keeps the map in MRU order
            row = dict.fromkeys(self._PER_PEER_KEYS, 0) if row is None else row
            row[key] = int(row.get(key, 0)) + int(n)
            self.per_peer[name] = row
            while len(self.per_peer) > self._PER_PEER_MAX:
                self.per_peer.popitem(last=False)

    def per_peer_snapshot(self) -> dict[str, dict[str, int]]:
        with self._per_peer_lock:
            return {name: dict(row) for name, row in self.per_peer.items()}

    def record_latency(self, seconds: float) -> None:
        self._latencies.append(seconds)

    def avg_latency(self) -> float:
        return sum(self._latencies) / len(self._latencies) if self._latencies else 0.0

    def snapshot(self) -> dict[str, Any]:
        return {"uptime_seconds": round(time.time() - self._start_time, 1), **{n: getattr(self, n) for n in self._COUNTERS},
                "avg_latency_ms": round(self.avg_latency() * 1000, 1),
                "a2a_sessions_active_ephemeral": self.sessions_active.get("ephemeral", 0),
                "a2a_sessions_active_continual": self.sessions_active.get("continual", 0),
                "a2a_sessions_idle": self.sessions_idle,
                "a2a_forwards_active": self.forwards_active,
                "a2a_forwards_queued": self.forwards_queued,
                "a2a_forwards_rejected": self.forwards_rejected,
                # JSON-only detail (ADR-002): a mapping, so ``prometheus_exposition`` skips it.
                "per_peer": self.per_peer_snapshot()}


metrics = Metrics()


#: ``HELP`` text for the exposition. Keys are snapshot names; a name not listed here still
#: gets a line, with a generic sentence, so adding a counter to ``Metrics._COUNTERS`` does not
#: silently vanish from the scrape.
_METRIC_HELP = {
    "uptime_seconds": "Seconds since this process created the A2A metrics object.",
    "inbound_total": "Inbound A2A JSON-RPC requests handled.",
    "outbound_total": "Outbound A2A requests this gateway sent to peers.",
    "streams_started": "message/stream SSE responses started.",
    "push_sent": "Push-notification deliveries that succeeded.",
    "push_failed": "Push-notification deliveries that failed.",
    "tasks_completed": "Inbound A2A tasks that reached TASK_STATE_COMPLETED.",
    "tasks_failed": "Inbound A2A tasks that reached TASK_STATE_FAILED.",
    "anti_loop_triggers": "Inbound turns refused by the per-context ping-pong cap.",
    "rate_limit_triggers": "Requests refused by the per-peer A2A_RATE_LIMIT bucket.",
    "a2a_sessions_expired_total": "Delegation sessions that expired by TTL.",
    "a2a_sessions_purged_total": "Delegation session rows purged by the reaper.",
    "a2a_sessions_orphaned_total": "Delegation sessions whose owning turn vanished.",
    "avg_latency_ms": "Mean latency of the last 100 inbound tasks, milliseconds.",
    "a2a_sessions_active_ephemeral": "Open ephemeral delegation sessions.",
    "a2a_sessions_active_continual": "Open continual delegation sessions.",
    "a2a_sessions_idle": "Open delegation sessions with no turn in flight.",
    "a2a_grants_denied_total": "Requests that resolved to a route the peer identity is not granted.",
    "a2a_memory_searches_total": "hermes.memory.search calls served.",
    "a2a_memory_search_errors_total": "Memory-search backend timeouts/errors folded into a shorter result.",
    "a2a_memory_search_truncated_total": "Memory searches whose result hit a cap.",
    "per_peer": "JSON-only per-identity detail (searches, hits, denied, errors); not a metric.",
}


def _exposition_value(value: Any) -> str:
    """One sample value: ints verbatim, floats without a locale/exponent surprise, bools 0/1."""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    try:
        return f"{float(value):g}"
    except (TypeError, ValueError):
        return "0"


def prometheus_exposition(snapshot: dict[str, Any], prefix: str = "a2a_") -> str:
    """Render a ``Metrics.snapshot()`` as Prometheus/OpenMetrics text exposition.

    The JSON snapshot stays the source of truth (operators read it, and ``a2a_list`` embeds
    it), but a scraper cannot parse JSON: Prometheus' ``/metrics`` format is line-oriented
    text. This is the same numbers in that format, so ``GET /metrics`` can serve both — see
    ``adapter._wants_text_exposition`` for the content negotiation.

    The type comes from ``Metrics._COUNTERS`` (not from the name), because only some of them
    carry a ``_total`` suffix: ``tasks_failed`` and ``streams_started`` are counters too, and
    publishing them as gauges would make every ``rate()``/``increase()`` rule lie. The name is
    ``a2a_`` + the snapshot key, except keys that already carry the prefix, so
    ``inbound_total`` becomes ``a2a_inbound_total`` and ``a2a_sessions_idle`` stays as it is.

    Non-scalar snapshot values are skipped: ``per_peer`` is a per-identity map (JSON-only detail,
    with unbounded cardinality if it were labelled), and a text line cannot carry it.
    """
    lines: list[str] = []
    for key, value in snapshot.items():
        if isinstance(value, (dict, list, tuple, set, frozenset)):
            continue
        name = key if key.startswith(prefix) else prefix + key
        kind = "counter" if (key in Metrics._COUNTERS or key.endswith("_total")) else "gauge"
        lines.append(f"# HELP {name} {_METRIC_HELP.get(key, 'A2A adapter metric.')}")
        lines.append(f"# TYPE {name} {kind}")
        lines.append(f"{name} {_exposition_value(value)}")
    return "\n".join(lines) + "\n"


class TaskStore:
    """In-memory A2A tasks, kept after completion for tasks/get. Records carry agent slug +
    tenant; readers pass a scope and get not-found outside it (spec authz rule)."""

    _MAX_TERMINAL = 500

    def __init__(self) -> None:
        self._tasks: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._watchers: dict[str, list[Future]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _in_scope(rec: dict, agent_slug: str = "", tenant: str = "", peer: str = "") -> bool:
        """Is this record visible to (agent route, tenant, peer)?

        ``peer`` matters for the task-scoped RPCs: a task id is not a capability, so one peer must
        never read, list, or delete a callback registered on another peer's task.
        """
        return not ((agent_slug and rec.get("agent_slug", "") != agent_slug)
                    or (tenant and rec.get("tenant", "") != tenant)
                    or (peer and rec.get("peer", "") != peer))

    def _scoped(self, task_id: str, agent_slug: str = "", tenant: str = "", peer: str = "") -> Optional[dict]:
        """Live record if visible in scope. Caller holds the lock."""
        rec = self._tasks.get(task_id)
        return rec if rec and self._in_scope(rec, agent_slug, tenant, peer) else None

    def _push_rec(self, task_id: str, config_id: str = "", agent_slug: str = "", tenant: str = "",
                  peer: str = "") -> Optional[dict]:
        """Scoped record that has a push config (matching ``config_id`` if given). Caller holds the lock."""
        rec = self._scoped(task_id, agent_slug, tenant, peer)
        if rec and rec.get("push_url") and (not config_id or rec.get("push_config_id") == config_id):
            return rec
        return None

    @staticmethod
    def _push_config_view(rec: dict) -> dict:
        return {"configId": rec.get("push_config_id") or "", "taskId": rec["task_id"],
                "createdAt": rec.get("created_iso", ""), "pushNotificationConfig": {"url": rec.get("push_url") or ""}}

    def create(self, task_id: str, context_id: str, peer: str, agent_slug: str = "", tenant: str = "",
               input_id: str = "") -> dict:
        """``input_id``: the owner admission a forwarded task was sent as (empty for local tasks)."""
        rec = {"task_id": task_id, "context_id": context_id, "peer": peer, "agent_slug": agent_slug or "", "tenant": tenant or "",
               "input_id": input_id, "state": STATE_SUBMITTED, "reply": "", "created_at": time.time(), "created_iso": now_iso(), "push_url": "", "push_config_id": ""}
        with self._lock:
            self._tasks[task_id] = rec
        return dict(rec)

    def set_state(self, task_id: str, state: str) -> None:
        with self._lock:
            if (rec := self._tasks.get(task_id)) and rec["state"] not in TERMINAL_STATES:
                rec["state"] = state

    def set_push_config(self, task_id: str, url: str, agent_slug: str = "", tenant: str = "",
                        peer: str = "") -> Optional[dict]:
        """Attach a push notification config; returns the stored config or None.

        Peer-scoped: registering a callback on another peer's task would hand that peer's reply to
        whoever guessed a task id, so a mismatch is indistinguishable from an unknown task.
        """
        with self._lock:
            if not (rec := self._scoped(task_id, agent_slug, tenant, peer)):
                return None
            rec["push_url"], rec["push_config_id"] = url, "cfg-" + uuid.uuid4().hex[:12]
            return self._push_config_view(rec)

    def get_push_config(self, task_id: str, config_id: str = "", agent_slug: str = "", tenant: str = "",
                        peer: str = "") -> Optional[dict]:
        with self._lock:
            rec = self._push_rec(task_id, config_id, agent_slug, tenant, peer)
            return self._push_config_view(rec) if rec else None

    def list_push_configs(self, task_id: str, agent_slug: str = "", tenant: str = "",
                          peer: str = "") -> list[dict]:
        cfg = self.get_push_config(task_id, "", agent_slug, tenant, peer)
        return [cfg] if cfg else []

    def delete_push_config(self, task_id: str, config_id: str = "", agent_slug: str = "", tenant: str = "",
                           peer: str = "") -> bool:
        with self._lock:
            rec = self._push_rec(task_id, config_id, agent_slug, tenant, peer)
            if rec:
                rec["push_url"] = rec["push_config_id"] = ""
            return rec is not None

    def pop_push_url(self, task_id: str) -> str:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec:
                url, rec["push_url"] = rec["push_url"], ""
            return url if rec else ""

    def get(self, task_id: str, agent_slug: str = "", tenant: str = "", peer: str = "") -> Optional[dict]:
        with self._lock:
            return dict(rec) if (rec := self._scoped(task_id, agent_slug, tenant, peer)) else None

    def complete(self, task_id: str, state: str, reply: str = "") -> Optional[dict]:
        """Transition a task to a terminal state. Idempotent."""
        with self._lock:
            rec = self._tasks.get(task_id)
            if not rec or rec["state"] in TERMINAL_STATES:
                return None
            rec.update(state=state, reply=reply, completed_at=time.time())
            watchers = self._watchers.pop(task_id, [])
            self._trim_locked()
            out = dict(rec)
        for fut in watchers:
            if not fut.done():
                fut.set_result((state, reply))
        return out

    def watch(self, task_id: str, agent_slug: str = "", tenant: str = "") -> Optional[Future]:
        with self._lock:
            if not (rec := self._scoped(task_id, agent_slug, tenant)):
                return None
            fut: Future = Future()
            if rec["state"] in TERMINAL_STATES:
                fut.set_result((rec["state"], rec.get("reply", "")))
            else:
                self._watchers.setdefault(task_id, []).append(fut)
            return fut

    def list(self, context_id: str = "", state: str = "", page_size: int = 50, offset: int = 0,
             agent_slug: str = "", tenant: str = "", peer: str = "", with_total: bool = False):
        """Filtered task page (newest first) as ``(records, next_offset)``, or
        ``(records, next_offset, total)`` with ``with_total`` (v1.0 ListTasks totalSize).

        Every filter — including the caller's peer — is applied before the slice and the total:
        filtering a page after paginating it yields a short (or empty) first page and a totalSize
        that describes somebody else's tasks.
        """
        page_size = max(1, min(int(page_size or 50), 100))
        with self._lock:
            recs = [dict(r) for r in reversed(self._tasks.values())
                    if self._in_scope(r, agent_slug, tenant)
                    and (not peer or r.get("peer") == peer)
                    and (not context_id or r["context_id"] == context_id) and (not state or r["state"] == state)]
        total = len(recs)
        page = recs[offset:offset + page_size]
        next_offset = offset + page_size if offset + page_size < total else 0
        return (page, next_offset, total) if with_total else (page, next_offset)

    def fail_orphans(self, timeout_seconds: float = 300, *, exclude: set[str] | None = None) -> list[str]:
        """Fail tasks nobody is producing a reply for — except the ones nobody *owes* a reply.

        ``TASK_STATE_INPUT_REQUIRED`` waits on the peer, not on us: it stays open until the peer
        answers or until its session expires (which cancels it through the session path).
        """
        excluded = exclude or set()
        with self._lock:
            stale = [tid for tid, rec in self._tasks.items()
                     if tid not in excluded and rec["state"] not in TERMINAL_STATES
                     and rec["state"] != STATE_INPUT_REQUIRED
                     and time.time() - rec["created_at"] > timeout_seconds]
        return [tid for tid in stale if self.complete(tid, STATE_FAILED, "[task orphaned — no reply produced]")]

    def _trim_locked(self) -> None:
        terminal = [tid for tid, rec in self._tasks.items() if rec["state"] in TERMINAL_STATES]
        for tid in terminal[:max(0, len(terminal) - self._MAX_TERMINAL)]:
            self._tasks.pop(tid, None)

    @staticmethod
    def to_task(rec: dict, include_artifacts: bool = True) -> dict:
        """Render a stored record as an A2A v1.0 Task."""
        task = build_task(rec["task_id"], rec["context_id"], rec["state"], rec.get("reply", ""),
                          created_at=rec.get("created_iso", ""))
        if not include_artifacts:
            task.pop("artifacts", None)
        return task


def _safe_key(value: str, limit: int = 40) -> str:
    """Readable filename segment; the digest alongside it carries the real identity."""
    return "".join(c for c in str(value or "") if c.isalnum() or c in "-_")[:limit] or "-"


def _conv_stem(context_id: str, peer: str = "", agent: str = "") -> str:
    """Transcript file stem, namespaced per (peer, agent, contextId).

    The readable part alone is lossy — ``a.b`` and ``ab`` sanitize to the same slug — so a short
    digest of the exact identity disambiguates it, and two peers picking the same contextId no
    longer share one transcript. With no peer/agent the pre-namespacing name is kept so
    ``a2a_history`` still reads history written by an older build.
    """
    raw = str(context_id or "default")
    if not (peer or agent):
        return "".join(c for c in raw if c.isalnum() or c in "-_") or "default"
    digest = hashlib.sha256("\0".join((peer, agent, raw)).encode()).hexdigest()[:12]
    return f"{_safe_key(peer)}.{_safe_key(agent)}.{_safe_key(raw)}.{digest}"


def _conv_path(context_id: str, peer: str = "", agent: str = "") -> Path:
    return get_hermes_home() / "a2a_conversations" / f"{_conv_stem(context_id, peer, agent)}.jsonl"


def persist_message(context_id: str, role: str, text: str, task_id: str = "", input_id: str = "",
                    peer: str = "", agent: str = "") -> None:
    """Append one message to the (peer, agent)-scoped conversation log. Never raises.

    Each entry carries the context id and its owner as well as the text: the scoped file *name* is
    lossy (``_safe_key`` truncates), so recall and listing read the identity back off the entry
    rather than reverse-engineering it from the stem.
    """
    try:
        path = _conv_path(context_id, peer, agent)
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"ts": time.time(), "role": role, "text": text, "task_id": task_id,
                 "context_id": str(context_id or ""), "peer": str(peer or ""), "agent": str(agent or ""),
                 **({"input_id": input_id} if input_id else {})}
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def drop_conversation(context_id: str, peer: str = "", agent: str = "") -> bool:
    """Delete one owner's transcript. True if a file went.

    A scoped purge never touches the shared pre-namespacing file: another peer may own turns in it
    (it holds every peer's turns from before ADR-001), so only an ownerless purge removes it.
    """
    paths = [_conv_path(context_id, peer, agent)]
    if not (peer or agent):
        paths.append(_conv_path(context_id))
    removed = False
    for path in paths:
        try:
            path.unlink()
            removed = True
        except OSError:
            continue
    return removed


def logged_input(context_id: str, input_id: str, peer: str = "", agent: str = "") -> bool:
    """True when the context's durable log already holds the forwarded input ``input_id``."""
    # limit=0 slices out[-0:], i.e. every entry.
    return any(entry.get("input_id") == input_id
               for entry in load_conversation(context_id, limit=0, peer=peer, agent=agent))


def _registered_handle(context_id: str) -> bool:
    """True when an ADR-001 session owns this handle (so it owns a namespaced transcript).

    Imported lazily: ``sessions`` imports this module, and the lookup must stay optional — a
    missing or unreadable registry is treated as "no owner", which keeps pre-ADR history readable.
    """
    try:
        from . import sessions
        return sessions.handle_is_registered(context_id)
    except Exception:
        return False


def load_conversation(context_id: str, limit: int = 50, peer: str = "", agent: str = "") -> list[dict]:
    """Last *limit* messages for a context (empty list if none / unreadable).

    A scoped read falls back to the pre-namespacing file only when the registry has no owner row
    for the handle — i.e. a genuine pre-ADR-001 conversation whose turns nobody can attribute. A
    registered handle with no file of its own has no turns *of its own* to show, and reading the
    shared file there would hand one peer the other peer's history.
    """
    try:
        lines = _conv_path(context_id, peer, agent).read_text(encoding="utf-8-sig").splitlines()
    except Exception:
        if (peer or agent) and _registered_handle(context_id):
            return []
        try:
            lines = _conv_path(context_id).read_text(encoding="utf-8-sig").splitlines()
        except Exception:
            return []
    out: list[dict] = []
    for line in lines:
        if line.strip():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(entry, dict):
                out.append(entry)
    return out[-limit:]


def conversation_index() -> list[dict]:
    """Every persisted transcript with the context id it belongs to.

    ``{context_id, peer, agent, path, legacy}`` per file. The identity comes from the first entry
    (written since ADR-001) or from the registry that owns the scoped path; a file that predates
    both is reported by its sanitized stem, marked ``legacy``. Never the stem alone: it is lossy.
    """
    directory = get_hermes_home() / "a2a_conversations"
    try:
        files = sorted(directory.glob("*.jsonl"))
    except OSError:
        return []
    by_path: dict[str, dict] = {}
    try:
        from . import sessions
        by_path = {str(_conv_path(r["handle"], r["peer"], r["agent"])): r
                   for r in sessions.live_session_rows()}
    except Exception:
        by_path = {}
    out: list[dict] = []
    for path in files:
        owner = by_path.get(str(path)) or {}
        context_id, peer, agent, legacy = "", "", "", False
        try:
            first = path.open("r", encoding="utf-8-sig").readline()
            entry = json.loads(first) if first.strip() else {}
        except Exception:
            entry = {}
        if isinstance(entry, dict):
            context_id = str(entry.get("context_id") or "")
            peer, agent = str(entry.get("peer") or ""), str(entry.get("agent") or "")
        if not context_id and owner:
            context_id, peer, agent = str(owner.get("handle") or ""), str(owner.get("peer") or ""), ""
        if not context_id:
            context_id, legacy = path.stem, True
        out.append({"context_id": context_id, "peer": peer, "agent": agent,
                    "path": path, "legacy": legacy})
    return out


def list_conversations() -> list[str]:
    """Context-ids that have persisted conversations."""
    return sorted({entry["context_id"] for entry in conversation_index()})
