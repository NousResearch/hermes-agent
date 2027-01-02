"""A2A protocol helpers — Agent Card, JSON-RPC framing, task store, conversation persistence.
Wire shape is A2A v1.0: SCREAMING_SNAKE_CASE states/roles; Parts and StreamResponse events are
discriminated by member presence (no ``kind``/``final``); SSE closure signals the terminal state.
Stdlib only. ``extract_text`` stays tolerant of v0.3 peers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
import uuid
from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Any, NamedTuple, Optional

from gateway.platforms._shared import coerce_port as _coerce_int
from hermes_constants import get_hermes_home, mkdir_under_hermes_home

PROTOCOL_VERSION = "1.0"

# A2A v1.0 task lifecycle states + message roles.
STATE_SUBMITTED, STATE_WORKING, STATE_INPUT_REQUIRED = "TASK_STATE_SUBMITTED", "TASK_STATE_WORKING", "TASK_STATE_INPUT_REQUIRED"
STATE_COMPLETED, STATE_FAILED = "TASK_STATE_COMPLETED", "TASK_STATE_FAILED"
STATE_CANCELED, STATE_REJECTED = "TASK_STATE_CANCELED", "TASK_STATE_REJECTED"
TERMINAL_STATES = frozenset({STATE_COMPLETED, STATE_FAILED, STATE_CANCELED, STATE_REJECTED})
INTERRUPTED_STATES = frozenset({STATE_INPUT_REQUIRED, "TASK_STATE_AUTH_REQUIRED"})
OBSERVABLE_OUTCOMES = TERMINAL_STATES | INTERRUPTED_STATES
ROLE_USER, ROLE_AGENT = "ROLE_USER", "ROLE_AGENT"

# A reply starting with this marker is a clarification request -> TASK_STATE_INPUT_REQUIRED (marker stripped).
INPUT_REQUIRED_MARKER = "[INPUT_REQUIRED]"

# JSON-RPC / A2A error codes. -32001..-32003 are A2A spec-defined; custom errors
# live at -32050..-32059 (implementation-defined space, clear of the A2A block).
ERR_PARSE, ERR_INVALID_PARAMS, ERR_METHOD_NOT_FOUND = -32700, -32602, -32601
ERR_TASK_NOT_FOUND, ERR_TASK_NOT_CANCELABLE = -32001, -32002  # A2A spec: TaskNotFoundError / TaskNotCancelableError
ERR_UNSUPPORTED_OPERATION = -32004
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


def build_task(task_id: str, context_id: str, state: str, agent_text: str = "", *, created_at: str = "") -> dict:
    """A2A v1.0 Task. ``created_at`` is accepted but NOT serialized: the v1.0 Task proto has no
    createdAt and strict ProtoJSON parsers (a2a-sdk) reject unknown fields."""
    status: dict[str, Any] = {"state": state, "timestamp": now_iso()}
    task: dict[str, Any] = {"id": task_id, "contextId": context_id, "status": status}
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

    def admit(self, context_id: str, limit: int, enqueue: Callable[[], None] | None = None) -> bool:
        with self._lock:
            now = time.time()
            count, last_seen = self._turns.get(context_id, (0, now))
            count = count if now - last_seen <= self._TTL else 0
            if count >= limit:
                return False
            if enqueue is not None:
                enqueue()
            self._turns[context_id] = (count + 1, now)
            return True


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

    inbound_total: int
    outbound_total: int
    streams_started: int
    push_sent: int
    push_failed: int
    tasks_completed: int
    tasks_failed: int
    anti_loop_triggers: int
    rate_limit_triggers: int

    _COUNTERS = ("inbound_total", "outbound_total", "streams_started", "push_sent", "push_failed",
                 "tasks_completed", "tasks_failed", "anti_loop_triggers", "rate_limit_triggers")

    def __init__(self) -> None:
        for name in self._COUNTERS:
            setattr(self, name, 0)
        self._start_time = time.time()
        self._latencies: deque[float] = deque(maxlen=100)  # last 100 completed inbound tasks

    def record_latency(self, seconds: float) -> None:
        self._latencies.append(seconds)

    def avg_latency(self) -> float:
        return sum(self._latencies) / len(self._latencies) if self._latencies else 0.0

    def snapshot(self) -> dict[str, Any]:
        return {"uptime_seconds": round(time.time() - self._start_time, 1), **{n: getattr(self, n) for n in self._COUNTERS},
                "avg_latency_ms": round(self.avg_latency() * 1000, 1)}


metrics = Metrics()


class AttemptOutcome(tuple[str, str]):
    """An attempt's outcome remains available after the task is evicted."""

    snapshot: dict[str, Any]

    def __new__(cls, snapshot: dict[str, Any]) -> AttemptOutcome:
        outcome = super().__new__(cls, (snapshot["state"], snapshot["reply"]))
        outcome.snapshot = dict(snapshot)
        return outcome


class AttemptWatcher(Future[AttemptOutcome]):
    def __init__(self) -> None:
        super().__init__()
        self.outcome: AttemptOutcome | None = None


class TaskScope(NamedTuple):
    agent_slug: str
    tenant: str
    owner: str


class UnfinishedQuotaExceeded(Exception):
    pass


class TaskStore:
    """In-memory A2A tasks, kept after completion for tasks/get. Records carry agent slug, tenant
    and owner (the creating client, ``A2ASecurityContext.owner_key``); readers pass a scope and get
    not-found outside it (spec 3.3.2/13.1: never reveal another client's task)."""

    _MAX_TERMINAL = 500
    _MAX_OWNER_TERMINAL = 100
    _MAX_UNFINISHED = 512
    _MAX_OWNER_UNFINISHED = 32
    _MAX_SUBSCRIPTIONS = 128
    _MAX_OWNER_SUBSCRIPTIONS = 16
    input_wait_timeout_seconds: float
    task_retention_seconds: float

    def __init__(self, *, input_wait_timeout_seconds=86400, task_retention_seconds=86400) -> None:
        for name, value in (("input_wait_timeout_seconds", input_wait_timeout_seconds),
                            ("task_retention_seconds", task_retention_seconds)):
            try:
                seconds = float(value)
            except (ValueError, TypeError):
                raise ValueError(f"A2A {name} must be positive finite seconds") from None
            if isinstance(value, bool) or not math.isfinite(seconds) or seconds <= 0:
                raise ValueError(f"A2A {name} must be positive finite seconds")
            setattr(self, name, seconds)
        self._tasks: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._watchers: dict[str, list[AttemptWatcher]] = {}
        self._continuations: dict[str, dict[str, tuple[dict[str, Any], AttemptWatcher]]] = {}
        self._admitting: dict[str, str] = {}
        self._subscriptions: Counter[str] = Counter()
        self._lock = threading.Lock()

    @staticmethod
    def _in_scope(rec: dict, scope: TaskScope) -> bool:
        return (rec["agent_slug"], rec["tenant"], rec["owner"]) == scope

    def _scoped(self, task_id: str, scope: TaskScope) -> Optional[dict]:
        """Live record if visible in scope. Caller holds the lock."""
        rec = self._lookup_locked(task_id)
        return rec if rec and self._in_scope(rec, scope) else None

    def _lookup_locked(self, task_id: str) -> Optional[dict]:
        rec = self._tasks.get(task_id)
        if rec and rec["state"] in TERMINAL_STATES and time.time() - rec["completed_at"] >= self.task_retention_seconds:
            self._evict_locked(task_id)
            return None
        return rec

    def _push_rec(self, task_id: str, config_id: str, scope: TaskScope) -> Optional[dict]:
        """Scoped record that has a push config (matching ``config_id`` if given). Caller holds the lock."""
        rec = self._scoped(task_id, scope)
        if rec and rec.get("push_url") and (not config_id or rec.get("push_config_id") == config_id):
            return rec
        return None

    @staticmethod
    def _push_config_view(rec: dict) -> dict:
        return {"configId": rec.get("push_config_id") or "", "taskId": rec["task_id"],
                "createdAt": rec.get("created_iso", ""), "pushNotificationConfig": {"url": rec.get("push_url") or ""}}

    def _has_unfinished_room_locked(self, owner: str) -> bool:
        owners = Counter(self._admitting.values())
        owners.update(rec["owner"] for rec in self._tasks.values() if rec["state"] not in TERMINAL_STATES)
        return (sum(owners.values()) < self._MAX_UNFINISHED
                and (not owner or owners[owner] < self._MAX_OWNER_UNFINISHED))

    @contextmanager
    def reserve_initial(self, task_id: str, owner: str) -> Iterator[bool]:
        """Hold capacity without exposing a task before its context ownership is checked."""
        with self._lock:
            allowed = self._has_unfinished_room_locked(owner)
            if allowed:
                self._admitting[task_id] = owner
        try:
            yield allowed
        finally:
            if allowed:
                with self._lock:
                    self._admitting.pop(task_id, None)


    def create(self, task_id: str, context_id: str, peer: str, agent_slug: str = "", tenant: str = "",
               input_id: str = "", *, owner: str = "", observer: AttemptWatcher | None = None,
               rejected: bool = False) -> dict:
        """``input_id``: the owner admission a forwarded task was sent as (empty for local tasks)."""
        rec = {"task_id": task_id, "context_id": context_id, "peer": peer, "agent_slug": agent_slug or "", "tenant": tenant or "",
               "owner": owner or "",
               "input_id": input_id, "attempt_id": task_id, "state": STATE_SUBMITTED, "reply": "", "created_at": time.time(), "created_iso": now_iso(), "status_iso": now_iso(), "push_url": "", "push_config_id": ""}
        with self._lock:
            if rejected:
                rec.update(state=STATE_REJECTED, completed_at=time.time())
            elif self._admitting.get(task_id) != rec["owner"] and not self._has_unfinished_room_locked(rec["owner"]):
                raise UnfinishedQuotaExceeded
            self._admitting.pop(task_id, None)
            if observer is not None and not rejected:
                self._watchers.setdefault(task_id, []).append(observer)
            self._tasks[task_id] = rec
            if rejected:
                self._trim_locked()
        return dict(rec)

    def set_state(self, task_id: str, state: str) -> None:
        with self._lock:
            if (rec := self._tasks.get(task_id)) and rec["state"] not in TERMINAL_STATES:
                rec["state"] = state
                rec["status_iso"] = now_iso()

    def resume(self, task_id: str, context_id: str | None, scope: TaskScope,
               reserve: Callable[[str, str], int | None], message_id: str = "", *, forwarded: bool = False):
        with self._lock:
            rec = self._scoped(task_id, scope)
            if rec is None:
                return None, None, ERR_TASK_NOT_FOUND, False
            if context_id is not None and context_id != rec["context_id"]:
                return None, None, ERR_INVALID_PARAMS, False
            if rec["state"] in TERMINAL_STATES:
                return None, None, ERR_UNSUPPORTED_OPERATION, False
            previous = self._continuations.get(task_id, {}).get(message_id) if message_id else None
            if previous:
                return dict(previous[0]), previous[1], None, True
            if (rec["state"] not in INTERRUPTED_STATES or
                    time.time() - rec["interrupted_at"] >= self.input_wait_timeout_seconds):
                return None, None, ERR_UNSUPPORTED_OPERATION, False
            attempt_id = "attempt-" + uuid.uuid4().hex
            error = reserve(attempt_id, rec["context_id"])
            if error is not None:
                return None, None, error, False
            history = rec.get("history", []) + [text_message(ROLE_AGENT, rec["reply"], rec["context_id"])]
            rec.update(attempt_id=attempt_id, state=STATE_SUBMITTED if forwarded else STATE_WORKING, reply="", status_iso=now_iso(),
                       attempt_started_at=time.time(), history=history)
            future = AttemptWatcher()
            snapshot = dict(rec)
            self._watchers.setdefault(task_id, []).append(future)
            if message_id:
                self._continuations.setdefault(task_id, {})[message_id] = (snapshot, future)
            return snapshot, future, None, False

    def expired_waits(self):
        with self._lock:
            now = time.time()
            return [(tid, rec["attempt_id"], rec["state"]) for tid, rec in self._tasks.items()
                    if rec["state"] in INTERRUPTED_STATES
                    and now - rec["interrupted_at"] >= self.input_wait_timeout_seconds]

    def set_push_config(self, task_id: str, url: str, scope: TaskScope) -> Optional[dict]:
        """Attach a push notification config; returns the stored config or None."""
        with self._lock:
            if not (rec := self._scoped(task_id, scope)):
                return None
            rec["push_url"], rec["push_config_id"] = url, "cfg-" + uuid.uuid4().hex[:12]
            return self._push_config_view(rec)

    def get_push_config(self, task_id: str, config_id: str, scope: TaskScope) -> Optional[dict]:
        with self._lock:
            return self._push_config_view(rec) if (rec := self._push_rec(task_id, config_id, scope)) else None

    def list_push_configs(self, task_id: str, scope: TaskScope) -> list[dict]:  # ty: ignore[invalid-type-form]
        cfg = self.get_push_config(task_id, "", scope)
        return [cfg] if cfg else []

    def delete_push_config(self, task_id: str, config_id: str, scope: TaskScope) -> bool:
        with self._lock:
            rec = self._push_rec(task_id, config_id, scope)
            if rec:
                rec["push_url"] = rec["push_config_id"] = ""
            return rec is not None

    def pop_push_url(self, task_id: str) -> str:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec:
                url, rec["push_url"] = rec["push_url"], ""
            return url if rec else ""

    def get(self, task_id: str) -> Optional[dict]:
        """Internal lookup by task ID; request handlers use get_scoped."""
        with self._lock:
            return dict(rec) if (rec := self._lookup_locked(task_id)) else None

    def get_scoped(self, task_id: str, scope: TaskScope) -> Optional[dict]:
        with self._lock:
            return dict(rec) if (rec := self._scoped(task_id, scope)) else None

    def handoff_forward(self, task_id: str, attempt_id: str) -> bool:
        with self._lock:
            rec = self._tasks.get(task_id)
            if not rec or rec["attempt_id"] != attempt_id or rec["state"] in OBSERVABLE_OUTCOMES:
                return False
            rec.update(state=STATE_WORKING, status_iso=now_iso())
            return True

    def complete(self, task_id: str, state: str, reply: str = "", *, consume_push: bool = False,
                 record_outcome=None, attempt_id=None, expired_only=False, scope: TaskScope | None = None) -> Optional[dict]:
        """Store a terminal/interrupted outcome once; cancellation can end an interrupted task."""
        with self._lock:
            rec = self._tasks.get(task_id) if scope is None else self._scoped(task_id, scope)
            if not rec or rec["state"] in TERMINAL_STATES:
                return None
            if attempt_id is not None and rec["attempt_id"] != attempt_id:
                return None
            if expired_only and (rec["state"] not in INTERRUPTED_STATES or
                                 time.time() - rec["interrupted_at"] < self.input_wait_timeout_seconds):
                return None
            if rec["state"] in INTERRUPTED_STATES and state != STATE_CANCELED:
                return None
            out = dict(rec, state=state, reply=reply, status_iso=now_iso())
            out["recording_id"] = ("outcome-" + uuid.uuid4().hex if rec["state"] in INTERRUPTED_STATES
                                   else rec["attempt_id"])
            out["interrupted_at" if state in INTERRUPTED_STATES else "completed_at"] = time.time()
            queued = record_outcome(out) if record_outcome is not None else None
            if queued is False:
                return None
            rec.update(out)
            watchers = self._watchers.pop(task_id, [])
            outcome = AttemptOutcome(out)
            for fut in watchers:
                fut.outcome = outcome
            self._trim_locked()
            if consume_push and state in TERMINAL_STATES:
                rec["push_url"] = ""
        if queued is not None:
            queued()
        for fut in watchers:
            if not fut.done():
                fut.set_result(outcome)
        return out

    def watch(self, task_id: str) -> AttemptWatcher | None:
        observation = self.watch_snapshot(task_id)
        return observation[1] if observation else None

    def admit_initial(self, task_id: str, admit, observer: AttemptWatcher | None = None) -> AttemptWatcher | dict | None:
        with self._lock:
            if observer is not None and observer.outcome is not None:
                return observer.outcome.snapshot
            rec = self._tasks.get(task_id)
            if rec is None:
                return None
            if rec["state"] in OBSERVABLE_OUTCOMES:
                return dict(rec)
            future = observer if observer is not None else AttemptWatcher()
            if not admit(future):
                return None
            if observer is None:
                self._watchers.setdefault(task_id, []).append(future)
            return future

    def _observe_locked(self, rec: dict, fut: AttemptWatcher) -> tuple[dict, AttemptWatcher]:
        snapshot = dict(rec)
        if rec["state"] in OBSERVABLE_OUTCOMES:
            fut.outcome = AttemptOutcome(snapshot)
            fut.set_result(fut.outcome)
        else:
            self._watchers.setdefault(rec["task_id"], []).append(fut)
        return snapshot, fut

    def watch_snapshot(self, task_id: str) -> tuple[dict, AttemptWatcher] | None:
        with self._lock:
            rec = self._lookup_locked(task_id)
            return self._observe_locked(rec, AttemptWatcher()) if rec else None

    @contextmanager
    def subscribe(self, task_id: str, scope: TaskScope) -> Iterator[tuple[tuple[dict, AttemptWatcher] | None, int | None]]:
        """Authorize and register before headers; charge until the response exits."""
        owner = scope.owner
        observation = None
        error = None
        charged = False
        try:
            with self._lock:
                rec = self._scoped(task_id, scope)
                if rec and rec["state"] in TERMINAL_STATES:
                    observation = self._observe_locked(rec, AttemptWatcher())
                elif rec and (sum(self._subscriptions.values()) < self._MAX_SUBSCRIPTIONS
                              and (not owner or self._subscriptions[owner] < self._MAX_OWNER_SUBSCRIPTIONS)):
                    self._subscriptions[owner] += 1
                    charged = True
                    observation = self._observe_locked(rec, AttemptWatcher())
                elif rec:
                    error = ERR_RATE_LIMITED
            yield observation, error
        finally:
            if charged:
                try:
                    if observation is not None:
                        self.unwatch(task_id, observation[1])
                finally:
                    with self._lock:
                        self._subscriptions[owner] -= 1
                        if not self._subscriptions[owner]:
                            del self._subscriptions[owner]

    def unwatch(self, task_id: str, future: AttemptWatcher) -> None:
        with self._lock:
            watchers = self._watchers.get(task_id, [])
            if future in watchers:
                watchers.remove(future)
            if not watchers:
                self._watchers.pop(task_id, None)

    def list_scoped(self, scope: TaskScope, **filters):
        return self._list(lambda rec: self._in_scope(rec, scope), **filters)

    def list(self, **filters):
        """Internal enumeration. Request handlers use list_scoped."""
        return self._list(lambda rec: True, **filters)

    def _list(self, visible: Callable[[dict], bool], context_id: str = "", state: str = "", page_size: int = 50,
              offset: int = 0, with_total: bool = False):
        """Filtered task page (newest first) as ``(records, next_offset)``, or
        ``(records, next_offset, total)`` with ``with_total`` (v1.0 ListTasks totalSize)."""
        page_size = max(1, min(int(page_size or 50), 100))
        with self._lock:
            self._trim_locked()
            recs = [dict(r) for r in reversed(self._tasks.values())
                    if visible(r)
                    and (not context_id or r["context_id"] == context_id) and (not state or r["state"] == state)]
        total = len(recs)
        page = recs[offset:offset + page_size]
        next_offset = offset + page_size if offset + page_size < total else 0
        return (page, next_offset, total) if with_total else (page, next_offset)

    def fail_orphans(self, timeout_seconds: float = 300, *, exclude: set[str] | None = None) -> list[str]:  # ty: ignore[invalid-type-form]
        return [tid for tid in self.stale_ids(timeout_seconds, exclude=exclude)
                if self.complete(tid, STATE_FAILED, "[task orphaned — no reply produced]")]

    def stale_ids(self, timeout_seconds: float, *, exclude: set[str] | None = None, with_attempts=False):
        excluded = exclude or set()
        with self._lock:
            stale = [(tid, rec["attempt_id"]) if with_attempts else tid for tid, rec in self._tasks.items()
                     if tid not in excluded and rec["state"] not in OBSERVABLE_OUTCOMES
                     and time.time() - rec.get("attempt_started_at", rec["created_at"]) > timeout_seconds]
        return stale

    def _trim_locked(self) -> None:
        now = time.time()
        for tid, rec in list(self._tasks.items()):
            if rec["state"] in TERMINAL_STATES and now - rec["completed_at"] >= self.task_retention_seconds:
                self._evict_locked(tid)
        terminal = sorted((tid for tid, rec in self._tasks.items() if rec["state"] in TERMINAL_STATES),
                          key=lambda tid: self._tasks[tid]["completed_at"])
        by_owner: dict[str, deque[str]] = defaultdict(deque)
        for tid in terminal:
            by_owner[self._tasks[tid]["owner"]].append(tid)
        for owner, results in by_owner.items():
            while owner and len(results) > self._MAX_OWNER_TERMINAL:
                self._evict_locked(results.popleft())
        for _ in range(sum(map(len, by_owner.values())) - self._MAX_TERMINAL):
            owner = min(by_owner, key=lambda key: (-len(by_owner[key]), key))
            self._evict_locked(by_owner[owner].popleft())

    def _evict_locked(self, task_id: str) -> None:
        self._tasks.pop(task_id, None)
        self._continuations.pop(task_id, None)

    @staticmethod
    def to_task(rec: dict, include_artifacts: bool = True) -> dict:
        """Render a stored record as an A2A v1.0 Task."""
        task = build_task(rec["task_id"], rec["context_id"], rec["state"], rec.get("reply", ""),
                          created_at=rec.get("created_iso", ""))
        task["status"]["timestamp"] = rec.get("status_iso", task["status"]["timestamp"])
        if not include_artifacts:
            task.pop("artifacts", None)
        return task


def _file_stem(context_id: str) -> str:
    return "".join(c for c in context_id if c.isalnum() or c in "-_")


def _conv_path(context_id: str) -> Path:
    safe = _file_stem(context_id or "default") or "default"
    return get_hermes_home() / "a2a_conversations" / f"{safe}.jsonl"


def is_file_safe_context_id(context_id: str) -> bool:
    """True when ``context_id`` is already its own log file name (ASCII letters, digits, ``-``,
    ``_``). Any other id would share a log, and so an owner and a transcript, with another id."""
    return context_id.isascii() and _file_stem(context_id) == context_id


def persist_message(context_id: str, role: str, text: str, task_id: str = "", input_id: str = "") -> bool:
    """Append one message to the context's on-disk conversation log; report success."""
    try:
        path = _conv_path(context_id)
        mkdir_under_hermes_home(path.parent)
        entry = {"ts": time.time(), "role": role, "text": text, "task_id": task_id, **({"input_id": input_id} if input_id else {})}
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return True
    except Exception:
        return False


def _owner_line(owner: str, context_id: str) -> str:
    """The owner record as ``stamp_owner`` writes it: ``owner`` first, so the line's opening bytes
    tell it apart from a message line (which opens with ``ts``) even when it is cut off."""
    return json.dumps({"owner": owner, "context_id": context_id, "ts": time.time()}, ensure_ascii=False) + "\n"


# Opening of every owner line: what is left of an owner record before its owner value.
_OWNER_LINE_PREFIX = _owner_line("", "").split('""', 1)[0]


def stamp_owner(context_id: str, owner: str) -> None:
    """Record ``owner`` (``TaskStore`` owner key) as the context's owner in its log, synced to disk.
    Raises OSError when it cannot be written: admission must not proceed without it. The stamp
    carries the exact ``context_id`` because ``_conv_path`` folds some ids onto one file."""
    path = _conv_path(context_id)
    mkdir_under_hermes_home(path.parent)
    line = _owner_line(owner, context_id).encode("utf-8")
    with path.open("a+b") as fh:
        # A log cut off mid-record would otherwise swallow the owner line into that record.
        if fh.seek(0, os.SEEK_END):
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n":
                line = b"\n" + line
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def context_owner(context_id: str) -> Optional[str]:
    """Owner key stamped on ``context_id`` (``stamp_owner``), or None when it has no stamp (new
    context, outbound-only log, or one written before stamping).
    Raises OSError / ValueError when an existing log cannot be read, or when its owner line names
    another context (a file system that folds case or Unicode maps both ids to one file), so callers
    can refuse. Lines are decoded one at a time and the scan stops at the first owner line (a new
    context's first line): bytes after it that do not decode do not matter, bytes before it that
    do not decode leave the owner unknown and raise."""
    try:
        fh = _conv_path(context_id).open("rb")
    except FileNotFoundError:
        return None
    with fh:
        for raw in fh:
            line = raw.decode("utf-8-sig")
            # An owner record is a line that parses as an object with a top-level "owner" key, or
            # one that opens like the writer's owner line but is cut off. Any other line, whatever
            # its text says, is a message. A recognised owner record that is cut off or whose owner
            # is not a string leaves the owner unknown, the same as one that does not decode.
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                if line.startswith(_OWNER_LINE_PREFIX):
                    raise ValueError(f"owner line in the log for {context_id!r} does not parse") from exc
                continue
            if not (isinstance(entry, dict) and "owner" in entry):
                continue
            if not isinstance(entry["owner"], str):
                raise ValueError(f"owner line in the log for {context_id!r} is not an owner record")
            if entry.get("context_id") != context_id:
                raise ValueError(f"conversation log for {context_id!r} belongs to {entry.get('context_id')!r}")
            return entry["owner"]
    return None


def logged_input(context_id: str, input_id: str) -> bool:
    """True when the context's durable log already holds the forwarded input ``input_id``."""
    # limit=0 slices out[-0:], i.e. every entry.
    return any(entry.get("input_id") == input_id for entry in load_conversation(context_id, limit=0))


def _log_entries(context_id: str) -> list[dict]:
    """Every entry of the context's log ([] when absent); raises when an existing log cannot be read."""
    try:
        # Split on "\n" only: ``ensure_ascii=False`` rows may hold U+2028/U+2029/U+0085, which
        # ``str.splitlines`` would cut, dropping the message as two malformed halves.
        lines = _conv_path(context_id).read_text(encoding="utf-8-sig").split("\n")
    except FileNotFoundError:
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
    return out


def load_conversation(context_id: str, limit: int = 50) -> list[dict]:
    """Last *limit* messages for a context (empty list if none / unreadable); owner stamps are not messages."""
    try:
        return [e for e in _log_entries(context_id) if "role" in e][-limit:]
    except (OSError, ValueError):
        return []


def list_conversations() -> list[str]:
    """Context-ids that have persisted conversations."""
    return sorted(p.stem for p in (get_hermes_home() / "a2a_conversations").glob("*.jsonl"))
