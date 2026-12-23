"""Anthropic message threads (beta ``message-threads-2026-08-12``) on the native Messages path.

A thread lets the API keep the conversation for a short time, so each later request sends only
the messages added since the previous response. Hermes keeps the full transcript and stays the
source of truth: the turn loop always builds the full, unthreaded request, and
:func:`send_threaded` rewrites it at send time into a ``create`` or a ``continue`` request, then
records the response. Everything else in the loop (cache clock, keep-alives, token estimates,
middleware) sees the full request it sees without threads.

A ``continue`` is sent only when the new request is the previous one plus the reply plus new
messages, under the same binding (credential, model, system, tools and every other fixed field).
Anything else starts a new thread with a full ``create``: context compression (the one sanctioned
history rewrite), a ``/model`` or fallback switch, a credential-pool rotation (a thread belongs to
the credential that created it), a toolset, system-prompt, thinking or cache-tier change, and a
reply that ended in ``refusal`` or never completed. Thread errors replay the full conversation as a
new ``create``; a request the API cannot thread, or a rejected beta header, turns threads off for
the rest of the session and sends the full request unthreaded.

Opt in with ``anthropic.message_threads: auto`` in config.yaml (default ``off``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import logging
from typing import Any, Callable, Optional

from agent.anthropic_adapter import _OAUTH_ONLY_BETAS, _common_betas_for_base_url
from agent.anthropic_endpoints import _is_third_party_anthropic_endpoint

logger = logging.getLogger(__name__)

MESSAGE_THREADS_BETA = "message-threads-2026-08-12"
CONFIG_ON_VALUES = frozenset({"auto", "on", "true"})

# Fields that must hold the same value on every request of a thread (a change is a 400
# ``thread_fingerprint_mismatch``). ``system`` and ``tools`` go only on the create request.
_FIXED_FIELDS = ("model", "tool_choice", "thinking", "output_config", "mcp_servers", "context_management")
_CREATE_ONLY_FIELDS = ("system", "tools")
# A request carries at most 4 breakpoints; system/tools breakpoints count again on every continue.
_MAX_CACHE_BREAKPOINTS = 4
_THINKING_BLOCK_TYPES = frozenset({"thinking", "redacted_thinking"})
# On a continue request: replay the full conversation as a new thread.
_REPLAY_CODES = frozenset({
    "thread_not_found", "thread_already_continued", "thread_continue_in_flight", "thread_fingerprint_mismatch",
})


def message_threads_enabled_from_config(config: Any) -> bool:
    """``anthropic.message_threads`` is ``auto`` (or ``true``); anything else is off."""
    section = config.get("anthropic") if isinstance(config, dict) else None
    value = section.get("message_threads", "off") if isinstance(section, dict) else "off"
    return str(value).strip().lower() in CONFIG_ON_VALUES


@dataclass
class _Planned:
    """One request as planned: the full request, its canonical messages and binding, and what
    went on the wire (``thread`` is ``None`` for an unthreaded request)."""

    full_kwargs: dict[str, Any]
    canonical: list[Any]
    binding: str
    thread: Optional[dict[str, Any]]
    wire: dict[str, Any]
    replay: bool = False


@dataclass
class MessageThreadState:
    """Per-agent thread bookkeeping. ``held`` is the canonical conversation the thread holds up
    to (not including) the last reply; ``reply_tool_ids`` the ``tool_use`` ids of that reply."""

    enabled: bool = False
    disabled_reason: Optional[str] = None
    previous_message_id: Optional[str] = None
    binding: Optional[str] = None
    held: list[Any] = field(default_factory=list)
    reply_tool_ids: tuple[str, ...] = ()
    replayed: bool = False

    def reset(self) -> None:
        """Forget the thread: the next request creates a new one."""
        self.previous_message_id = None
        self.binding = None
        self.held = []
        self.reply_tool_ids = ()
        self.replayed = False

    def disable(self, reason: str) -> None:
        """Send every later request of this session without ``thread``."""
        if self.disabled_reason is None:
            logger.info("Anthropic message threads off for this session: %s", reason)
        self.disabled_reason = reason
        self.reset()

    @property
    def active(self) -> bool:
        return self.enabled and self.disabled_reason is None

    # ── planning ────────────────────────────────────────────────────────

    def plan(self, full_kwargs: dict[str, Any], credential: str, base_betas: list[str], *,
             replay: bool = False) -> _Planned:
        """The ``create`` or ``continue`` request for ``full_kwargs``."""
        canonical = _canonical_messages(full_kwargs.get("messages") or [])
        betas = _request_betas(full_kwargs, base_betas)
        top_cache = _top_level_cache_control(full_kwargs)
        binding = _binding(full_kwargs, credential, betas, top_cache)
        new_from = self._continue_from(canonical, binding)
        if new_from is None:
            thread: dict[str, Any] = {"type": "create"}
            wire = _threaded_kwargs(full_kwargs, full_kwargs.get("messages") or [], thread, betas, top_cache)
        else:
            thread = {"type": "continue", "previous_message_id": self.previous_message_id}
            wire = _threaded_kwargs(full_kwargs, (full_kwargs.get("messages") or [])[new_from:], thread, betas,
                                    top_cache)
            for key in _CREATE_ONLY_FIELDS:
                wire.pop(key, None)
        return _Planned(full_kwargs, canonical, binding, thread, wire, replay=replay)

    def _continue_from(self, canonical: list[Any], binding: str) -> Optional[int]:
        """Index of the first new message when the thread can be continued, else ``None``."""
        if not self.previous_message_id or binding != self.binding:
            return None
        held = len(self.held)
        # previous request + the reply + at least one new message, opening with a user turn.
        if len(canonical) < held + 2 or canonical[:held] != self.held:
            return None
        reply, first_new = canonical[held], canonical[held + 1]
        if not isinstance(reply, dict) or reply.get("role") != "assistant":
            return None
        if _tool_use_ids(reply) != self.reply_tool_ids:
            return None  # Hermes changed the reply it received; the thread no longer matches.
        if not isinstance(first_new, dict) or first_new.get("role") != "user":
            return None
        return held + 1

    # ── outcome ─────────────────────────────────────────────────────────

    def commit(self, planned: _Planned, response: Any) -> None:
        """Record a completed response so the next request can continue the thread."""
        if planned.thread is None:
            return
        message_id = getattr(response, "id", None)
        stop_reason = getattr(response, "stop_reason", None)
        # Not stored or not continuable: interrupted, cut off mid-stream, refused, or a
        # tool call truncated by max_tokens.
        if (not isinstance(message_id, str) or not message_id or stop_reason in (None, "refusal")
                or getattr(response, "_runaway_repetition", False)
                or (stop_reason == "max_tokens" and _response_has_tool_use(response))):
            self.reset()
            return
        self.replayed = planned.replay
        self.previous_message_id = message_id
        self.binding = planned.binding
        self.held = planned.canonical
        self.reply_tool_ids = _response_tool_use_ids(response)


def send_threaded(state: MessageThreadState, full_kwargs: dict[str, Any], send: Callable[[dict[str, Any]], Any],
                  *, credential: str, base_betas: list[str], log_prefix: str = "") -> Any:
    """Send ``full_kwargs`` through ``send`` as a thread request, recovering from thread errors.

    ``send`` raises the provider's error unchanged; thread errors never ran the model (no tokens
    used), so a replay or an unthreaded resend is safe."""
    if not state.active:
        return send(full_kwargs)
    planned = state.plan(full_kwargs, credential, base_betas)
    # At most three sends: the planned request, a replay, then the full request unthreaded.
    while True:
        try:
            response = send(planned.wire)
        except Exception as exc:  # health: allow BLE001 -- classified below; anything else re-raises unchanged
            next_plan = _recover(state, planned, exc, credential, base_betas, log_prefix)
            if next_plan is None:
                raise
            planned = next_plan
            continue
        if response is None:  # interrupted: the API may or may not have stored the turn
            state.reset()
        else:
            state.commit(planned, response)
        return response


def _recover(state: MessageThreadState, planned: _Planned, exc: Exception, credential: str,
             base_betas: list[str], log_prefix: str) -> Optional[_Planned]:
    """The next request after a thread error, or ``None`` when ``exc`` is not one."""
    if planned.thread is None:
        return None
    code = thread_error_code(exc)
    if code is None and _beta_rejected(exc):
        code = "beta_rejected"
    if code is None:
        return None
    is_continue = planned.thread["type"] == "continue"
    if code in _REPLAY_CODES and is_continue and not (code == "thread_not_found" and state.replayed):
        logger.info("%sAnthropic thread could not be continued (%s); replaying the conversation", log_prefix, code)
        state.reset()
        return state.plan(planned.full_kwargs, credential, base_betas, replay=True)
    # thread_unsupported_request, a rejected beta, a create the API cannot store, a fingerprint
    # mismatch, or a repeat thread_not_found right after a replay: send without thread from now on.
    state.disable(code)
    return _Planned(planned.full_kwargs, planned.canonical, planned.binding, None, planned.full_kwargs)


# ── error classification ────────────────────────────────────────────────


def _error_chain(exc: BaseException):
    seen: set[int] = set()
    node: Optional[BaseException] = exc
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        yield node
        node = node.__cause__ or node.__context__


def thread_error_code(exc: BaseException) -> Optional[str]:
    """``error.details.error_code`` when it names a thread error, else ``None``."""
    for node in _error_chain(exc):
        body = getattr(node, "body", None)
        if not isinstance(body, dict):
            continue
        error = body.get("error") if isinstance(body.get("error"), dict) else body
        details = error.get("details") if isinstance(error, dict) else None
        code = details.get("error_code") if isinstance(details, dict) else None
        if isinstance(code, str) and code.startswith("thread_"):
            return code
    return None


def _beta_rejected(exc: BaseException) -> bool:
    """A 4xx that names the threads beta (``capability_rejected: beta_header:message-threads-...``)."""
    for node in _error_chain(exc):
        status = getattr(node, "status_code", None)
        if isinstance(status, int) and 400 <= status < 500 and MESSAGE_THREADS_BETA in str(node):
            return True
    return False


# ── request shaping ─────────────────────────────────────────────────────


def _strip_cache_control(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _strip_cache_control(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [_strip_cache_control(v) for v in value]
    return value


def _canonical_messages(messages: list[Any]) -> list[Any]:
    """Messages without the per-request decoration Hermes varies between turns: rolling
    ``cache_control`` breakpoints and replayed thinking blocks (the thread keeps its own copy of
    the reasoning, so a block Hermes stops replaying is not a history change)."""
    canonical = []
    for message in _strip_cache_control(messages):
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            # Placing a breakpoint turns string content into one text block: the same message.
            message = {**message, "content": [{"type": "text", "text": content}]}
        elif isinstance(content, list):
            message = {**message, "content": [
                block for block in content
                if not (isinstance(block, dict) and block.get("type") in _THINKING_BLOCK_TYPES)
            ]}
        canonical.append(message)
    return canonical


def _tool_use_ids(message: dict[str, Any]) -> tuple[str, ...]:
    content = message.get("content")
    if not isinstance(content, list):
        return ()
    return tuple(str(b.get("id")) for b in content if isinstance(b, dict) and b.get("type") == "tool_use")


def _response_tool_use_ids(response: Any) -> tuple[str, ...]:
    return tuple(str(getattr(b, "id", None)) for b in getattr(response, "content", None) or ()
                 if getattr(b, "type", None) == "tool_use")


def _response_has_tool_use(response: Any) -> bool:
    return bool(_response_tool_use_ids(response))


def _count_cache_breakpoints(value: Any) -> int:
    if isinstance(value, dict):
        return int("cache_control" in value) + sum(_count_cache_breakpoints(v) for v in value.values())
    if isinstance(value, list):
        return sum(_count_cache_breakpoints(v) for v in value)
    return 0


def _first_cache_control(value: Any) -> Optional[dict[str, Any]]:
    if isinstance(value, dict):
        if isinstance(value.get("cache_control"), dict):
            return value["cache_control"]
        values = value.values()
    elif isinstance(value, list):
        values = value
    else:
        return None
    for item in values:
        found = _first_cache_control(item)
        if found is not None:
            return found
    return None


def _top_level_cache_control(full_kwargs: dict[str, Any]) -> Optional[dict[str, Any]]:
    """The thread's message caching: a thread is append-only, so Hermes's rolling message
    breakpoints cannot move between turns. The top-level ``cache_control`` (a fixed field) caches
    the last block of every request instead, at the tier the request already asked for. Kept only
    while the system/tools breakpoints leave room for it."""
    marker = None
    for key in ("system", "tools", "messages"):
        marker = marker or _first_cache_control(full_kwargs.get(key))
    if marker is None:
        return None
    pinned = sum(_count_cache_breakpoints(full_kwargs.get(k)) for k in _CREATE_ONLY_FIELDS)
    return dict(marker) if pinned < _MAX_CACHE_BREAKPOINTS else None


def _request_betas(full_kwargs: dict[str, Any], base_betas: list[str]) -> list[str]:
    """The request's ``anthropic-beta`` set plus the threads beta. A per-request header
    (fast mode) replaces the client's, so it is the base when present."""
    headers = full_kwargs.get("extra_headers") or {}
    raw = headers.get("anthropic-beta") if isinstance(headers, dict) else None
    betas = [b.strip() for b in raw.split(",") if b.strip()] if isinstance(raw, str) else list(base_betas)
    return betas if MESSAGE_THREADS_BETA in betas else [*betas, MESSAGE_THREADS_BETA]


def _binding(full_kwargs: dict[str, Any], credential: str, betas: list[str],
             top_cache: Optional[dict[str, Any]]) -> str:
    """Fingerprint of everything a thread is bound to: a change in any of it starts a new thread."""
    fixed = {key: full_kwargs.get(key) for key in (*_FIXED_FIELDS, *_CREATE_ONLY_FIELDS)}
    payload = {"credential": credential, "betas": sorted(betas), "cache_control": top_cache, **fixed}
    encoded = json.dumps(payload, sort_keys=True, default=repr).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _threaded_kwargs(full_kwargs: dict[str, Any], messages: list[Any], thread: dict[str, Any],
                     betas: list[str], top_cache: Optional[dict[str, Any]]) -> dict[str, Any]:
    """``full_kwargs`` with ``messages`` replaced, message breakpoints dropped, and the thread,
    top-level cache marker and beta header added (through ``extra_body``/``extra_headers`` so
    any installed SDK release sends them)."""
    wire = dict(full_kwargs)
    wire["messages"] = _strip_cache_control(messages)
    extra_body = dict(wire.get("extra_body") or {})
    extra_body["thread"] = thread
    if top_cache is not None:
        extra_body["cache_control"] = top_cache
    wire["extra_body"] = extra_body
    wire["extra_headers"] = {**(wire.get("extra_headers") or {}), "anthropic-beta": ",".join(betas)}
    return wire


# ── agent integration ───────────────────────────────────────────────────


def _agent_state(agent: Any) -> Optional[MessageThreadState]:
    """The agent's thread state, created on first use from config; ``None`` off the native
    Anthropic API (Bedrock, Azure and Anthropic-compatible endpoints do not offer threads)."""
    if getattr(agent, "api_mode", None) != "anthropic_messages" or getattr(agent, "provider", None) != "anthropic":
        return None
    if _is_third_party_anthropic_endpoint(getattr(agent, "_anthropic_base_url", None)):
        return None
    state = getattr(agent, "_anthropic_thread_state", None)
    if not isinstance(state, MessageThreadState):
        from hermes_cli.config import load_config_readonly

        try:
            enabled = message_threads_enabled_from_config(load_config_readonly())
        except Exception:  # health: allow BLE001 -- an unreadable config keeps the default (off)
            logger.debug("anthropic.message_threads could not be read; threads stay off", exc_info=True)
            enabled = False
        state = MessageThreadState(enabled=enabled)
        agent._anthropic_thread_state = state
    return state


def _agent_credential(agent: Any) -> str:
    """The credential a thread is bound to: the pool entry when one is selected, else a hash of
    the key (never the key itself)."""
    entry_id = getattr(agent, "_credential_pool_entry_id", None)
    if entry_id:
        return f"pool:{entry_id}"
    key = str(getattr(agent, "_anthropic_api_key", "") or "")
    return "key:" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _agent_base_betas(agent: Any) -> list[str]:
    """The ``anthropic-beta`` values the agent's native client sends by default."""
    betas = _common_betas_for_base_url(
        getattr(agent, "_anthropic_base_url", None),
        drop_context_1m_beta=bool(getattr(agent, "_oauth_1m_beta_disabled", False)),
    )
    return betas + _OAUTH_ONLY_BETAS if getattr(agent, "_is_anthropic_oauth", False) else betas


def send_agent_request(agent: Any, api_kwargs: Any, send: Callable[[Any], Any]) -> Any:
    """The turn loop's send seam: thread the request when the agent opted in, else send as is."""
    state = _agent_state(agent) if isinstance(api_kwargs, dict) else None
    if state is None or not state.active:
        return send(api_kwargs)
    return send_threaded(
        state, api_kwargs, send, credential=_agent_credential(agent), base_betas=_agent_base_betas(agent),
        log_prefix=getattr(agent, "log_prefix", "") or "",
    )

