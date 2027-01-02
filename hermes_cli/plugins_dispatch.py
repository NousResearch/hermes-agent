"""Plugin hook / middleware / event-bus / system-prompt-section dispatch.

Mixed into :class:`hermes_cli.plugins.PluginManager`. ``_resolve_hook_callback_timeout`` stays on
the origin (tests patch it there) and is looked up lazily.
"""

from __future__ import annotations

import asyncio
import contextvars
import copy
import functools
import inspect
import logging
import queue
import re
import threading
import time
import types
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Set, Union

from agent.memory_provider import spawn_context_thread
from hermes_cli.middleware import OBSERVER_SCHEMA_VERSION
from hermes_cli.plugin_sdk.delivery import (
    Delivery,
    SdkCallback,
    UninspectableEvent,
    _TRANSFORM_FIELDS,
    on_event_delivered,
)

logger = logging.getLogger("hermes_cli.plugins")

# Allowlist of agent-turn hot-path hooks bounded by plugins.hook_callback_timeout (fail-open:
# abandon without join — joining reintroduced a shutdown hang). Unlisted hooks run synchronously.
# Intentionally unbounded: on_session_finalize/reset (last-chance flush — abandon can lose state);
# subagent_start (observer); pre_gateway_dispatch (policy gate — neither fail mode is acceptable);
# pre/post_approval_* (approval UX has its own timeout); kanban_* (own heartbeat/stale reclaim).
# The goal is to stop a hung Python plugin callback from wedging the conversation loop (#76821) without
# joining the worker (avoids the #6622 ThreadPoolExecutor shutdown hang). Hooks not listed below run
# synchronously to completion. (on_session_start/end stay bounded — they sit on the common session-boundary
# path.) - subagent_start — observer only; blocking delegation belongs in pre_tool_call. Lower frequency
# than tool/LLM hooks. Abandoning is unsafe either way (fail-open skips auth-like checks; fail-closed can
# drop legitimate messages). Prefer finish-or-exception fallthrough. - pre_approval_request /
# post_approval_response — observers only (cannot veto); the approval UX already has its own timeout; not on
# the tool loop hot path. - kanban_task_* — fire after the board DB commit, observers only, in
# dispatcher/worker processes; kanban has its own heartbeat/stale reclaim. Abandon-without-join also leaves
# a daemon thread that may still mutate shared state — safer for value-returning observers than for
# gates/flushes.
# A timeout alone does not make callbacks independent. New bounded hooks stay
# serial unless classified as observers here; directive consumers must never race.
_BOUNDED_OBSERVER_HOOKS = frozenset({
    "on_tool_start", "post_tool_call", "post_llm_call", "pre_api_request", "post_api_request", "api_request_error",
    "pre_auxiliary_call", "post_auxiliary_call", "on_session_start", "on_session_end", "on_session_open",
    "on_steer_drained", "pre_command", "post_compaction",
})
_HOOK_TIMEOUT_BOUNDED_HOOKS: set[str] = {
    *_BOUNDED_OBSERVER_HOOKS,
    "transform_terminal_output", "transform_tool_result", "transform_llm_output",
    "pre_llm_call", "pre_verify", "pre_background_review", "post_gateway_admission",
}
# Hooks whose calls are told apart by another payload field: one session's commands are one
# sequence, so a still-running callback skips that session's next command, not another session's.
_HOOK_CALL_IDENTITY_FIELDS: dict[str, tuple[str, ...]] = {
    "pre_background_review": ("session_id",),
    "pre_command": ("session_key",), "post_compaction": ("session_id",), "on_session_open": ("session_id",),
}

# Policy hooks: timeout / still-running must fail closed (block the tool).
_HOOK_TIMEOUT_FAIL_CLOSED_HOOKS: set[str] = {"pre_tool_call"}
# Documented parent-thread serialization contract — never run on a timeout worker (hooks.md).
_HOOK_CALLER_THREAD_HOOKS: set[str] = {"subagent_stop", "llm_http_response"}
# After a timeout, suppress the same callback this long so a hung hook cannot pile up threads.
_HOOK_TIMEOUT_SUPPRESSION_SECONDS = 60.0
# Live workers a hung callback may accumulate before it is skipped outright (#105223 / #98382).
_HOOK_MAX_ABANDONED_WORKERS = 3
_PRE_TOOL_CALL_TIMEOUT_BLOCK_MESSAGE = "pre_tool_call plugin callback timed out or is still running"

# The one hook whose callback rewrites the reply the user would otherwise see streaming.
STREAM_HOLDING_HOOK = "transform_llm_output"


def stream_held() -> bool:
    """True when a plugin loaded in the active profile registered ``transform_llm_output`` with
    ``hold_stream=True``: that profile's replies reach the user only as the rewritten final.
    Lazy-discovers first, like ``has_hook``."""
    from hermes_cli.plugins import _delivery_manager

    return _delivery_manager().holds_stream()


def held_stream_transforms() -> tuple[Callable, ...]:
    """:meth:`PluginDispatchMixin.held_transforms` of the active profile's manager (lazy-discovers)."""
    from hermes_cli.plugins import _delivery_manager

    return _delivery_manager().held_transforms()


def _unwrap_callback(cb: Callable) -> Callable:
    """Unwrap nested ``functools.partial`` wrappers to reach the underlying callable."""
    target = cb
    seen: set[int] = set()
    while isinstance(target, functools.partial) and id(target) not in seen:
        seen.add(id(target))
        target = target.func
    return target


def _hook_callback_name(cb: Callable) -> str:
    """Human-readable name for *cb*, unwrapping ``functools.partial`` before falling back to ``repr``."""
    name = getattr(cb, "__name__", None)
    if isinstance(name, str) and name:
        return name
    unwrapped = getattr(_unwrap_callback(cb), "__name__", None)
    return unwrapped if isinstance(unwrapped, str) and unwrapped else repr(cb)


def _policy_error_block_directive(
    hook_name: str, cb: Callable, exc: BaseException, owner: Optional[str] = None
) -> dict[str, str]:
    """Block directive for a fail-closed hook whose callback raised: names the callback, owning
    plugin (when tracked), and error (truncated — a hook that embeds tool args in its exception
    must not grow the tool result) so the operator can tell a crashing guard from a slow one."""
    callback_name = _hook_callback_name(cb)
    plugin_part = f" (plugin '{owner}')" if owner else ""
    return {
        "action": "block",
        "message": (
            f"{hook_name} plugin callback {callback_name}{plugin_part} "
            f"raised {type(exc).__name__}: {str(exc)[:200]}"
        ),
    }

SYSTEM_PROMPT_SECTION_POSITIONS = frozenset({"after_memory"})
# What all sections share when the context-file limit is pinned lower (``context_file_max_chars``):
# that key is about the user's own files, so it must not shrink plugins below what they always had.
_MIN_SYSTEM_PROMPT_SECTIONS_CHARS = 8_000
_SECTION_STUB_CHARS = 500  # about one stub: a shorter section would only grow by being replaced
_SYSTEM_PROMPT_SECTION_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")
_SYSTEM_PROMPT_SECTION_HEADING_PREFIX = "## Plugin Context: "
PLUGIN_SECTIONS_START = "<!-- hermes-plugin-sections:start -->"
PLUGIN_SECTIONS_END = "<!-- hermes-plugin-sections:end -->"


def is_valid_system_prompt_section_id(value: Any) -> bool:
    """Return whether *value* is a stable, heading-safe section identifier."""
    return isinstance(value, str) and bool(_SYSTEM_PROMPT_SECTION_ID_RE.fullmatch(value))


def format_system_prompt_section(section_id: str, content: str) -> str:
    """Render an auditable, length-framed block recoverable from the full prompt."""
    return (
        f"{_SYSTEM_PROMPT_SECTION_HEADING_PREFIX}{section_id}\n"
        f"<!-- hermes-plugin-section-chars:{len(content)} -->\n\n{content}")


def format_system_prompt_sections(sections: list) -> str:
    """Render the canonical container used for persistence recovery."""
    if not sections:
        return ""
    blocks = [format_system_prompt_section(item.id, item.content) for item in sections]
    return f"{PLUGIN_SECTIONS_START}\n" + "\n\n".join(blocks) + f"\n{PLUGIN_SECTIONS_END}"


def system_prompt_sections_limit(context_length: Optional[int]) -> int:
    """Characters all plugin sections share in one prompt: ``plugins.system_prompt_sections_max_chars``,
    else what a context file such as AGENTS.md gets for the session's window."""
    from agent.prompt_builder import _get_context_file_max_chars
    from hermes_cli.config import load_config_readonly

    pinned = (load_config_readonly().get("plugins") or {}).get("system_prompt_sections_max_chars")
    if isinstance(pinned, int) and not isinstance(pinned, bool) and pinned > 0:
        return pinned
    return max(_MIN_SYSTEM_PROMPT_SECTIONS_CHARS, _get_context_file_max_chars(context_length))


def _section_stub(section: PluginSystemPromptSection, text: str, limit: int) -> str:
    """What stands in a section's slot when it does not fit. The same text gives the same bytes on every
    render (the file is named by content), so the cached prompt prefix survives a rebuild."""
    from agent.hook_output_spill import save_full_text

    return (f"[This section of plugin {section.plugin} is not shown: {len(text):,} characters, over its limit of "
            f"{limit:,}; {save_full_text(text, by_content=True)}. Read that file before work this plugin covers.]")


# Reserved event namespace prefix — only core may publish ``hermes:<event>``.
HERMES_EVENT_NAMESPACE = "hermes"
# Event recursion depth cap (subscribers may emit); over-deep emits are dropped with a warning.
_EVENT_EMIT_DEPTH_CAP = 8
# Max queued + running events per manager generation; emit never waits — a full budget drops.
_EVENT_PENDING_CAP = 64
_EVENT_WORKER_STOP = object()


@dataclass(frozen=True)
class PluginSystemPromptSection:
    """A plugin-owned section rendered once for each new session."""

    id: str
    content: str | Callable[[Mapping[str, Any]], str]
    position: str
    max_chars: Optional[int]  # the plugin's own limit; None: only the limit all sections share
    plugin: str


@dataclass(frozen=True)
class RenderedPluginSystemPromptSection:
    """Validated prompt bytes frozen on the owning AIAgent."""

    id: str
    content: str
    position: str
    plugin: str


@dataclass(frozen=True)
class _EventSubscription:
    """Host-owned subscription ledger entry."""

    owner: str
    callback: Callable


@dataclass(frozen=True)
class _QueuedPluginEvent:
    """Immutable dispatch envelope consumed by the event worker."""

    event: str
    payload: dict[str, Any]
    subscriptions: tuple[_EventSubscription, ...]
    depth: int
    generation: int
    # The emitter's contextvars: the single worker thread serves every profile, so each delivery
    # runs under the profile scope the emit happened in (#118538).
    context: contextvars.Context


# Hook callback timeout (non-blocking abandon). Default cap per Python hook callback; overridden by
# ``plugins.hook_callback_timeout``. Shell hooks enforce their own subprocess timeout.
_HOOK_CALLBACK_TIMEOUT_SECS = 30.0
_MAX_HOOK_CALLBACK_TIMEOUT_SECS = 600.0
_SLOW_DELIVERY = "Hermes could not deliver the event in time"
_HOOK_SKIPPED = object()  # returned by a bounded call on skip/timeout


def _hook_call_identity(kwargs: dict[str, Any], hook_name: str = "") -> Optional[str]:
    """Identity of the call this callback fires for, or ``None`` when the event has none.

    Concurrent invocations of the same tool in one session must not collapse into one
    gate key: they are different work, and treating the second as a duplicate drops the
    hook as if a callback had timed out (upstream #98382). The identity is already in the
    payload; nothing new is plumbed. Deliberately not ``api_request_id`` — one API request
    carries many tool calls, which would re-collapse the keys.
    """
    for field in _HOOK_CALL_IDENTITY_FIELDS.get(hook_name, ("tool_call_id", "turn_id")):
        value = kwargs.get(field)
        if isinstance(value, str) and value:
            return value
    return None


def _sdk_call_identity(kwargs: dict[str, Any], hook_name: str) -> object:
    """Gate identity for an SDK callback, which refuses instead of skipping behind a slow delivery. Call IDs
    are only unique within a session, so a call with no session or no ID gets an identity of its own."""
    if hook_name in _HOOK_CALL_IDENTITY_FIELDS:
        return _hook_call_identity(kwargs, hook_name) or object()
    session_id = kwargs.get("session_id")
    if "tool_name" in kwargs or "tool_call_id" in kwargs:  # one turn runs many tool calls
        call_id = kwargs.get("tool_call_id")
    else:
        call_id = _hook_call_identity(kwargs, hook_name)
    if isinstance(session_id, str) and session_id and isinstance(call_id, str) and call_id:
        return session_id, call_id
    return object()


def _fails_closed(hook_name: str, callback: Callable) -> bool:
    return hook_name in _HOOK_TIMEOUT_FAIL_CLOSED_HOOKS and not (
        isinstance(callback, SdkCallback) and callback.hook.phase == "observe"
    )


def _hook_uses_callback_timeout(hook_name: str, timeout: float) -> bool:
    """Whether *hook_name* should run under the non-blocking timeout path."""
    if timeout <= 0 or hook_name in _HOOK_CALLER_THREAD_HOOKS:
        return False
    return hook_name in _HOOK_TIMEOUT_BOUNDED_HOOKS or hook_name in _HOOK_TIMEOUT_FAIL_CLOSED_HOOKS


# Allow three speculative workers across simultaneous emissions, in addition to each
# caller's ordinary serial worker. Never wait for a permit (callbacks can emit hooks).
# The worker, not the collector, owns its permit until it actually exits.
_PARALLEL_HOOK_WIDTH = 4
_PARALLEL_HOOK_LOCK = threading.Lock()
_PARALLEL_HOOK_EXTRAS: set[_HookLaunch] = set()


@dataclass(slots=True, eq=False)
class _HookLaunch:
    """The reservation itself identifies the owner, even if admission is interrupted."""

    deadline: float = 0.0
    started: bool = False
    finished: Optional[float] = None
    cancelled: bool = False

    def reserve_extra(self) -> bool:
        # Record the owner and consume capacity in one operation. An interrupt
        # between a semaphore acquire and recording its owner would leak a slot.
        with _PARALLEL_HOOK_LOCK:
            if len(_PARALLEL_HOOK_EXTRAS) >= _PARALLEL_HOOK_WIDTH - 1:
                return False
            _PARALLEL_HOOK_EXTRAS.add(self)
            return True

    def release_extra(self) -> None:
        # Startup cleanup and an already-created daemon can both reach this.
        with _PARALLEL_HOOK_LOCK:
            _PARALLEL_HOOK_EXTRAS.discard(self)


@dataclass(slots=True)
class _PendingHook:
    callback: Callable
    payload: dict[str, Any]
    launch: _HookLaunch
    collect: Optional[Callable[[], Any]] = None
    error: Optional[BaseException] = None


def _parallel_hook_eligible(delivery: Delivery, timeout: float) -> bool:
    """Whether *delivery* is a plain pass over at least two native callbacks and the operator opted
    in. The config read is last: the serial path pays nothing when a structural check says no."""
    if len(delivery.callbacks) < 2 or delivery.field or delivery.name not in _BOUNDED_OBSERVER_HOOKS:
        return False
    if delivery.name in _HOOK_TIMEOUT_FAIL_CLOSED_HOOKS or delivery.name in _TRANSFORM_FIELDS:
        return False
    if not _hook_uses_callback_timeout(delivery.name, timeout):
        return False
    if any(isinstance(cb, SdkCallback) for cb in delivery.callbacks):
        return False
    # Two registrations of the same object share a running gate on this call.
    if len({id(cb) for cb in delivery.callbacks}) < len(delivery.callbacks):
        return False
    from hermes_cli.plugins import _resolve_parallel_hook_callbacks
    return _resolve_parallel_hook_callbacks()


_PLUGIN_COMMAND_AWAIT_TIMEOUT_SECS = 30.0


def resolve_plugin_command_result(result: Any) -> Any:
    """Resolve a plugin command result, awaiting async handlers: ``asyncio.run`` when no loop is
    running, else a helper thread with its own loop (30s bound so a hung handler cannot wedge the
    terminal)."""
    if not inspect.isawaitable(result):
        return result
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(result)
    outcome: dict[str, Any] = {}
    failure: dict[str, BaseException] = {}
    done = threading.Event()

    def _runner() -> None:
        try:
            outcome["value"] = asyncio.run(result)
        except BaseException as exc:  # pragma: no cover - re-raised below
            failure["exc"] = exc
        finally:
            done.set()

    # copy_context: the helper thread must see the caller's profile/secret scope, else an
    # async hook under a running loop reads the default HERMES_HOME and get_secret raises.
    threading.Thread(target=contextvars.copy_context().run, args=(_runner,),
                     name="hermes-plugin-command-await", daemon=True).start()
    if not done.wait(timeout=_PLUGIN_COMMAND_AWAIT_TIMEOUT_SECS):
        raise TimeoutError("Plugin command async handler did not complete within "
                           f"{_PLUGIN_COMMAND_AWAIT_TIMEOUT_SECS:.0f}s")
    if "exc" in failure:
        raise failure["exc"]
    return outcome.get("value")


class PluginDispatchMixin:
    _system_prompt_sections: dict[str, PluginSystemPromptSection]
    _hooks: dict[str, list[Callable]]
    _middleware: dict[str, list[Callable]]
    _hook_owners: dict[tuple[str, int], str]
    _sweep_finished: bool
    _hook_running_callbacks: dict[tuple, threading.Event]
    _hook_abandoned: dict[tuple, set]
    _hook_timeout_lock: threading.Lock
    _hook_timeout_suppressed_until: dict[tuple, float]
    _hook_timeout_suppression_seconds: float
    _hook_slow_delivery: set[threading.Event]
    _event_idle: threading.Condition
    _event_generation: int
    _unload_generation: int
    _subscriptions: dict
    # ``(generation, kept tables)``, always replaced as one value. The tables (by attribute name) are None except
    # while a forced sweep rebuilds the live ones (:meth:`_callbacks_kept_during_sweep`).
    _sweep_view: tuple[int, Optional[dict[str, dict[str, tuple[Callable, ...]]]]] = (0, None)
    # ``(sweeping thread, generation of its own unload, teardowns)`` while a forced sweep keeps callbacks: what
    # they still need (an SDK activation's services, the plugin host's references) is torn down once it ends.
    _kept_teardown: Optional[tuple[int, int, list[Callable[[], Any]]]] = None

    @contextmanager
    def _callbacks_kept_during_sweep(self, force: bool) -> Iterator[None]:
        """Entered under the discovery lock. A forced sweep empties ``_hooks`` and ``_middleware`` before the
        plugins register again, and delivery does not take that lock, so a call on another thread would find no
        ``pre_tool_call`` guard and run unchecked. Delivery reads a copy of the last complete tables until the
        sweep ends, so a callback can still run after its plugin's ``on_unload``. A first sweep has nothing to
        keep (``_delivery_manager`` waits for it), and a nested sweep leaves the outer one's copy."""
        generation, kept = self._sweep_view
        if not force or not self._sweep_finished or kept is not None:
            yield
            return
        # dict() first: one atomic copy even while a shell-hook sync adds an event without the lock.
        self._sweep_view = (generation + 1, {
            table: {name: tuple(callbacks) for name, callbacks in dict(getattr(self, table)).items()}
            for table in ("_hooks", "_middleware")})
        self._kept_teardown = teardowns = (threading.get_ident(), self._unload_generation + 1, [])
        try:
            yield
        finally:
            self._sweep_view = (generation + 2, None)
            self._kept_teardown = None
            for teardown in teardowns[2]:
                try:
                    teardown()
                except Exception:
                    logger.warning("Plugin teardown after the reload failed", exc_info=True)

    def _after_kept_callbacks(self, teardown: Callable[[], Any]) -> bool:
        """Queue *teardown* of something a kept callback uses for the end of the sweep that keeps it. False when
        the caller has to tear down now, as any unload outside a forced sweep does. Only that sweep's own unload
        queues: it runs on the sweep's thread, is the next unload of everything, and ``_sweep_finished`` is still
        set while it runs. A load that fails later in the sweep, also after a nested one, has no kept callback,
        and the late unload of a timed-out load can outlast the sweep."""
        thread, unload, teardowns = self._kept_teardown or (None, 0, [])
        if thread != threading.get_ident() or unload != self._unload_generation or not self._sweep_finished:
            return False
        teardowns.append(teardown)
        return True

    def _registered_callbacks(self, table: str, name: str) -> tuple[Callable, ...]:
        while True:
            generation, kept = self._sweep_view
            if kept is not None:
                return kept[table].get(name, ())
            callbacks = tuple(getattr(self, table).get(name, ()))
            # A sweep that started since may already have emptied the live table: look again.
            if self._sweep_view[0] == generation:
                return callbacks

    def hook_callbacks(self, hook_name: str) -> tuple[Callable, ...]:
        """What a delivery of *hook_name* runs, also while a forced sweep rebuilds the table."""
        return self._registered_callbacks("_hooks", hook_name)

    def middleware_callbacks(self, kind: str) -> tuple[Callable, ...]:
        """:meth:`hook_callbacks` for middleware *kind*."""
        return self._registered_callbacks("_middleware", kind)

    @staticmethod
    def _hook_callback_kwargs(callback: Callable, payload: dict[str, Any], *,
                              on_uninspectable_all: bool = True) -> dict[str, Any]:
        """The slice of *payload* a callback accepts: everything for ``**kwargs`` callbacks, only declared
        names for narrow legacy signatures. One that cannot be introspected gets everything, or nothing
        with ``on_uninspectable_all=False``."""
        try:
            parameters = inspect.signature(callback).parameters
        except (TypeError, ValueError):
            return dict(payload) if on_uninspectable_all else {}  # no introspectable signature
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
            return dict(payload)
        keyword_kinds = {inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY}
        return {
            name: value for name, value in payload.items()
            if name in parameters and parameters[name].kind in keyword_kinds
        }

    def _invoke_hook_callback(
        self, callback: Callable, payload: dict[str, Any], launch: Optional[_HookLaunch] = None,
    ) -> Any:
        """Invoke a hook while withholding additive fields from narrow legacy callbacks.

        An ``async def`` callback returns a coroutine; resolve it the way plugin slash commands
        are (loop-safe), otherwise the bare coroutine object is appended to the results and the
        plugin's body never runs (#12449).
        """
        if launch is not None and (launch.cancelled or time.monotonic() >= launch.deadline):
            return _HOOK_SKIPPED
        arguments = self._hook_callback_kwargs(callback, payload)
        if launch is not None:
            # Even signature inspection may block. Serialize final admission with expiry,
            # never the callback itself, so a delayed worker cannot run an abandoned call.
            with self._hook_timeout_lock:
                if launch.cancelled or time.monotonic() >= launch.deadline:
                    launch.cancelled = True
                    return _HOOK_SKIPPED
                launch.started = True
        return resolve_plugin_command_result(callback(**arguments))

    def invoke_hook(self, hook_name: str, **kwargs: Any) -> list[Any]:
        """Call all callbacks for *hook_name*; return their non-``None`` results.

        Payloads evolve additively: ``**kwargs`` callbacks get everything, narrow signatures only
        what they declare. Each callback is isolated. Bounded hooks and ``pre_tool_call`` run under
        ``plugins.hook_callback_timeout`` (worker abandoned, never joined); ``pre_tool_call`` fails
        closed with a block directive, others skip. ``_HOOK_CALLER_THREAD_HOOKS`` always run on the
        caller thread. ``pre_llm_call`` may return ``{"context": "..."}`` (or a str) to inject, or
        ``{"action": "block", "message": "..."}`` to end the turn before any inference request.
        """
        from agent.safe_worker_policy import safe_worker_enabled

        if safe_worker_enabled():
            return []
        # Gateway platform events define event-local envelopes; a bus-wide version here would turn
        # unrelated adapter payloads into one monolithic compatibility contract.
        if hook_name != "gateway_platform_event":
            kwargs.setdefault("telemetry_schema_version", OBSERVER_SCHEMA_VERSION)
        return self._run_hook_callbacks(Delivery(hook_name, self.hook_callbacks(hook_name), kwargs))

    def _tracked_hook_owner(self, hook_name: str, cb: Callable) -> Optional[str]:
        """Return the owning plugin id recorded by :meth:`track_hook`, or ``None`` if untracked."""
        owners = getattr(self, "_hook_owners", None)
        if not isinstance(owners, dict):
            return None
        owner = owners.get((hook_name, id(cb)))
        return owner if isinstance(owner, str) and owner else None

    def _hook_owner_label(self, hook_name: str, cb: Callable) -> str:
        """Real owning plugin id for logs; falls back to unwrapped callback module for untracked callbacks."""
        owner = self._tracked_hook_owner(hook_name, cb)
        if owner is not None:
            return owner
        module = getattr(_unwrap_callback(cb), "__module__", None)
        return module if isinstance(module, str) and module else "unknown plugin"

    def _pre_tool_call_timeout_block_message(self, hook_name: str, cb: Callable) -> str:
        """Fail-closed timeout/skip block message, naming the offending plugin when tracked."""
        owner = self._tracked_hook_owner(hook_name, cb)
        if owner is not None:
            return (
                f"{hook_name} plugin '{owner}' timed out or is still running "
                f"(disable or fix plugin '{owner}' if tools remain blocked)"
            )
        return _PRE_TOOL_CALL_TIMEOUT_BLOCK_MESSAGE

    def _run_hook_callbacks(self, delivery: Delivery, failed: Optional[list] = None) -> list[Any]:
        """Never read ahead on a staged delivery: accepting one answer can change the next call."""
        from hermes_cli.plugins import _resolve_hook_callback_timeout
        timeout = _resolve_hook_callback_timeout()
        if _parallel_hook_eligible(delivery, timeout):
            self._run_hook_callbacks_parallel(delivery, failed, timeout)
        else:
            bounded = timeout if _hook_uses_callback_timeout(delivery.name, timeout) else None
            for cb, kwargs in delivery.calls():
                self._deliver_hook_callback(delivery, cb, kwargs, failed, bounded)
        return delivery.results

    def _deliver_hook_callback(
        self, delivery: Delivery, cb: Callable, kwargs: dict[str, Any], failed: Optional[list],
        timeout: Optional[float], pending: Optional[_PendingHook] = None,
    ) -> None:
        """Accept on the caller thread: SDK edits can fail just like the callback itself."""
        hook_name = delivery.name
        results = delivery.results
        fail_closed = _fails_closed(hook_name, cb)
        try:
            if timeout is None:
                ret = self._invoke_hook_callback(cb, kwargs)
            else:
                if pending is not None and pending.error is not None:
                    raise pending.error
                collect = (pending.collect if pending is not None else
                           self._start_hook_callback(hook_name, cb, kwargs, timeout))
                ret = collect() if collect is not None else _HOOK_SKIPPED
                if ret is _HOOK_SKIPPED:
                    if failed is not None:
                        failed.append(cb)
                    if fail_closed:
                        results.append({
                            "action": "block",
                            "message": self._pre_tool_call_timeout_block_message(hook_name, cb),
                        })
                    return
            delivery.accept(cb, ret)
        except (Exception, SystemExit) as exc:  # health: allow BLE001 -- isolate each plugin, including SDK edit processing
            self._report_hook_failure(hook_name, cb, kwargs, exc)
            delivery.refuse_uninspectable(cb, exc, self._tracked_hook_owner(hook_name, cb))
            if failed is not None:
                failed.append(cb)
            if fail_closed:
                results.append(_policy_error_block_directive(
                    hook_name, cb, exc, owner=self._tracked_hook_owner(hook_name, cb)))

    def _run_hook_callbacks_parallel(self, delivery: Delivery, failed: Optional[list], timeout: float) -> None:
        """Start bounded workers directly; drain a full window before admitting more."""
        pending: list[_PendingHook] = []

        def drain() -> None:
            for call in pending:
                self._deliver_hook_callback(delivery, call.callback, call.payload, failed, timeout, call)
            pending.clear()

        try:
            for cb, kwargs in delivery.calls():
                launch = _HookLaunch()
                call = _PendingHook(cb, kwargs, launch)
                try:
                    if pending and (len(pending) == _PARALLEL_HOOK_WIDTH or not launch.reserve_extra()):
                        drain()
                    launch.deadline = time.monotonic() + timeout
                    pending.append(call)
                    try:
                        call.collect = self._start_hook_callback(delivery.name, cb, kwargs, timeout, launch)
                    except (Exception, SystemExit) as exc:  # health: allow BLE001 -- settle errors in registration order
                        call.error = exc
                finally:
                    if call.collect is None:
                        with self._hook_timeout_lock:
                            if not launch.started:
                                launch.cancelled = True
                                launch.release_extra()
            drain()
        finally:
            if pending:  # interrupted collection: do not join siblings or let deferred bodies start
                with self._hook_timeout_lock:
                    for call in pending:
                        if not call.launch.started:
                            call.launch.cancelled = True

    def _report_hook_failure(
        self, hook_name: str, cb: Callable, kwargs: dict[str, Any], exc: BaseException, *, surface: str = "Hook"
    ) -> None:
        """One WARNING per distinct (hook, callback, error); identical repeats at DEBUG.

        A callback whose signature names a parameter the hook never sends (``tool_data`` instead
        of ``tool_name``/``args``) fails identically on every tool call — ~1700 WARNING lines an
        hour that bury real signals (#111922). The first report names the fields the hook does
        provide so the plugin author can fix the signature. The key names the callback by
        module/qualname (not ``id()``, which CPython recycles across plugin reloads) and
        truncates the message so a hook that embeds tool args in its error cannot grow the set
        per call; the set is cleared on unload alongside the timeout-suppression map.
        """
        callback_name = _hook_callback_name(cb)
        target = _unwrap_callback(cb)
        owner = self._tracked_hook_owner(hook_name, cb) if surface == "Hook" else None
        plugin_part = f" (plugin '{owner}')" if owner else ""
        key = (hook_name, owner or getattr(target, "__module__", ""), getattr(target, "__qualname__", callback_name),
               type(exc).__name__, str(exc)[:200])
        if key in self._hook_failures_reported:
            logger.debug("%s '%s' callback %s%s raised again: %s", surface, hook_name, callback_name, plugin_part, exc)
            return
        self._hook_failures_reported.add(key)
        logger.warning(
            "%s '%s' callback %s%s raised: %s (%s provides: %s; identical failures are logged at DEBUG from now on)",
            surface, hook_name, callback_name, plugin_part, exc, surface.lower(),
            ", ".join(sorted(kwargs)) or "no fields")

    def _release_hook_worker(
        self, gate_key: tuple, token: threading.Event, launch: Optional[_HookLaunch], *, startup_failed: bool = False,
    ) -> None:
        """Release only our own gate, including on failure to start the worker."""
        # Only the worker publishes completion, after storing its result or
        # exception. Contention on the bookkeeping lock must not erase a result
        # that met the deadline. The slot stays owned until cleanup below.
        if launch is not None and not startup_failed:
            launch.finished = time.monotonic()
        with self._hook_timeout_lock:
            if launch is not None:
                if startup_failed and launch.started:
                    return  # the body is already running and owns cleanup
                if startup_failed:
                    launch.cancelled = True
                launch.release_extra()
            self._hook_slow_delivery.discard(token)
            if self._hook_running_callbacks.get(gate_key) is not token:
                return
            self._hook_running_callbacks.pop(gate_key, None)
            suppression_key = gate_key[:2]
            abandoned = self._hook_abandoned.get(suppression_key)
            if abandoned is not None:
                abandoned.discard(gate_key)
                if not abandoned:
                    self._hook_abandoned.pop(suppression_key, None)

    def _start_hook_callback(
        self, hook_name: str, cb: Callable, kwargs: dict[str, Any], timeout: float,
        launch: Optional[_HookLaunch] = None,
    ) -> Optional[Callable[[], Any]]:
        """Start the bounded daemon and return its collector, or None for a skipped callback.

        Only an eligible native fan-out has concurrent deadlines. The serial SDK path
        still grants the plugin its full timeout once delivery of the event finishes.
        """
        callback_name = _hook_callback_name(cb)
        owner_label = self._hook_owner_label(hook_name, cb)
        # Suppression is a fact about the CALLBACK — a hung one must keep its back-off —
        # so that key stays coarse. The gate must instead tell CONCURRENT CALLS apart.
        suppression_key = (hook_name, id(cb))
        token = threading.Event()  # set once the plugin has its event
        if isinstance(cb, SdkCallback):
            gate_key = (*suppression_key, _sdk_call_identity(kwargs, hook_name))
        else:
            gate_key = (*suppression_key, _hook_call_identity(kwargs, hook_name))
            token.set()

        def _claim_gate() -> bool:
            with self._hook_timeout_lock:
                suppressed_until = self._hook_timeout_suppressed_until.get(suppression_key)
                self._refuse_behind_slow_delivery(suppression_key, gate_key, suppressed_until)
                if (gate_key in self._hook_running_callbacks
                        or (suppressed_until is not None and suppressed_until > time.monotonic())):
                    logger.warning(
                        "Hook '%s' callback %s (plugin '%s') skipped after previous "
                        "timeout or while still running", hook_name, callback_name, owner_label)
                    return False
                # Workers abandoned on timeout still hold threads. Once the suppression window has
                # passed, a fresh call id may start a new worker (a hung guard must not fail every
                # later tool call closed until restart, #105223), but only up to a small cap per
                # callback — expiring the bookkeeping while the hung worker lives must not leak a
                # thread per call (#98382). At the cap the callback keeps being skipped (fail-closed
                # for pre_tool_call) until one of its workers finishes and releases its slot.
                abandoned = self._hook_abandoned.get(suppression_key)
                if abandoned and len(abandoned) >= _HOOK_MAX_ABANDONED_WORKERS:
                    logger.warning(
                        "Hook '%s' callback %s (plugin '%s') skipped: %d abandoned worker(s) still running — "
                        "the plugin is hung; fix or disable it (retried when a worker finishes)",
                        hook_name, callback_name, owner_label, len(abandoned))
                    return False
                if suppressed_until is not None:
                    self._hook_timeout_suppressed_until.pop(suppression_key, None)
                self._hook_running_callbacks[gate_key] = token
                return True

        done = threading.Event()
        outcome: dict[str, Any] = {}
        failure: dict[str, BaseException] = {}

        def _runner() -> None:
            try:
                on_event_delivered.set(token.set)
                outcome["value"] = self._invoke_hook_callback(cb, kwargs, launch)
            except BaseException as exc:  # health: allow BLE001 -- the collector re-raises this on the calling thread
                failure["exc"] = exc
            finally:
                self._release_hook_worker(gate_key, token, launch)
                done.set()
                token.set()

        def _collect() -> Any:
            delivered = token.wait(timeout=max(timeout, _HOOK_CALLBACK_TIMEOUT_SECS))
            if launch is None:
                completed = delivered and done.wait(timeout=timeout)
            else:
                completed = self._wait_for_launch(launch, done)
            if not completed:  # abandon, never join (#6622)
                with self._hook_timeout_lock:
                    if delivered and (launch is None or launch.started):
                        self._hook_timeout_suppressed_until[suppression_key] = (
                            time.monotonic() + self._hook_timeout_suppression_seconds)
                    # The worker may have finished (and released its token) between the wait
                    # expiring and this lock; recording it as abandoned then would block the
                    # callback for that call id until reload with no thread behind it.
                    if self._hook_running_callbacks.get(gate_key) is token:
                        self._hook_abandoned.setdefault(suppression_key, set()).add(gate_key)
                        if not delivered:
                            self._hook_slow_delivery.add(token)
                if not delivered:
                    raise UninspectableEvent(_SLOW_DELIVERY)
                if launch is not None and not launch.started:
                    logger.warning(
                        "Hook '%s' callback %s (plugin '%s') expired before invocation — skipping",
                        hook_name, callback_name, owner_label)
                    return _HOOK_SKIPPED
                logger.warning(
                    "Hook '%s' callback %s (plugin '%s') timed out after %gs — skipping",
                    hook_name, callback_name, owner_label, timeout)
                return _HOOK_SKIPPED
            if "exc" in failure:
                raise failure["exc"]
            return outcome.get("value")

        try:
            if not _claim_gate():
                return None
            spawn_context_thread(_runner, name=f"hermes-hook-{callback_name}"[:40], daemon=True).start()
        except BaseException as exc:
            self._release_hook_worker(gate_key, token, launch, startup_failed=True)
            if not isinstance(exc, (RuntimeError, OSError)):
                raise
            logger.warning(
                "Hook '%s' callback %s (plugin '%s') worker failed to start: %s — skipping",
                hook_name, callback_name, owner_label, exc)
            return None
        return _collect

    def _wait_for_launch(self, launch: _HookLaunch, done: threading.Event) -> bool:
        """Registration-order collection must not extend a later worker's budget."""
        done.wait(timeout=max(0.0, launch.deadline - time.monotonic()))
        with self._hook_timeout_lock:
            if launch.finished is not None and launch.finished < launch.deadline:
                return True
            if not launch.started:
                launch.cancelled = True
            return False

    def _refuse_behind_slow_delivery(
        self, suppression_key: tuple, gate_key: tuple, suppressed_until: Optional[float]
    ) -> None:
        """Raise, rather than skip, when what stands in the way is an event Hermes is still delivering, or
        delivered too late: the plugin did nothing wrong, so its guard must not be passed over. Call with
        the timeout lock held."""
        if suppressed_until is not None and suppressed_until > time.monotonic():
            return
        abandoned = self._hook_abandoned.get(suppression_key, ())
        if gate_key not in self._hook_running_callbacks and len(abandoned) < _HOOK_MAX_ABANDONED_WORKERS:
            return
        workers = (self._hook_running_callbacks.get(key) for key in (gate_key, *abandoned))
        if any(token is not None and (token in self._hook_slow_delivery or not token.is_set()) for token in workers):
            raise UninspectableEvent(_SLOW_DELIVERY)

    def _subscribe_event(self, owner: str, event: str, callback: Callable) -> None:
        """Add an owner-tagged event subscription in registration order."""
        if not callable(callback):
            raise TypeError("Event subscriber callback must be callable")
        with self._event_lock:
            self._subscriptions.setdefault(event, []).append(_EventSubscription(owner, callback))

    def _remove_plugin_subscriptions(self, owner: str) -> int:
        """Remove every subscription owned by *owner*; return the count. Queued envelopes re-check
        membership per callback, so this also cancels already-snapshotted deliveries.

        TODO(#64229): when the central plugin ownership ledger / registration handles land, route this
        owner-tagged bookkeeping through that ledger so per-plugin unload cancels event subscriptions
        alongside every other registration surface. This method is the integration seam.
        """
        removed = 0
        with self._event_lock:
            for event in list(self._subscriptions):
                entries = self._subscriptions[event]
                retained = [entry for entry in entries if entry.owner != owner]
                removed += len(entries) - len(retained)
                if retained:
                    self._subscriptions[event] = retained
                else:
                    del self._subscriptions[event]
        return removed

    def _ensure_event_worker_locked(self) -> None:
        worker = self._event_worker
        if worker is not None and worker.is_alive():
            return
        worker = threading.Thread(
            target=self._event_worker_loop, args=(self._event_queue,), name="hermes-plugin-events",
            daemon=True,
        )
        self._event_worker = worker
        worker.start()

    def _stop_event_worker(self) -> None:
        """End the event worker and drop what still waits in its queue; a later event starts a new one."""
        with self._event_idle:
            worker, dispatch_queue = self._event_worker, self._event_queue
            self._event_worker, self._event_queue = None, queue.Queue(maxsize=_EVENT_PENDING_CAP)
            self._subscriptions.clear()
            self._event_generation += 1
            self._event_pending_by_generation = {self._event_generation: 0}
            self._event_idle.notify_all()
        if worker is None:
            return
        while True:
            try:
                dispatch_queue.put_nowait(_EVENT_WORKER_STOP)
                return
            except queue.Full:
                with suppress(queue.Empty):
                    dispatch_queue.get_nowait()

    def _event_worker_loop(self, dispatch_queue: queue.Queue[Any]) -> None:
        while True:
            item = dispatch_queue.get()
            try:
                if item is _EVENT_WORKER_STOP:
                    return
                self._deliver_event(item)
            finally:
                if item is not _EVENT_WORKER_STOP:
                    self._mark_event_done(item.generation)
                dispatch_queue.task_done()
            del item  # waiting for the next event must not pin this one's payload

    def _mark_event_done(self, generation: int) -> None:
        with self._event_idle:
            pending = self._event_pending_by_generation.get(generation, 0)
            if pending > 0:
                self._event_pending_by_generation[generation] = pending - 1
            self._event_idle.notify_all()

    def _deliver_event(self, item: _QueuedPluginEvent) -> None:
        """Deliver one queued event on the host-owned worker thread."""
        with self._event_lock:
            if item.generation != self._event_generation:
                return
        previous_depth = getattr(self._emit_depth, "value", 0)
        self._emit_depth.value = item.depth
        try:
            for subscription in item.subscriptions:
                with self._event_lock:
                    if item.generation != self._event_generation:
                        break
                    # Owner unload may have removed this entry after the event was queued.
                    if not any(cur is subscription for cur in self._subscriptions.get(item.event, [])):
                        continue
                callback = subscription.callback
                try:
                    # Fresh deep copy per subscriber: no callback can mutate what the next sees.
                    resolve_plugin_command_result(
                        item.context.copy().run(callback, **copy.deepcopy(item.payload)))
                except (Exception, SystemExit) as exc:
                    # A subscriber that fails identically on every emit is reported once (#111922).
                    self._report_hook_failure(item.event, callback, item.payload, exc, surface="Event")
        finally:
            self._emit_depth.value = previous_depth

    def _wait_for_event_dispatch(self, timeout: float = 2.0) -> bool:
        """Wait for the current event generation to become idle (test helper)."""
        with self._event_idle:
            generation = self._event_generation
            return self._event_idle.wait_for(
                lambda: self._event_pending_by_generation.get(generation, 0) == 0, timeout=timeout)

    def _dispatch_event(self, event: str, payload: dict[str, Any]) -> int:
        """Queue *event* without blocking; return the subscriber count scheduled. Pending work is
        bounded per generation so a blocking subscriber costs one worker and later emits drop."""
        depth = getattr(self._emit_depth, "value", 0)
        if depth >= _EVENT_EMIT_DEPTH_CAP:
            logger.warning(
                "Event bus recursion cap (%d) exceeded while dispatching '%s' "
                "— dropping this emit to prevent an infinite loop", _EVENT_EMIT_DEPTH_CAP, event)
            return 0
        budget_msg = "Event bus pending budget (%d) exhausted while dispatching '%s' — dropping this emit"
        with self._event_lock:
            subscriptions = tuple(self._subscriptions.get(event, []))
            if not subscriptions:
                return 0
            generation = self._event_generation
            pending = self._event_pending_by_generation.get(generation, 0)
            if pending >= _EVENT_PENDING_CAP:
                logger.warning(budget_msg, _EVENT_PENDING_CAP, event)
                return 0
            item = _QueuedPluginEvent(
                event=event, payload=dict(payload), subscriptions=subscriptions, depth=depth + 1,
                generation=generation, context=contextvars.copy_context())
            try:
                self._event_queue.put_nowait(item)
            except queue.Full:
                logger.warning(budget_msg, _EVENT_PENDING_CAP, event)
                return 0
            self._event_pending_by_generation[generation] = pending + 1
            self._ensure_event_worker_locked()
            return len(subscriptions)

    def has_hook(self, hook_name: str) -> bool:
        """Return True when at least one callback is registered for a hook."""
        from agent.safe_worker_policy import safe_worker_enabled

        if safe_worker_enabled():
            return False
        return bool(self.hook_callbacks(hook_name))

    def track_hook(self, context: Any, hook_name: str, callback: Callable, *, hold_stream: bool = False):
        """Register ``callback`` for ``hook_name`` on behalf of ``context`` (unknown names warn but are
        still stored). ``hold_stream=True`` on ``transform_llm_output`` declares the rewrite must reach
        the user first, so this profile's replies are not streamed (:meth:`holds_stream`)."""
        from hermes_cli.plugins import VALID_HOOKS

        if hook_name == "llm_http_response" and inspect.iscoroutinefunction(callback):
            raise TypeError("llm_http_response callbacks must be synchronous and nonblocking")
        handle = context._track_callback("hook", hook_name, callback, self._hooks, VALID_HOOKS)
        plugin_id = getattr(context, "plugin_id", None)
        manifest_name = getattr(getattr(context, "manifest", None), "name", None)
        owner = plugin_id if isinstance(plugin_id, str) and plugin_id else (
            manifest_name if isinstance(manifest_name, str) and manifest_name else None
        )
        if owner is not None:
            self._hook_owners[(hook_name, id(callback))] = owner
        if hold_stream and hook_name != STREAM_HOLDING_HOOK:
            logger.warning("Plugin '%s' set hold_stream on '%s'; only %s rewrites the reply, ignored",
                           context.manifest.name, hook_name, STREAM_HOLDING_HOOK)
        else:
            handle.hold_stream = hold_stream
        return handle

    def holds_stream(self) -> bool:
        """True while a loaded plugin's ``transform_llm_output`` registration declared ``hold_stream``.
        Read under the discovery lock: a reload empties the ledger before plugins re-register, and a
        turn deciding in that window would stream text the plugin must rewrite first."""
        with self._discovery_lock:
            return any(r.hold_stream for owned in self._ownership_ledger.values() for r in owned)

    def held_transforms(self) -> tuple[Callable, ...]:
        """The ``transform_llm_output`` callbacks a turn that holds its stream must run, captured with
        the hold decision under the discovery lock; ``()`` when nothing holds. A reload during the turn
        empties ``_hooks`` before plugins re-register, so the held turn keeps the set it started with
        (:meth:`run_held_transforms`)."""
        with self._discovery_lock:
            if not any(r.hold_stream for owned in self._ownership_ledger.values() for r in owned):
                return ()
            return tuple(self._hooks.get(STREAM_HOLDING_HOOK, []))

    def run_held_transforms(self, callbacks: tuple[Callable, ...], **kwargs: Any) -> tuple[Optional[str], bool]:
        """An SDK holder composes rewrites. Native-only holders keep the first nonempty
        answer. A failed holding SDK edit withholds the reply even if another hook succeeded."""
        from agent.safe_worker_policy import safe_worker_enabled

        if safe_worker_enabled():
            return None, False
        kwargs.setdefault("telemetry_schema_version", OBSERVER_SCHEMA_VERSION)
        failed: list = []
        delivery = Delivery(STREAM_HOLDING_HOOK, callbacks, kwargs, held=True)
        results = self._run_hook_callbacks(delivery, failed)
        if any(isinstance(cb, SdkCallback) and getattr(cb, "hold_stream", False) for cb in failed):
            return None, True
        for ret in results:
            if isinstance(ret, str) and ret:
                return ret, False
        return None, bool(failed)

    async def ainvoke_hook(self, hook_name: str, **kwargs: Any) -> list[Any]:
        """:meth:`invoke_hook` for callers that are already on an event loop.

        Same payload narrowing, per-callback isolation and result contract. The difference is
        where an ``async def`` callback runs: here it is awaited on the caller's own loop, so a
        callback that awaits anything scheduled on that loop can make progress. Through the
        sync path it runs on a helper thread while the caller blocks in ``done.wait()`` — on the
        gateway that stalls the whole event loop for the callback's duration. Sync callbacks
        run inline. Bounded hooks keep ``plugins.hook_callback_timeout`` via ``asyncio.wait_for``
        (the coroutine is cancelled, not abandoned); a timed-out ``pre_tool_call`` fails closed.
        """
        from hermes_cli.plugins import _resolve_hook_callback_timeout
        if hook_name != "gateway_platform_event":
            kwargs.setdefault("telemetry_schema_version", OBSERVER_SCHEMA_VERSION)
        delivery = Delivery(hook_name, self.hook_callbacks(hook_name), kwargs)
        results = delivery.results
        timeout = _resolve_hook_callback_timeout()
        use_timeout = _hook_uses_callback_timeout(hook_name, timeout)
        for cb, kwargs in delivery.calls():
            fail_closed = _fails_closed(hook_name, cb)
            callback_name = _hook_callback_name(cb)
            try:
                ret = cb(**self._hook_callback_kwargs(cb, kwargs))
                if inspect.isawaitable(ret):
                    ret = await (asyncio.wait_for(ret, timeout) if use_timeout else ret)
                delivery.accept(cb, ret)
            except TimeoutError:
                logger.warning(
                    "Hook '%s' callback %s (plugin '%s') timed out after %.0fs",
                    hook_name, callback_name, self._hook_owner_label(hook_name, cb), timeout)
                if fail_closed:  # policy hook: fail closed with a block directive
                    results.append({
                        "action": "block",
                        "message": self._pre_tool_call_timeout_block_message(hook_name, cb),
                    })
            except (Exception, SystemExit) as exc:
                # Same isolation + failure contract as the sync path (#111922 warn-once, #109624
                # a raising policy guard fails closed).
                self._report_hook_failure(hook_name, cb, kwargs, exc)
                delivery.refuse_uninspectable(cb, exc, self._tracked_hook_owner(hook_name, cb))
                if fail_closed:
                    results.append(_policy_error_block_directive(
                        hook_name, cb, exc, owner=self._tracked_hook_owner(hook_name, cb)))
        return results

    def iter_hook_callbacks(self, hook_name: str) -> tuple[Callable, ...]:
        """Return a stable snapshot of callbacks registered for a hook."""
        from agent.safe_worker_policy import safe_worker_enabled

        if safe_worker_enabled():
            return ()
        return self.hook_callbacks(hook_name)

    def render_system_prompt_sections(
        self, session_info: Mapping[str, Any], context_length: Optional[int] = None
    ) -> list[RenderedPluginSystemPromptSection]:
        """Render all registered sections in ID order and fail open. One that does not fit leaves a stub
        naming its saved file; the largest give way first, so a big section never displaces small ones."""
        from agent.safe_worker_policy import safe_worker_enabled

        if safe_worker_enabled():
            return []
        sections: list[PluginSystemPromptSection] = [
            section for _id, section in sorted(self._system_prompt_sections.items())]
        if not sections:
            return []
        frozen_info = types.MappingProxyType(dict(session_info))
        rendered: dict[str, RenderedPluginSystemPromptSection] = {}
        whole: list[PluginSystemPromptSection] = []  # still shown in full

        def _place(section: PluginSystemPromptSection, content: str) -> None:
            rendered[section.id] = RenderedPluginSystemPromptSection(
                id=section.id, content=content, position=section.position, plugin=section.plugin)

        def _stub(section: PluginSystemPromptSection, text: str, limit: int) -> None:
            stub = _section_stub(section, text, limit)
            logger.warning("Plugin system prompt section %s (%s) does not fit (%d > %d characters); the prompt "
                           "names its saved file instead", section.id, section.plugin, len(text), limit)
            _place(section, stub)

        for section in sections:
            text = self._render_prompt_section_text(section, frozen_info)
            if text is None:
                continue
            if section.max_chars is not None and len(text) > section.max_chars:
                _stub(section, text, section.max_chars)
            else:
                _place(section, text)
                whole.append(section)
        limit = system_prompt_sections_limit(context_length)
        for section in sorted(whole, key=lambda item: (-len(rendered[item.id].content), item.id)):
            if (len(rendered[section.id].content) < _SECTION_STUB_CHARS
                    or len(format_system_prompt_sections(list(rendered.values()))) <= limit):
                break
            _stub(section, rendered[section.id].content, limit)
        for item in rendered.values():
            logger.info("Session plugin prompt section: id=%s plugin=%s position=%s chars=%d", item.id,
                        item.plugin, item.position, len(item.content))
        return list(rendered.values())

    @staticmethod
    def _render_prompt_section_text(
        section: PluginSystemPromptSection, frozen_info: Mapping[str, Any]
    ) -> Optional[str]:
        """Evaluate one section; return its stripped text or None (with a warning) when skipped."""
        def _skip(detail: str, *args: Any) -> None:
            logger.warning(
                "Plugin system prompt section %s (%s) " + detail, section.id, section.plugin, *args)

        try:
            value = section.content(frozen_info) if callable(section.content) else section.content
        except (Exception, SystemExit) as exc:
            _skip("raised and was skipped: %s", exc)
            return None
        if not isinstance(value, str):
            _skip("returned %s, not str; skipped", type(value).__name__)
            return None
        text = value.strip()
        if not text:
            return None
        if PLUGIN_SECTIONS_START in text or PLUGIN_SECTIONS_END in text:
            _skip("contained a reserved persistence marker and was skipped")
            return None
        return text

    def has_middleware(self, kind: str) -> bool:
        """Return True when at least one callback is registered for middleware."""
        from agent.safe_worker_policy import safe_worker_enabled

        if safe_worker_enabled():
            return False
        return bool(self.middleware_callbacks(kind))

    def invoke_middleware(
        self, kind: str, *, _payload_key: Optional[str] = None, **kwargs: Any
    ) -> list[Any]:
        """Call middleware callbacks for *kind* (each isolated); return non-``None`` results.

        Request middleware passes ``_payload_key``: a dict returned under it becomes the payload the
        next callback sees, so rewrites compose, and each callback gets its own copy of the payload and
        of ``original_<key>`` so an in-place edit cannot leak.
        """
        from agent.safe_worker_policy import safe_worker_enabled
        from hermes_cli.middleware import RequestBlocked, SdkMiddlewareError, _safe_copy

        if safe_worker_enabled():
            return []
        results: list[Any] = []
        for cb in self.middleware_callbacks(kind):
            call_kwargs = kwargs
            if _payload_key:
                original_key = "original_" + _payload_key
                call_kwargs = {**kwargs, _payload_key: _safe_copy(kwargs[_payload_key]),
                               original_key: _safe_copy(kwargs[original_key])}
            try:
                ret = cb(**self._hook_callback_kwargs(cb, call_kwargs))  # narrow signatures, as hooks
                if ret is not None:
                    results.append(ret)
                    if _payload_key and isinstance(ret, dict) and isinstance(ret.get(_payload_key), dict):
                        kwargs[_payload_key] = ret[_payload_key]
            except RequestBlocked:
                raise
            except SdkMiddlewareError as exc:  # an SDK plugin could not judge this payload: refuse it
                self._report_hook_failure(kind, cb, kwargs, exc, surface="Middleware")
                raise
            except (Exception, SystemExit) as exc:
                # Runs once per tool call like a hook, so a mis-declared callback floods identically.
                self._report_hook_failure(kind, cb, kwargs, exc, surface="Middleware")
        return results
