"""Registry for delegated-loop conversation runtimes.

A delegated-loop runtime (such as the built-in ``codex_app_server`` runtime or a
plugin-supplied runtime) executes a full conversation turn externally — owning
its own model/tool loop and projecting live events back into Hermes callbacks
and transcript rows.

This module provides the typed specification (:class:`DelegatedRuntimeSpec`) and
thread-safe registry queried by Hermes core call sites (API-mode resolution,
conversation turn dispatch, fallback recovery, compaction gates, background
review, and agent teardown) without coupling core to any specific plugin.
"""

from __future__ import annotations

import itertools
import logging
import threading
from dataclasses import dataclass
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DelegatedRuntimeSpec:
    """Immutable descriptor for a delegated-loop turn runtime.

    Attributes:
        api_mode: Unique ``api_mode`` identifier routed to this runtime.
        run_turn: Turn entrypoint matching ``run_codex_app_server_turn``'s
            signature: ``(agent, *, user_message, original_user_message,
            messages, effective_task_id, should_review_memory=False,
            turn_id=None) -> dict[str, Any]``.
        activate_fallback: Optional callback ``(agent, result) -> bool``.
            When it returns ``True``, the conversation loop retries the same
            turn on the fallback provider/model/api_mode.
        owns_authoritative_thread: Whether the external runtime owns the
            authoritative conversation thread (Hermes's local transcript is a
            projection).
        supports_hermes_compaction: Whether Hermes's built-in context
            compressor, preflight auto-compaction, and prepared compaction may
            summarize/rewrite messages for this runtime. Defaults to ``False``
            (Hermes compaction is skipped consistently across all compaction
            entry points).
        refuses_checkpoint_required: Whether ``compression.checkpoint_required``
            must fail closed because the runtime compacts its own thread
            without exposing a pre-compaction transcript boundary.
        background_review_fallback_mode: Optional non-delegated ``api_mode``
            used when an unrouted background-review fork inherits the parent's
            runtime (e.g. ``"codex_responses"`` for ``codex_app_server``).
            ``None`` means unrouted background reviews cannot run on this
            runtime and must either be routed via ``auxiliary.background_review``
            or skipped.
        close_session: Optional teardown callback ``(agent) -> None`` invoked
            from ``AIAgent.release_clients()`` and ``AIAgent.close()``. Because
            teardown iterates all registered runtimes, implementations MUST be
            fast, idempotent no-ops when ``agent`` does not hold a session owned
            by this runtime.
        lease_host_id: Optional callback ``(agent) -> str`` supplying the lease
            host id. ``None`` means the envelope uses host id ``"stdio"``.
            The callback must not open a socket. It is not called while the
            spec is constructed.

    Note:
        Delegated runtimes that install interrupt/steer hooks via
        :func:`agent.interrupt_control.register_delegated_interrupt_hooks`
        should always invoke the returned disposer in a ``finally`` block when
        the turn ends.
    """

    api_mode: str
    run_turn: Callable[..., dict[str, Any]]
    activate_fallback: Optional[Callable[[Any, dict[str, Any]], bool]] = None
    owns_authoritative_thread: bool = True
    supports_hermes_compaction: bool = False
    refuses_checkpoint_required: bool = True
    background_review_fallback_mode: Optional[str] = None
    close_session: Optional[Callable[[Any], None]] = None
    lease_host_id: Optional[Callable[[Any], str]] = None

    def __post_init__(self) -> None:
        if not isinstance(self.api_mode, str) or not self.api_mode.strip():
            raise ValueError("DelegatedRuntimeSpec.api_mode must be a non-empty string")
        normalized = self.api_mode.strip().lower()
        if normalized != self.api_mode:
            object.__setattr__(self, "api_mode", normalized)
        if not callable(self.run_turn):
            raise TypeError("DelegatedRuntimeSpec.run_turn must be callable")
        if self.activate_fallback is not None and not callable(self.activate_fallback):
            raise TypeError("DelegatedRuntimeSpec.activate_fallback must be callable or None")
        if self.background_review_fallback_mode is not None:
            if (
                not isinstance(self.background_review_fallback_mode, str)
                or not self.background_review_fallback_mode.strip()
            ):
                raise ValueError(
                    "DelegatedRuntimeSpec.background_review_fallback_mode must be a non-empty string or None"
                )
            object.__setattr__(
                self,
                "background_review_fallback_mode",
                self.background_review_fallback_mode.strip().lower(),
            )
        if self.close_session is not None and not callable(self.close_session):
            raise TypeError("DelegatedRuntimeSpec.close_session must be callable or None")
        if self.lease_host_id is not None and not callable(self.lease_host_id):
            raise TypeError("DelegatedRuntimeSpec.lease_host_id must be callable or None")


class DelegatedRuntimeBinding:
    """One agent's acquisition of a delegated runtime generation.

    The closed-over :class:`DelegatedRuntimeSpec` owns the session (its
    ``close_session`` closer) for the lifetime of this acquisition, independent
    of whether the spec is still published in the discovery registry. The
    disposal receipt is once-only: whichever release path (cache eviction,
    ``close()``, fallback, settle-before-successor) consumes it first runs the
    closer exactly once and detaches the binding from the agent.
    """

    __slots__ = ("_disposed", "_lock", "generation", "spec")

    def __init__(self, spec: DelegatedRuntimeSpec, generation: int) -> None:
        self.spec = spec
        self.generation = generation
        self._lock = threading.Lock()
        self._disposed = False

    @property
    def active(self) -> bool:
        return not self._disposed

    def claim_disposal(self) -> bool:
        """Consume the once-only disposal receipt; the first caller gets True."""
        with self._lock:
            if self._disposed:
                return False
            self._disposed = True
            return True

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return (
            f"DelegatedRuntimeBinding(api_mode={self.spec.api_mode!r}, "
            f"generation={self.generation}, active={self.active})"
        )


_LOCK = threading.RLock()
_REGISTRY: dict[str, DelegatedRuntimeSpec] = {}
# Every api_mode ever published as a delegated runtime (including unregistered
# plugin modes). A mode in this set with no live registration or binding is
# refused explicitly at admission instead of falling through to the generic loop.
_KNOWN_MODES: set[str] = set()
_BINDING_ATTR = "_delegated_runtime_binding"
_SETTLED_ATTR = "_delegated_runtime_settled"
_GENERATION_SEQ = itertools.count(1)
_BUILTIN_API_MODES: frozenset[str] = frozenset({"codex_app_server"})
_CORE_NON_DELEGATED_API_MODES: frozenset[str] = frozenset(
    {"chat_completions", "codex_responses", "anthropic_messages", "bedrock_converse"}
)


def _normalize_mode(api_mode: Any) -> Optional[str]:
    if not isinstance(api_mode, str):
        return None
    normalized = api_mode.strip().lower()
    return normalized or None


def _register_builtin_delegated_runtime(spec: DelegatedRuntimeSpec) -> None:
    """Internal helper used only at module initialization for built-in runtimes."""
    with _LOCK:
        _REGISTRY[spec.api_mode] = spec
        _KNOWN_MODES.add(spec.api_mode)


def register_delegated_runtime(
    spec: DelegatedRuntimeSpec, *, replace: bool = False
) -> DelegatedRuntimeSpec:
    """Register a :class:`DelegatedRuntimeSpec` under ``spec.api_mode``.

    Raises ``TypeError`` if *spec* is not a :class:`DelegatedRuntimeSpec`, or
    ``ValueError`` if ``spec.api_mode`` is a built-in delegated runtime, a core
    non-delegated API mode, already registered as a transport, or already
    registered as a delegated runtime when ``replace`` is ``False``.
    """
    if not isinstance(spec, DelegatedRuntimeSpec):
        raise TypeError("spec must be a DelegatedRuntimeSpec instance")
    mode = spec.api_mode
    if mode in _BUILTIN_API_MODES:
        raise ValueError(f"Built-in delegated runtime {mode!r} cannot be registered or replaced")
    if mode in _CORE_NON_DELEGATED_API_MODES:
        raise ValueError(f"Core API mode {mode!r} cannot be registered as a delegated runtime")
    from agent.transports import _ensure_discovered, _has_transport_locked

    _ensure_discovered()
    with _LOCK:
        if _has_transport_locked(mode):
            raise ValueError(f"API mode {mode!r} is already registered as a transport")
        existing = _REGISTRY.get(mode)
        if existing is not None and not replace:
            raise ValueError(f"Delegated runtime {mode!r} is already registered")
        _REGISTRY[mode] = spec
        _KNOWN_MODES.add(mode)
    return spec


def unregister_delegated_runtime(
    api_mode: str, *, expected: Optional[DelegatedRuntimeSpec] = None
) -> bool:
    """Remove *api_mode* from the delegated-runtime registry.

    Refuses built-in delegated runtimes with ``ValueError``. When *expected* is
    given, removal only proceeds if the registered spec is that exact object
    (identity-safe plugin unload). Returns ``True`` if an entry was removed.
    """
    mode = _normalize_mode(api_mode)
    if mode is None:
        return False
    if mode in _BUILTIN_API_MODES:
        raise ValueError(f"Built-in delegated runtime {mode!r} cannot be unregistered")
    with _LOCK:
        current = _REGISTRY.get(mode)
        if current is None:
            return False
        if expected is not None and current is not expected:
            return False
        del _REGISTRY[mode]
        return True


def get_delegated_runtime(api_mode: Optional[str]) -> Optional[DelegatedRuntimeSpec]:
    """Return the registered :class:`DelegatedRuntimeSpec` for *api_mode*, or ``None``."""
    mode = _normalize_mode(api_mode)
    if mode is None:
        return None
    with _LOCK:
        return _REGISTRY.get(mode)


def is_delegated_runtime(api_mode: Optional[str]) -> bool:
    """Return ``True`` when *api_mode* names a registered delegated-loop runtime."""
    return get_delegated_runtime(api_mode) is not None


def registered_delegated_api_modes() -> frozenset[str]:
    """Return a snapshot frozenset of all registered delegated-runtime ``api_mode`` names."""
    with _LOCK:
        return frozenset(_REGISTRY.keys())


def is_builtin_delegated_runtime(api_mode: Optional[str]) -> bool:
    """Return ``True`` when *api_mode* is a built-in delegated runtime."""
    mode = _normalize_mode(api_mode)
    return mode in _BUILTIN_API_MODES if mode is not None else False


def refuse_checkpoint_required_on_delegated_runtime(checkpoint_required: bool, api_mode: Optional[str]) -> None:
    """Fail closed at init when a delegated runtime refuses ``compression.checkpoint_required``.

    Delegated runtimes that compact their own authoritative thread do not expose a truthful
    pre-compaction transcript boundary, so a required checkpoint cannot be guaranteed — the
    ``compress_context()`` guard alone cannot cover native turns."""
    if not checkpoint_required or not api_mode:
        return
    spec = get_delegated_runtime(api_mode)
    if spec is not None and spec.refuses_checkpoint_required:
        raise RuntimeError(
            "BLOCKED_MISSING_PREREQUISITE: compression.checkpoint_required "
            f"is incompatible with the {spec.api_mode} API mode: this delegated "
            "runtime compacts its own thread without a truthful pre-compaction "
            "transcript boundary, so a required pre-compress checkpoint "
            "cannot be guaranteed. Disable compression.checkpoint_required "
            "or use a non-delegated API mode."
        )


def is_known_delegated_runtime_mode(api_mode: Optional[str]) -> bool:
    """Return ``True`` when *api_mode* was ever published as a delegated runtime."""
    mode = _normalize_mode(api_mode)
    if mode is None:
        return False
    with _LOCK:
        return mode in _KNOWN_MODES


def get_delegated_runtime_binding(agent: Any) -> Optional[DelegatedRuntimeBinding]:
    """Return the agent's live acquired runtime generation, or ``None``."""
    binding = getattr(agent, _BINDING_ATTR, None)
    if isinstance(binding, DelegatedRuntimeBinding) and binding.active:
        return binding
    return None


def _agent_attr_dict(agent: Any) -> Optional[dict[str, Any]]:
    namespace = getattr(agent, "__dict__", None)
    return namespace if isinstance(namespace, dict) else None


def _settled_spec_ids(agent: Any) -> set[int]:
    namespace = _agent_attr_dict(agent)
    if namespace is None:
        return set()
    settled = namespace.get(_SETTLED_ATTR)
    if not isinstance(settled, set):
        settled = set()
        namespace[_SETTLED_ATTR] = settled
    return settled


def _dispose_binding(agent: Any, binding: DelegatedRuntimeBinding) -> bool:
    """Consume *binding*'s once-only disposal receipt and run its closer once."""
    if not binding.claim_disposal():
        return False
    _settled_spec_ids(agent).add(id(binding.spec))
    namespace = _agent_attr_dict(agent)
    if namespace is not None and namespace.get(_BINDING_ATTR) is binding:
        namespace.pop(_BINDING_ATTR, None)
    close_fn = binding.spec.close_session
    if close_fn is None:
        return True
    try:
        close_fn(agent)
    except Exception:
        logger.debug(
            "Delegated runtime %s close_session failed", binding.spec.api_mode, exc_info=True
        )
    return True


def acquire_delegated_runtime(
    agent: Any, spec: Optional[DelegatedRuntimeSpec] = None
) -> Optional[DelegatedRuntimeBinding]:
    """Bind *agent* to the delegated runtime *spec* (or its current registry spec).

    An agent that already holds a live acquisition stays on that generation
    (drain-old): a successor published under the same mode serves new agents and
    never inherits the old agent's session. Passing a different explicit *spec*
    for an agent already bound settles the previous owner first.
    """
    mode = _normalize_mode(getattr(agent, "api_mode", None))
    existing = getattr(agent, _BINDING_ATTR, None)
    if isinstance(existing, DelegatedRuntimeBinding) and existing.active:
        if existing.spec.api_mode == (mode or existing.spec.api_mode) and (
            spec is None or spec is existing.spec
        ):
            return existing
        _dispose_binding(agent, existing)
    if spec is None:
        spec = get_delegated_runtime(mode)
    if spec is None:
        return None
    if mode is not None and spec.api_mode != mode:
        return None
    _settled_spec_ids(agent).discard(id(spec))
    binding = DelegatedRuntimeBinding(spec, next(_GENERATION_SEQ))
    namespace = _agent_attr_dict(agent)
    if namespace is None:
        return None
    namespace[_BINDING_ATTR] = binding
    return binding


def release_delegated_runtime(agent: Any) -> bool:
    """Settle *agent*'s acquired runtime (e.g. after fallback); closer runs once."""
    binding = getattr(agent, _BINDING_ATTR, None)
    if not isinstance(binding, DelegatedRuntimeBinding):
        return False
    return _dispose_binding(agent, binding)


def delegated_runtime_for_agent(
    agent: Any, api_mode: Optional[str] = None
) -> Optional[DelegatedRuntimeSpec]:
    """Resolve the delegated runtime governing *agent* (bound generation wins).

    When *api_mode* is given (a mode the agent is about to use), the agent's
    binding only applies while it names that same mode.
    """
    target = _normalize_mode(api_mode)
    if target is None:
        target = _normalize_mode(getattr(agent, "api_mode", None))
    binding = get_delegated_runtime_binding(agent)
    if binding is not None and (target is None or binding.spec.api_mode == target):
        return binding.spec
    return get_delegated_runtime(target)


def is_agent_delegated_runtime(agent: Any) -> bool:
    """True when *agent*'s runtime is a delegated runtime or an unavailable known one."""
    if delegated_runtime_for_agent(agent) is not None:
        return True
    return is_known_delegated_runtime_mode(getattr(agent, "api_mode", None))


def prepare_delegated_turn(
    agent: Any, *, messages: Any, api_call_count: int = 0
) -> tuple[Optional[DelegatedRuntimeSpec], Optional[dict[str, Any]]]:
    """Resolve and bind the agent's runtime for one turn.

    Returns ``(spec, None)`` for a delegated turn, ``(None, refusal_result)``
    when the agent's mode was a delegated runtime whose registration vanished
    before admission (explicit refusal, never generic fall-through), or
    ``(None, None)`` for a core mode.
    """
    mode = getattr(agent, "api_mode", None)
    spec = delegated_runtime_for_agent(agent, mode)
    if spec is not None:
        acquire_delegated_runtime(agent, spec)
        return spec, None
    if is_known_delegated_runtime_mode(mode):
        message = (
            f"Delegated runtime {mode!r} is no longer registered; refusing this turn "
            "until the plugin is reloaded or the agent switches API mode."
        )
        return None, {
            "final_response": message, "messages": messages,
            "api_calls": int(api_call_count or 0), "completed": False,
            "failed": True, "error": message,
            "exit_reason": "delegated_runtime_unavailable",
        }
    return None, None


def run_delegated_runtime_turn(agent: Any, state: Any, spec: DelegatedRuntimeSpec) -> Optional[dict[str, Any]]:
    """Run one turn via a delegated runtime spec, or None when fallback re-runs it generically."""
    # A delegated runtime thread takes no api_content sidecar and keeps every input, so only the
    # spoken-reply note rides it (the reply must be brief); per-turn pre_llm_call context would
    # pile up there.
    user_input = state.user_message
    spoken_reply_note = getattr(state, "_spoken_reply_note", None)
    if isinstance(user_input, str) and spoken_reply_note:
        user_input = f"{user_input}\n\n{spoken_reply_note}"
    delegated_result = spec.run_turn(
        agent, user_message=user_input, original_user_message=state.original_user_message,
        messages=state.messages, effective_task_id=state.effective_task_id,
        should_review_memory=state._should_review_memory, turn_id=state.turn_id,
    )
    if spec.activate_fallback is None or not spec.activate_fallback(agent, delegated_result):
        return delegated_result
    # Fallback rewrote provider/model/api_mode: settle the acquired runtime generation
    # (its closer runs once) and retry this user turn generically, keeping accounting.
    release_delegated_runtime(agent)
    state.api_call_count = int(delegated_result.get("api_calls") or 0)
    return None


def close_delegated_runtime_sessions(agent: Any) -> None:
    """Invoke every registered runtime's ``close_session(agent)`` hook safely.

    The agent's acquired generation is released first — even after its spec was
    unregistered — by consuming its once-only disposal receipt. The registry
    census then covers remaining registered specs (a session opened before a
    fallback/model switch or attached to a bare agent shell), skipping any
    spec whose acquired closer was already consumed for this agent generation.
    Failures in one runtime never block cleanup of others.
    """
    release_delegated_runtime(agent)
    settled = _settled_spec_ids(agent)
    with _LOCK:
        specs = tuple(_REGISTRY.values())
    for spec in specs:
        close_fn = spec.close_session
        if close_fn is None or id(spec) in settled:
            continue
        try:
            close_fn(agent)
        except Exception:
            logger.debug(
                "Delegated runtime %s close_session failed", spec.api_mode, exc_info=True
            )


# ---------------------------------------------------------------------------
# Built-in registration: codex_app_server
# ---------------------------------------------------------------------------


def _run_codex_app_server_delegated_turn(
    agent: Any,
    *,
    user_message: str,
    original_user_message: Any,
    messages: list[dict[str, Any]],
    effective_task_id: str,
    should_review_memory: bool = False,
    turn_id: Any = None,
) -> dict[str, Any]:
    """Dispatch to ``agent._run_codex_app_server_turn`` (preserving patch seams)
    with direct fallback to :func:`agent.codex_runtime.run_codex_app_server_turn`."""
    method: Any = getattr(agent, "_run_codex_app_server_turn", None)
    if callable(method):
        return method(
            user_message=user_message,
            original_user_message=original_user_message,
            messages=messages,
            effective_task_id=effective_task_id,
            should_review_memory=should_review_memory,
            turn_id=turn_id,
        )
    from agent.codex_runtime import run_codex_app_server_turn

    return run_codex_app_server_turn(
        agent,
        user_message=user_message,
        original_user_message=original_user_message,
        messages=messages,
        effective_task_id=effective_task_id,
        should_review_memory=should_review_memory,
        turn_id=turn_id,
    )


def _activate_codex_app_server_delegated_fallback(
    agent: Any, result: dict[str, Any]
) -> bool:
    from agent.turn_recovery import activate_codex_app_server_fallback

    return activate_codex_app_server_fallback(agent, result)


def _close_codex_app_server_session(agent: Any) -> None:
    """Close and detach ``agent._codex_session`` via the unified Codex teardown helper."""
    method = getattr(agent, "_close_codex_session", None)
    if callable(method):
        method()
        return
    from agent.codex_runtime import _close_codex_session

    _close_codex_session(agent)


_CODEX_APP_SERVER_SPEC = DelegatedRuntimeSpec(
    api_mode="codex_app_server",
    run_turn=_run_codex_app_server_delegated_turn,
    activate_fallback=_activate_codex_app_server_delegated_fallback,
    owns_authoritative_thread=True,
    supports_hermes_compaction=False,
    refuses_checkpoint_required=True,
    background_review_fallback_mode="codex_responses",
    close_session=_close_codex_app_server_session,
)

_register_builtin_delegated_runtime(_CODEX_APP_SERVER_SPEC)


__all__ = [
    "DelegatedRuntimeBinding",
    "DelegatedRuntimeSpec",
    "acquire_delegated_runtime",
    "close_delegated_runtime_sessions",
    "delegated_runtime_for_agent",
    "get_delegated_runtime",
    "get_delegated_runtime_binding",
    "is_agent_delegated_runtime",
    "is_builtin_delegated_runtime",
    "is_delegated_runtime",
    "is_known_delegated_runtime_mode",
    "prepare_delegated_turn",
    "refuse_checkpoint_required_on_delegated_runtime",
    "register_delegated_runtime",
    "registered_delegated_api_modes",
    "release_delegated_runtime",
    "run_delegated_runtime_turn",
    "unregister_delegated_runtime",
]
