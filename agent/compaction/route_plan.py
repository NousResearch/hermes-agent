"""The compaction plan of one bound route, resolved once and read by every runtime consumer.

``RouteCompactionPlan`` is the frozen answer to "how does this route compact, and when": the strategy
(Hermes summarises locally, the Codex app-server compacts its own thread, the Responses API compacts
server-side with the local compressor as the safety net, or compaction is off), the window, the trigger
and target budgets, and whether a prepared pass or a static fallback summary may run.
``resolve_route_compaction_plan`` is the only place those facts are decided; ``route_plan_for_agent``
gathers the live route's inputs once, hands them to it, and has a plugin engine adopt a capped trigger. Preflight, ``/context``, the startup banner,
the feasibility probe and the native/prepared modes read the plan instead of re-deriving the trigger
or mode eligibility from the agent and its engine, so they cannot disagree about either.

Budgets come from ``CompactionPolicy`` (``agent.compaction.policy``): the resolver reads a policy, it
does not repeat its math. This module imports only the standard library at module level: a process
updated in place may still hold older copies of the compaction modules, and every non-stdlib name is
read at call time from modules whose names predate this one.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypeGuard, assert_never

if TYPE_CHECKING:
    from agent.compaction.policy import CompactionPolicy

Strategy = Literal["local", "native_codex", "native_api", "disabled"]
STRATEGIES: tuple[Strategy, ...] = ("local", "native_codex", "native_api", "disabled")
CODEX_APP_SERVER = "codex_app_server"
CODEX_APP_SERVER_MODES = ("native", "hermes", "off")
_DEFAULT_RATIO = 0.5  # the ratio a clamp assumes when the parsed window had no input budget

logger = logging.getLogger(__name__)


def _runs_local_compressor(strategy: Strategy) -> bool:
    """Hermes' own compressor may run: the whole job (``local``) or the safety net (``native_api``)."""
    match strategy:
        case "local" | "native_api":
            return True
        case "native_codex" | "disabled":
            return False
        case _:
            assert_never(strategy)


@dataclass(frozen=True, slots=True)
class RouteCompactionPlan:
    """How and when one bound route compacts. Immutable: a changed route resolves a new plan."""

    strategy: Strategy
    context_window: int  # the route's window in tokens; 0 when the engine does not know it
    threshold_tokens: int  # compact at this many request tokens (never above the window); 0 = engine sets none
    target_tokens: int  # what a compaction aims to leave: verbatim tail plus the summary ceiling (0 when unset)
    protect_first_n: int
    protect_last_n: int
    prepared_enabled: bool  # a background pass may prepare the next summary ahead of the trigger
    fallback_allowed: bool  # a failed summary may leave a static fallback instead of unchanged rows
    summary_model: str | None  # the configured summariser override; None follows the auxiliary route
    input_window: int  # the window minus the output reservation
    native_requested: bool  # requested for this route and engine, before the checkpoint gate
    threshold_percent: float = 0.0  # the engine's effective trigger ratio (0.0 when it reports none)
    threshold_cap: int | None = None  # the configured token cap, only when it is what set the trigger

    @property
    def compacts_locally(self) -> bool:
        return _runs_local_compressor(self.strategy)

    @property
    def threshold_cap_applied(self) -> bool:
        """The configured ``compression.threshold_tokens`` cap, not the ratio, set the trigger."""
        return self.threshold_cap is not None


def codex_app_server_mode(value: Any) -> str:
    """``compression.codex_app_server_auto`` normalised the way config parsing does: unknown is native."""
    mode = str(value or "native").strip().lower()
    return mode if mode in CODEX_APP_SERVER_MODES else "native"


def codex_app_server_owns_compaction(api_mode: Any, auto_mode: Any) -> bool:
    """A Codex app-server thread compacts itself unless ``codex_app_server_auto: hermes`` (see #36801)."""
    return api_mode == CODEX_APP_SERVER and codex_app_server_mode(auto_mode) != "hermes"


def native_api_requested(mode: Any, *, rejected: bool, codex_route: Callable[[], bool]) -> bool:
    """``compression.codex_responses_native`` against the live destination: ``True`` asks everywhere,
    ``"auto"`` only on the official Codex subscription route, and a provider rejection ends it.
    *codex_route* is consulted only for ``"auto"``."""
    if rejected:
        return False
    return mode is True or (mode == "auto" and codex_route())


def native_auto_allowed(engine: Any) -> bool:
    """A plugin needs the unpruned prompt to decide when to summarize. Check the engine that loaded."""
    from agent.compaction.context_compressor import ContextCompressor

    return engine is None or isinstance(engine, ContextCompressor)


_plugin_suppression_logged = False  # once per process


def _warn_native_compaction_suppressed_by_plugin() -> None:
    """Log once per process; the suppression itself is decided per request."""
    global _plugin_suppression_logged
    if not _plugin_suppression_logged:
        _plugin_suppression_logged = True
        logger.warning(
            "A plugin context engine owns compaction. Skipping server-side compaction "
            "(context_management) because compression.codex_responses_native is auto."
        )


def native_request_for_agent(agent: Any, engine: Any) -> Literal["off", "plugin", "requested"]:
    """Resolve the live destination and engine together, including after fallback or reload."""
    from agent.compaction.modes import native

    if not isinstance(agent, native.NativeCompactionHost):
        return "off"
    mode = agent.codex_responses_native_compaction
    if not native_api_requested(mode, rejected=agent._native_compaction_rejected is True,
                                codex_route=lambda: native.is_codex_compaction_route(agent)):
        return "off"
    if mode == "auto" and not native_auto_allowed(engine):
        return "plugin"
    return "requested"


def _target(threshold: int, tail_budget: int, max_summary_tokens: int) -> int:
    return max(1, min(threshold, tail_budget + max_summary_tokens)) if threshold > 0 else 0


def resolve_route_compaction_plan(
    policy: CompactionPolicy,
    *,
    compression_enabled: bool = True,
    api_mode: str = "",
    codex_app_server_auto: Any = "native",
    native_requested: bool = False,
    checkpoint_required: bool = False,
    checkpoint_on_request: bool = False,
    summary_model: str | None = None,
    threshold_percent: float = 0.0,
    threshold_cap: int | None = None,
) -> RouteCompactionPlan:
    """The one decision of strategy, budgets and mode eligibility for a route, from its parsed
    *policy* and the route facts. Pure: the same inputs always give the same plan.

    * ``disabled``: ``compression.enabled: false`` turns off every automatic path, native included.
    * ``native_codex``: a Codex app-server thread compacts itself (``codex_app_server_auto`` native/off).
    * ``native_api``: server-side compaction was asked for and ``checkpoint_required`` does not keep the
      checkpoint-aware local compressor authoritative; the local compressor stays the safety net.
    * ``local``: Hermes summarises.

    A prepared pass runs only where Hermes decides when to compact: never on a Codex app-server route
    (whatever its mode), nor where the server compacts by its own threshold, even when the checkpoint gate
    suppresses it. *checkpoint_on_request* names the one server-side route where Hermes asks for the
    checkpoint itself (``native.asks_for_checkpoint``); there the pass prepares that checkpoint.

    *threshold_cap* is the engine's effective token cap; the plan keeps it only when it equals the
    trigger (the cap, not the ratio, decided it), so the banner never names a cap that did not apply.
    """
    window = max(0, int(policy.context_length))
    threshold = max(0, int(policy.threshold))
    input_window = max(0, int(policy.input_window))
    if window > 0:  # cap a trigger the window cannot reach; 0 stays "the engine sets none"
        threshold = min(threshold, window)
        input_window = min(input_window, window)
    enabled = bool(compression_enabled) and bool(policy.enabled)
    native = bool(native_requested)
    strategy: Strategy
    if not enabled:
        strategy = "disabled"
    elif codex_app_server_owns_compaction(api_mode, codex_app_server_auto):
        strategy = "native_codex"
    elif native and not checkpoint_required:
        strategy = "native_api"
    else:
        strategy = "local"
    return RouteCompactionPlan(
        strategy=strategy,
        context_window=window,
        threshold_tokens=threshold,
        target_tokens=_target(threshold, int(policy.tail_budget), int(policy.max_summary_tokens)),
        protect_first_n=max(0, int(policy.protect_first_n)),
        protect_last_n=max(0, int(policy.protect_last_n)),
        prepared_enabled=enabled and api_mode != CODEX_APP_SERVER and (
            not native or (checkpoint_on_request and strategy == "native_api" and 0 < threshold < window)),
        fallback_allowed=_runs_local_compressor(strategy) and not policy.abort_on_failure,
        summary_model=summary_model or None,
        input_window=input_window,
        native_requested=native,
        threshold_percent=_ratio(threshold_percent),
        threshold_cap=threshold_cap if isinstance(threshold_cap, int) and 0 < threshold_cap == threshold else None,
    )


def hypothetical_route_plan(
    *, context_window: int, threshold_percent: float, threshold_tokens: int | None = None,
    compression_enabled: bool = True, protect_first_n: int = 3, protect_last_n: int = 20,
    output_reservation: int | None = None,
) -> RouteCompactionPlan:
    """The plan a route *would* have before (or without) an engine bound to it: gateway hygiene before
    its agent is built, and the ``/model`` switch preview. ``threshold_tokens`` is the trigger an engine
    already previewed for that window (the built-in compressor's ``preview_threshold_tokens``: model
    thresholds, small-window floor and cap included); without one the plain ratio of the window stands.
    ``output_reservation`` is the output cap that route's requests carry (``switched_route_output_reservation``
    for a switch): the input window is the window minus it, or the whole window when it would leave nothing,
    as the built-in compressor's policy computes it. The same resolver decides strategy and budgets, so a
    preview and the live plan cannot disagree on how the trigger is capped by the window."""
    from agent.compaction.policy import CompactionPolicy, compute_tail_budget

    window = max(0, _count(context_window))
    ratio = _ratio(threshold_percent)
    trigger = _count(threshold_tokens, -1) if threshold_tokens is not None else int(window * ratio)
    trigger = max(0, trigger)
    left = window - max(0, _count(output_reservation))
    policy = CompactionPolicy(
        enabled=True, context_length=window, threshold=trigger, tail_budget=compute_tail_budget(window, trigger),
        protect_first_n=max(0, protect_first_n), protect_last_n=max(0, protect_last_n), max_attempts=3,
        abort_on_failure=False, input_window=left if left > 0 else window,
    )
    return resolve_route_compaction_plan(policy, compression_enabled=compression_enabled, threshold_percent=ratio)


def confirmed_window_budget(*, context_window: int, input_window: int, threshold: int, confirmed: int) -> tuple[int, int]:
    """``(input_window, threshold)`` once a provider confirms a window no larger than *context_window*:
    the output reservation and trigger ratio carry over, and the trigger never rises. The math of
    ``CompactionSession.on_overflow``: the clamped policy reaches every consumer through the engine, so
    a confirmed window has no second path into the plan."""
    from agent.compaction.policy import compute_threshold

    reserve = max(0, context_window - input_window)
    effective = confirmed - reserve if confirmed - reserve > 0 else confirmed
    ratio = threshold / input_window if input_window > 0 else _DEFAULT_RATIO
    return effective, min(threshold, compute_threshold(effective, ratio))


def _count(value: Any, default: int = 0) -> int:
    """A token or row count an engine reports; anything that is not a finite number is *default*."""
    return int(value) if _finite(value) else default


def _finite(value: Any) -> TypeGuard[float]:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _ratio(value: Any) -> float:
    return float(value) if _finite(value) and value > 0 else 0.0


def summary_floor_tokens(engine: Any) -> int:
    """``threshold_tokens x summary_target_ratio``: the post-compaction size below which a chat is not
    summarised again (the idle gate, the cache-edge growth guard). The single reader of that ratio.

    ``summary_target_ratio`` is a knob of the built-in compressor, not part of the ``ContextEngine``
    contract, so an engine that does not publish a finite numeric ratio (a plugin engine, a hosted proxy
    whose plugin lacks it) has no theoretical floor: 0, never an error that aborts the turn (#161578)."""
    from agent.compaction.host_views import summary_target_ratio
    from agent.context_engine.contract import ContextEngine

    ratio = summary_target_ratio(engine)
    threshold = engine.threshold_tokens if isinstance(engine, ContextEngine) else None
    if not (_finite(ratio) and _finite(threshold)):
        return 0
    return max(0, int(threshold * ratio))


def engine_policy(engine: Any) -> CompactionPolicy:
    """The ``CompactionPolicy`` an engine compacts by: the built-in compressor's live snapshot (its
    window and trigger after every correction and summariser ceiling), else one built from the
    ``ContextEngine`` contract fields a plugin engine reports."""
    from agent.compaction.host_views import abort_on_summary_failure, policy_snapshot
    from agent.compaction.policy import CompactionPolicy, compute_tail_budget
    from agent.context_engine.contract import ContextEngine

    snapshot = policy_snapshot(engine)
    if isinstance(snapshot, CompactionPolicy):
        return snapshot
    contract = isinstance(engine, ContextEngine)
    window = max(0, _count(engine.context_length)) if contract else 0
    threshold = max(0, _count(engine.threshold_tokens)) if contract else 0
    return CompactionPolicy(
        enabled=True,
        context_length=window,
        threshold=threshold,
        tail_budget=compute_tail_budget(window, threshold),
        protect_first_n=max(0, _count(engine.protect_first_n, 3)) if contract else 3,
        protect_last_n=max(0, _count(engine.protect_last_n, 20)) if contract else 20,
        max_attempts=3,
        abort_on_failure=abort_on_summary_failure(engine),
        input_window=window,
    )


def adopt_plan_trigger(engine: Any, plan: RouteCompactionPlan) -> None:
    """Lower a plugin engine's own trigger to *plan*'s when it reported one above its window.

    The engine's ``should_compress`` and ``compress`` compare against its own ``threshold_tokens``, so a
    capped plan trigger is not the trigger compaction fires at until the engine holds it too. The
    built-in compressor's trigger is always reachable (its policy snapshot) and is never written."""
    from agent.compaction.host_views import policy_snapshot
    from agent.compaction.policy import CompactionPolicy
    from agent.context_engine.contract import ContextEngine

    if not isinstance(engine, ContextEngine) or plan.context_window <= 0:
        return
    if isinstance(policy_snapshot(engine), CompactionPolicy):
        return
    if _count(engine.threshold_tokens) <= plan.context_window:
        return
    try:
        engine.threshold_tokens = plan.threshold_tokens
    except Exception:  # best effort: a read-only or hosted trigger keeps deciding by its own value
        # A hosted plugin proxy reports a refused write as its own host error (a RuntimeError),
        # not AttributeError; no refusal may fail the turn that resolves the plan.
        logger.debug(
            "context engine trigger above its window could not be lowered; left at its own value",
            exc_info=True,
        )


def route_plan_for_agent(agent: Any, *, compressor: Any = None) -> RouteCompactionPlan:
    """The plan for *agent*'s live route: its engine (or *compressor*, when the caller holds a specific
    one) and the route facts the agent carries. The single reader of those facts for every consumer.

    A plugin engine that reports a trigger above its window adopts the plan's capped trigger here
    (:func:`adopt_plan_trigger`), so every gate that resolves the plan and then asks the engine's
    ``should_compress`` decides at the same trigger."""
    from agent.compaction import host_views
    from agent.compaction.modes import native

    engine = compressor if compressor is not None else host_views.agent_engine(agent)
    config = host_views.compaction_config_of(agent)
    policy = engine_policy(engine)
    request = native_request_for_agent(agent, engine)
    plan = resolve_route_compaction_plan(
        policy,
        compression_enabled=config.compression_enabled,
        api_mode=host_views.agent_api_mode(agent),
        codex_app_server_auto=config.codex_app_server_auto_compaction,
        native_requested=request == "requested",
        checkpoint_required=config.compression_checkpoint_required,
        checkpoint_on_request=native.asks_for_checkpoint(agent),
        summary_model=host_views.summary_model(engine),
        threshold_percent=host_views.engine_threshold_percent(engine),
        threshold_cap=host_views.effective_threshold_cap(engine, int(policy.context_length)),
    )
    if request == "plugin" and plan.strategy == "local":
        _warn_native_compaction_suppressed_by_plugin()
    adopt_plan_trigger(engine, plan)
    return plan
