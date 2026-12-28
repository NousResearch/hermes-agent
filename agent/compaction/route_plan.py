"""The compaction plan of one bound route, resolved once and read by every runtime consumer.

``RouteCompactionPlan`` is the frozen answer to "how does this route compact, and when": the strategy
(Hermes summarises locally, the Codex app-server compacts its own thread, the Responses API compacts
server-side with the local compressor as the safety net, or compaction is off), the window, the trigger
and target budgets, and whether a prepared pass or a static fallback summary may run.
``resolve_route_compaction_plan`` is the only place those facts are decided; ``route_plan_for_agent``
gathers the live route's inputs once and hands them to it. Preflight, ``/context``, the startup banner,
the feasibility probe and the native/prepared modes read the plan instead of re-deriving the trigger
or mode eligibility from the agent and its engine, so they cannot disagree about either.

Budgets come from ``CompactionPolicy`` (``agent.compaction.policy``): the resolver reads a policy, it
does not repeat its math. This module imports only the standard library at module level: a process
updated in place may still hold older copies of the compaction modules, and every non-stdlib name is
read at call time from modules whose names predate this one.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from agent.compaction.policy import CompactionPolicy

Strategy = Literal["local", "native_codex", "native_api", "disabled"]
STRATEGIES: tuple[Strategy, ...] = ("local", "native_codex", "native_api", "disabled")
CODEX_APP_SERVER = "codex_app_server"
CODEX_APP_SERVER_MODES = ("native", "hermes", "off")
_DEFAULT_RATIO = 0.5  # the ratio a clamp assumes when the parsed window had no input budget


@dataclass(frozen=True, slots=True)
class RouteCompactionPlan:
    """How and when one bound route compacts. Immutable: a changed route resolves a new plan."""

    strategy: Strategy
    context_window: int  # the route's window in tokens; 0 when the engine does not know it
    threshold_tokens: int  # compact when a request would carry this many tokens (never above the window)
    target_tokens: int  # what a compaction aims to leave: verbatim tail plus the summary ceiling
    protect_first_n: int
    protect_last_n: int
    prepared_enabled: bool  # a background pass may prepare the next summary ahead of the trigger
    fallback_allowed: bool  # a failed summary may leave a static fallback instead of unchanged rows
    summary_model: str | None  # the configured summariser override; None follows the auxiliary route
    input_window: int  # the window minus the output reservation; a confirmed window re-derives from it
    native_requested: bool  # config asks for server-side compaction on this route (even when suppressed)

    @property
    def compacts_locally(self) -> bool:
        """Hermes' own compressor may run: the whole job (``local``) or the safety net (``native_api``)."""
        return self.strategy in ("local", "native_api")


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
    summary_model: str | None = None,
) -> RouteCompactionPlan:
    """The one decision of strategy, budgets and mode eligibility for a route, from its parsed
    *policy* and the route facts. Pure: the same inputs always give the same plan.

    * ``disabled``: ``compression.enabled: false`` turns off every automatic path, native included.
    * ``native_codex``: a Codex app-server thread compacts itself (``codex_app_server_auto`` native/off).
    * ``native_api``: server-side compaction was asked for and ``checkpoint_required`` does not keep the
      checkpoint-aware local compressor authoritative; the local compressor stays the safety net.
    * ``local``: Hermes summarises.

    A prepared pass runs only where Hermes owns compaction outright: never on a Codex app-server route
    (whatever its mode) or where server-side compaction was asked for, even when the checkpoint gate
    suppresses it.
    """
    window = max(0, int(policy.context_length))
    threshold = max(0, int(policy.threshold))
    input_window = max(0, int(policy.input_window))
    if window > 0:
        threshold = max(1, min(threshold, window))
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
        prepared_enabled=enabled and api_mode != CODEX_APP_SERVER and not native,
        fallback_allowed=strategy in ("local", "native_api") and not policy.abort_on_failure,
        summary_model=summary_model or None,
        input_window=input_window,
        native_requested=native,
    )


def confirmed_window_budget(*, context_window: int, input_window: int, threshold: int, confirmed: int) -> tuple[int, int]:
    """``(input_window, threshold)`` once a provider confirms a window no larger than *context_window*:
    the output reservation and trigger ratio carry over, and the trigger never rises. Shared by
    ``CompactionSession``'s overflow clamp and :func:`with_confirmed_window`."""
    from agent.compaction.policy import compute_threshold

    reserve = max(0, context_window - input_window)
    effective = confirmed - reserve if confirmed - reserve > 0 else confirmed
    ratio = threshold / input_window if input_window > 0 else _DEFAULT_RATIO
    return effective, min(threshold, compute_threshold(effective, ratio))


def with_confirmed_window(plan: RouteCompactionPlan, context_window: int) -> RouteCompactionPlan:
    """*plan* over a window the provider confirmed. Strategy, protection and mode flags carry over.

    A smaller window lowers the trigger as ``CompactionSession.on_overflow`` does; a larger one widens
    the window but keeps the trigger, because caps and a summariser ceiling live in config and only a
    fresh :func:`resolve_route_compaction_plan` may raise it. A plan that knew no window takes the
    default ``CompactionPolicy`` budgets for the confirmed one."""
    if context_window <= 0 or context_window == plan.context_window:
        return plan
    reserve = max(0, plan.context_window - plan.input_window)
    if plan.threshold_tokens <= 0 or plan.context_window <= 0:
        from agent.compaction.policy import CompactionPolicy

        fresh = CompactionPolicy.from_config({"agent": {"max_tokens": reserve}} if reserve else None, context_window)
        threshold = max(1, min(fresh.threshold, context_window))
        return replace(
            plan, context_window=context_window, input_window=fresh.input_window, threshold_tokens=threshold,
            target_tokens=_target(threshold, fresh.tail_budget, fresh.max_summary_tokens),
        )
    if context_window > plan.context_window:
        return replace(
            plan, context_window=context_window,
            input_window=context_window - reserve if context_window - reserve > 0 else context_window,
        )
    input_window, threshold = confirmed_window_budget(
        context_window=plan.context_window, input_window=plan.input_window, threshold=plan.threshold_tokens,
        confirmed=context_window,
    )
    threshold = max(1, min(threshold, context_window))
    return replace(
        plan, context_window=context_window, input_window=input_window, threshold_tokens=threshold,
        target_tokens=max(1, min(plan.target_tokens, threshold)),
    )


def _count(value: Any, default: int = 0) -> int:
    """A token or row count an engine reports; anything that is not a finite number is *default*."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return default
    return int(value)


def engine_policy(engine: Any) -> CompactionPolicy:
    """The ``CompactionPolicy`` an engine compacts by: the built-in compressor's live snapshot (its
    window and trigger after every correction and summariser ceiling), else one built from the
    ``ContextEngine`` contract fields a plugin engine reports."""
    from agent.compaction.policy import CompactionPolicy, compute_tail_budget

    snapshot = getattr(engine, "policy", None)
    if isinstance(snapshot, CompactionPolicy):
        return snapshot
    window = max(0, _count(getattr(engine, "context_length", 0)))
    threshold = max(0, _count(getattr(engine, "threshold_tokens", 0)))
    return CompactionPolicy(
        enabled=True,
        context_length=window,
        threshold=threshold,
        tail_budget=compute_tail_budget(window, threshold),
        protect_first_n=max(0, _count(getattr(engine, "protect_first_n", 3), 3)),
        protect_last_n=max(0, _count(getattr(engine, "protect_last_n", 20), 20)),
        max_attempts=3,
        abort_on_failure=getattr(engine, "abort_on_summary_failure", False) is True,
        input_window=window,
    )


def route_plan_for_agent(agent: Any, *, compressor: Any = None) -> RouteCompactionPlan:
    """The plan for *agent*'s live route: its engine (or *compressor*, when the caller holds a specific
    one) and the route facts the agent carries. The single reader of those facts for every consumer."""
    from agent.compaction.modes import native

    engine = compressor if compressor is not None else getattr(agent, "context_compressor", None)
    summary_model = getattr(engine, "summary_model", None)
    return resolve_route_compaction_plan(
        engine_policy(engine),
        compression_enabled=bool(getattr(agent, "compression_enabled", True)),
        api_mode=str(getattr(agent, "api_mode", "") or ""),
        codex_app_server_auto=getattr(agent, "codex_app_server_auto_compaction", "native"),
        native_requested=native.native_compaction_enabled(agent),
        checkpoint_required=getattr(agent, "compression_checkpoint_required", False) is True,
        summary_model=summary_model if isinstance(summary_model, str) else None,
    )
