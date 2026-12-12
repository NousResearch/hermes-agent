"""What a route taught this session about itself, and the reset when the session changes route.

A route verdict is set after one endpoint/model rejected something: a reasoning disable, a
reasoning effort, the ``stream_options`` usage extension, a stream (``_disable_streaming``), or its
own Codex encrypted-reasoning replay (``_codex_reasoning_replay_enabled`` and
``_codex_reasoning_replay_rejected``, #61552). It is a fact about that route, not about the
session. These start the new route without the old route's verdicts: a ``/model`` switch, a
fallback activation, a credential rotation that moves the endpoint, a credential refresh that
returns another base URL, transport recovery back to the primary's URL, and a primary restore.
The primary's own verdicts come back with it. ``_disable_streaming`` resets to the configured
``model.streaming`` seed, not ``False``.
"""
from __future__ import annotations

import copy
import logging
from typing import Any

logger = logging.getLogger("agent.route_verdicts")

ROUTE_REJECTION_FIELDS = (
    "_reasoning_disable_rejected", "_reasoning_floor_required", "_reasoning_effort_rejected",
    "_stream_options_unsupported", "_native_compaction_rejected",
)
# Level tuples a route's rejection listed as accepted (#164122); reset to ``()``, not ``False``.
ROUTE_LEARNED_LEVEL_FIELDS = ("_reasoning_effort_levels",)
# Everything ``reset_route_verdicts`` touches, for code that saves and restores a route's verdicts.
ROUTE_VERDICT_FIELDS = (
    *ROUTE_REJECTION_FIELDS, *ROUTE_LEARNED_LEVEL_FIELDS, "_disable_streaming", "_codex_reasoning_replay_enabled",
    "_codex_reasoning_replay_rejected",
)


def reset_route_verdicts(agent: Any) -> None:
    """Clear every per-route rejection verdict on ``agent`` (called whenever the route changes)."""
    agent._route_visit = route_visit(agent) + 1  # re-arms the one-shot repairs (TurnRetryState)
    for name in ROUTE_REJECTION_FIELDS:
        setattr(agent, name, False)
    for name in ROUTE_LEARNED_LEVEL_FIELDS:
        setattr(agent, name, ())
    if hasattr(agent, "_disable_streaming"):  # back to the configured ``model.streaming`` seed (agent_init)
        agent._disable_streaming = bool(getattr(agent, "_disable_streaming_seed", False))
    from agent.turn_recovery_codex import reset_codex_reasoning_replay
    reset_codex_reasoning_replay(agent)


def reset_route_verdicts_if_moved(agent: Any, prior_base_url: Any) -> None:
    """``reset_route_verdicts`` when ``agent.base_url`` now names another endpoint than
    ``prior_base_url``: for code that assigns a refreshed ``base_url`` directly. A refresh that
    keeps the endpoint keeps its verdicts."""
    from hermes_cli.route_identity import normalize_route_base_url
    if normalize_route_base_url(prior_base_url or "") != route_endpoint(agent):
        reset_route_verdicts(agent)


# The primary's verdicts ride in its ``_primary_runtime`` snapshot, so a ``/model`` switch (which
# rebuilds that snapshot) can never hand one primary's verdicts to the next. They are stamped with
# the endpoint that earned them: a pool rotation can move the primary to another base URL.
PRIMARY_VERDICTS_KEY = "route_verdicts"


def snapshot_route_verdicts(agent: Any) -> dict[str, Any]:
    """The current route's verdict values, for ``apply_route_verdicts`` to put back."""
    return {name: getattr(agent, name) for name in ROUTE_VERDICT_FIELDS if hasattr(agent, name)}


def apply_route_verdicts(agent: Any, values: dict[str, Any]) -> None:
    for name, value in values.items():
        setattr(agent, name, value)


def route_endpoint(agent: Any) -> str:
    """``agent.base_url`` normalized: the key a route verdict and a one-shot repair are bound to."""
    from hermes_cli.route_identity import normalize_route_base_url
    return normalize_route_base_url(getattr(agent, "base_url", "") or "")


def route_visit(agent: Any) -> int:
    """Counts ``reset_route_verdicts`` calls: a one-shot repair is spent for one route visit."""
    visit = getattr(agent, "_route_visit", 0)
    return visit if isinstance(visit, int) else 0  # test doubles with a catch-all __getattr__


def _stamp_primary_verdicts(agent: Any, rt: Any) -> Any:
    """Record the live verdicts in ``rt`` when the agent is on its primary right now."""
    if isinstance(rt, dict) and not getattr(agent, "_fallback_activated", False):
        rt[PRIMARY_VERDICTS_KEY] = {"base_url": route_endpoint(agent), "values": snapshot_route_verdicts(agent)}
    return rt


def save_primary_route_verdicts(agent: Any) -> None:
    """Keep the primary route's verdicts while a fallback runs, so restoring the primary does not
    re-learn each one with a failed request. Only the hop that leaves the primary saves."""
    _stamp_primary_verdicts(agent, getattr(agent, "_primary_runtime", None))


def restore_primary_route_verdicts(agent: Any, rt: dict[str, Any]) -> None:
    """Put back what ``save_primary_route_verdicts`` kept in ``rt``, once the primary (and its
    credential pool entry) is reinstalled, and only on the endpoint that earned them."""
    saved = rt.get(PRIMARY_VERDICTS_KEY)
    if saved and saved.get("base_url") == route_endpoint(agent):
        apply_route_verdicts(agent, saved.get("values") or {})
    rt.pop(PRIMARY_VERDICTS_KEY, None)


def primary_runtime_for_restore(agent: Any) -> Any:
    """A copy of ``agent._primary_runtime`` for a ``/model ... --once`` restore, carrying the
    primary's current verdicts (the live ones when the agent is on its primary right now)."""
    return _stamp_primary_verdicts(agent, copy.deepcopy(getattr(agent, "_primary_runtime", None)))


# Explicit refusals of the streaming CHANNEL itself (kanban t_e0499185): a provider such
# as dp2_router answers a streaming request with HTTP 400 {"detail":"TTC mode does not
# support streaming"}. The ROUTE rejects the channel, not the request, so this is a route
# verdict: ``chat_completion_helpers._maybe_disable_streaming`` latches ``_disable_streaming``
# and ``turn_recovery`` retries the SAME route non-streamed instead of falling through to
# provider-fallback activation (which logs ``Fallback activated`` and trips the heartbeat's
# false-positive provider-outage ONSET alert). Narrow wordings only; never a generic
# "... does not support X".
_STREAMING_REFUSAL_PHRASES = (
    "does not support streaming", "streaming not supported",
    "streaming is not supported", "streaming unsupported", "supports no streaming",
)


def is_streaming_refusal_error(exc: BaseException) -> bool:
    """True when ``exc`` explicitly states the provider rejects the streaming channel.

    Status-gated (400/422) plus a narrow wording whitelist so an unrelated 400 can never
    match: a generic "... does not support X" stays a request error.
    """
    response = getattr(exc, "response", None)
    status = getattr(exc, "status_code", None) or getattr(response, "status_code", None)
    if status not in (400, 422):
        return False
    lowered = str(exc).lower()
    return any(p in lowered for p in _STREAMING_REFUSAL_PHRASES)


def latch_streaming_refusal(agent: Any, exc: BaseException) -> None:
    """Record an explicit streaming refusal as a route verdict: latch ``_disable_streaming``
    (reset on route change), WARNING-log the switch, and warn the user. ``turn_recovery``'s
    one-shot rung then re-issues the SAME route non-streamed instead of activating the
    provider-fallback chain."""
    agent._disable_streaming = True
    logger.warning(
        "Provider rejected streaming outright (%s); switching %s/%s to non-streaming on this route.",
        exc, getattr(agent, "provider", "") or "unknown", getattr(agent, "model", "") or "unknown")
    # Durable channel, not _buffer_status: this recovery is expected to SUCCEED, and buffered
    # retry chatter is dropped on successful recovery. Fires at most once per route.
    emit = getattr(agent, "_emit_warning", None)
    if callable(emit):
        emit("⚠️ Provider does not support streaming for this model/provider — retrying this turn "
             "without streaming (streaming stays off on this route).")
