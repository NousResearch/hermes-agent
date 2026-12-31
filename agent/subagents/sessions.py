"""The stored session of a delegated child, addressed by its ``subagent_id``.

``spawn._build_child_agent`` stamps the child's ``model_config`` with ``SUBAGENT_ID_KEY``
beside ``_delegate_from``. Compression copies ``model_config`` onto every continuation, so each
segment of the child carries it. The live registry forgets a child when it ends; this marker is
how a viewer that only holds the ``subagent_id`` (the dispatch result, a ``subagent.list`` row)
still finds the child's stored transcript afterwards.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, Optional

from persistence.workers.vocabulary import SUBAGENT_ROUTE_MODEL_CONFIG_KEY

SUBAGENT_ID_KEY = "_subagent_id"


def stored_child_session(store: Any, subagent_id: str, conversation_ids: Iterable[str]) -> Optional[str]:
    """The newest segment of child *subagent_id* when it descends from one of *conversation_ids*,
    else None.

    A ``subagent_id`` is a random 32-bit suffix, so a match alone proves nothing: the row's
    ``parent_session_id`` chain must reach the conversation, and a hop is followed only when the
    row is its parent's delegate child or compression continuation. A branch or reset fork of the
    conversation, or any unrelated session, never lends its children. Every segment carries the
    marker, so the tip is the owned segment that no owned segment continues by compression
    (``get_compression_tip`` does not follow a delegate child's rotations: its chain step skips rows
    carrying ``_delegate_from``)."""
    ancestors = frozenset(sid for sid in conversation_ids if sid)
    if not subagent_id or not ancestors:
        return None
    candidates = store.sessions.subagent_session_ids(subagent_id, SUBAGENT_ID_KEY)
    get, owns = _lineage_reader(store, ancestors)
    owned = [sid for sid in candidates if owns(sid)]
    # The tip is the owned segment no owned segment continues by compression; ``started_at`` only breaks
    # a tie, since the wall clock can step back between a rotation's two rows.
    owned_ids = frozenset(owned)
    continued = {seg.parent_session_id for seg in map(get, owned)
                 if seg is not None and seg.parent_session_id in owned_ids and _continues(seg, get)}
    return next((sid for sid in owned if sid not in continued), None)


def _lineage_reader(store: Any, ancestors: frozenset[str]):
    """``(get, owns)`` for one lookup. ``get`` reads each session row at most once; ``owns(sid)`` says whether
    *sid*'s chain reaches *ancestors* and records the verdict for every row it walked, since all of a
    child's segments share the chain above them (with ``compression.in_place: false`` every rotation is
    one more segment). Each rotation is a hop, so a long-lived child's chain has no useful bound; a row
    met twice on one walk ends a cycle."""
    rows: dict[str, Any] = {}
    verdicts: dict[str, bool] = {}

    def get(session_id: str) -> Any:
        if session_id not in rows:
            rows[session_id] = store.sessions.get(session_id)
        return rows[session_id]

    def owns(session_id: str) -> bool:
        path: dict[str, None] = {}
        current, verdict = get(session_id), False
        while current is not None:
            sid = current.session_id
            if sid in verdicts or sid in ancestors:
                verdict = verdicts.get(sid, True)
                break
            if sid in path:
                break
            path[sid] = None
            parent = current.parent_session_id
            if not parent or not (_delegated_from(current, parent) or _continues(current, get)):
                break
            current = get(parent)
        verdicts.update(dict.fromkeys(path, verdict))
        return verdict

    return get, owns


def _continues(row: Any, get) -> bool:
    """``lineage.is_compression_child`` over the lookup's cached rows: not a tool-sourced child, nor a branch,
    delegate or reset child of its parent (a config marker naming it), and the parent ended ``compression``."""
    parent = get(row.parent_session_id) if row.parent_session_id else None
    markers = tuple(row.model_config.get(key) for key in ("_branched_from", "_delegate_from", "_reset_from"))
    return bool(parent and row.source != "tool" and row.parent_session_id not in markers
                and parent.end_reason == "compression")


def _delegated_from(row: Any, parent: str) -> bool:
    """The marker only counts when it names the row's own parent: a compression continuation
    inherits the root's ``_delegate_from`` and reaches the delegator through its compression hops."""
    return row.model_config.get("_delegate_from") == parent


def _wire_effort(kwargs: dict[str, Any]) -> Optional[str]:
    """A named effort that actually made it into the dispatched request, not the configured pick.

    Other transports can use a thinking flag or budget rather than a named effort; report that
    value as such rather than inventing an equivalent level.
    """
    scopes = [kwargs, *(value for key in ("extra_body", "additionalModelRequestFields")
                       if isinstance((value := kwargs.get(key)), dict))]
    # OpenRouter carries Gemini's native vocabulary one level further in.
    scopes += [value for scope in scopes if isinstance((value := scope.get("google")), dict)]
    for scope in scopes:
        value = scope.get("reasoning_effort")
        if isinstance(value, str) and value:
            return value
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value)
        for name in ("reasoning", "thinking", "thinkingConfig", "thinking_config", "reasoningConfig", "think"):
            config = scope.get(name)
            if isinstance(config, bool):
                return "enabled" if config else "none"
            if not isinstance(config, dict):
                continue
            if config.get("enabled") is False or config.get("type") == "disabled":
                return "none"
            for level in ("effort", "thinkingLevel", "thinking_level", "maxReasoningEffort"):
                value = config.get(level)
                if isinstance(value, str) and value:
                    return value
            for budget in ("budget_tokens", "thinkingBudget", "thinking_budget", "max_tokens"):
                value = config.get(budget)
                if isinstance(value, int) and not isinstance(value, bool):
                    return f"{value} tokens"
            if config.get("type") == "adaptive":
                output = scope.get("output_config")
                if isinstance(output, dict) and isinstance(output.get("effort"), str):
                    return output["effort"]
                return "adaptive"
            if config.get("enabled") is True or config.get("type") == "enabled":
                return "enabled"
    return None


def record_child_route(child: Any, kwargs: dict[str, Any]) -> None:
    """Persist only the resolved route, at dispatch, once per change and per child segment.

    No request content, endpoint URL or secret is recorded. This is a best-effort observation;
    a display metadata write must not prevent a child from running.
    """
    if not isinstance(getattr(child, "_subagent_id", None), str):
        return
    sid = getattr(child, "session_id", None)
    if not sid or getattr(child, "_persist_disabled", False):
        return
    try:
        from agent.agent_init_session import agent_interface
        from agent.models_dev import get_model_capabilities
        from hermes_cli.runtime_provider_custom import session_provider_identity

        model = kwargs.get("model") or kwargs.get("modelId") or getattr(child, "model", None)
        provider = getattr(child, "provider", None)
        if not isinstance(model, str) or not isinstance(provider, str):
            return
        identity = session_provider_identity(provider, getattr(child, "requested_provider", None),
                                             getattr(child, "base_url", None), model)
        effort = _wire_effort(kwargs)
        if effort is None:
            caps = get_model_capabilities(provider, model, allow_network=False)
            effort = "unsupported" if caps is not None and caps.supports_reasoning is False else "provider_default"
        route = {"model": model, "provider": identity or None, "effort": effort}
        if getattr(child, "_recorded_subagent_route", None) == (sid, route):
            return
        store = agent_interface(child)
        if store is not None:
            store.sessions.patch_model_config(sid, {SUBAGENT_ROUTE_MODEL_CONFIG_KEY: route})
        elif getattr(child, "_session_db", None) is not None:
            child._session_db.patch_session_model_config(sid, {SUBAGENT_ROUTE_MODEL_CONFIG_KEY: route})
        else:
            return
        child._recorded_subagent_route = (sid, route)
    except Exception:
        logging.getLogger(__name__).debug("Could not record child route", exc_info=True)


def stored_child_route(row: Any) -> dict[str, Any]:
    """Projection for an authorized child history mount; never resolve today's configuration."""
    stamp = row.model_config.get(SUBAGENT_ROUTE_MODEL_CONFIG_KEY)
    recorded = isinstance(stamp, dict)
    stamp = stamp if recorded else {}

    def known(value: Any) -> Optional[str]:
        return value if isinstance(value, str) and value else None

    return {
        "model": known(stamp.get("model") if recorded else row.model),
        "provider": known(stamp.get("provider") if recorded else row.billing_provider),
        "effort": known(stamp.get("effort")),
        "finished": row.ended_at is not None,
    }
