"""Codex Responses recovery rungs: stale encrypted-reasoning strip and the replay verdict reset."""
from __future__ import annotations

from collections import Counter
import json
import logging
from typing import Any

from agent.error_classifier import FailoverReason, classify_api_error
from agent.route_verdicts import route_visit
from agent.turn_retry_state import TurnRetryState

logger = logging.getLogger(__name__)


def is_classified_replay_401(classified: Any) -> bool:
    """A 401 the provider's own classifier names an encrypted-replay rejection (the built-in 401 verdict is auth):
    it judged the request's opaque items, not the credential."""
    return classified.reason is FailoverReason.invalid_encrypted_content and classified.status_code == 401


def _is_codex_token_expired(agent: Any, api_error: Exception) -> bool:
    """401 ``token_expired`` from the Codex backend (#88510). It rejects a stale replayed
    ``encrypted_content`` blob with this auth signature, so a persisted session loops on "sign
    in again" while a fresh session on the same bearer works. The caller treats it like
    ``invalid_encrypted_content`` — but only while cached reasoning items remain to strip."""
    if getattr(api_error, "status_code", None) != 401:
        return False
    reason = agent._extract_api_error_context(api_error).get("reason")
    return isinstance(reason, str) and reason.strip().lower() == "token_expired"


def _is_xai_bad_credentials_403(provider: str, status_code: Any, api_error: Any) -> bool:
    """xAI answers an expired/invalid OAuth access token with HTTP 403 ``unauthenticated:bad-credentials``
    instead of 401, so the 401-only refresh never fired and a long-lived worker kept its dead bearer
    (#82052). Scoped to xai-oauth: every other 403 stays a non-retryable authorization failure."""
    if provider != "xai-oauth" or status_code != 403:
        return False
    text = str(api_error).lower()
    return "bad-credentials" in text or "oauth2 access token could not be validated" in text


def reset_codex_reasoning_replay(agent: Any) -> None:
    """The replay verdict belongs to the route that earned it: a route change starts the new route
    with replay on (#61552). Called through ``route_verdicts.reset_route_verdicts``."""
    agent._codex_reasoning_replay_enabled = True
    agent._codex_reasoning_replay_rejected = False


def _recover_stale_codex_reasoning(
    agent: Any, _retry: TurnRetryState, messages: list[dict[str, Any]], api_messages: Any, rejected: Any = None,
) -> bool:
    """Stale ``codex_reasoning_items`` blob rejected by the provider: strip cached items (mutates
    persisted ``messages``) and retry once. The first rung drops only the replayed blobs not stamped by
    exactly this endpoint+model (it consumes its own precondition, so it cannot loop); a repeat goes on
    to strip every item. The first full strip keeps replay on, since blobs the
    route mints from now on are sealed with its current key; a repeat rejection means the route
    cannot round-trip its own blobs, so replay is disabled until the route changes. ``rejected`` (a
    classified 401's error) scopes both rungs to what its request sent: ``_repair_sent_replay``."""
    if (
        _retry.invalid_encrypted_content_retry_visit == route_visit(agent)
        or agent.api_mode != "codex_responses"
        or not bool(getattr(agent, "_codex_reasoning_replay_enabled", True))
        or not any(
            isinstance(_m, dict)
            and _m.get("role") == "assistant"
            and isinstance(_m.get("codex_reasoning_items"), list)
            and _m.get("codex_reasoning_items")
            for _m in messages
        )
    ):
        return False
    from agent.turn_recovery import _vlines  # facade owns the verbose printer; late import breaks the cycle

    transport = agent._get_transport()
    if rejected is not None:
        return transport is not None and _repair_sent_replay(agent, _retry, transport, messages, api_messages, rejected)
    if transport is not None and (removed := transport.drop_unverified_replay(messages, api_messages)):
        _vlines(agent, f"⚠️  Encrypted reasoning replay was rejected — dropped {removed} item(s) minted elsewhere, retrying...")
        return True
    _retry.invalid_encrypted_content_retry_visit = route_visit(agent)
    keep_replay = not getattr(agent, "_codex_reasoning_replay_rejected", False)
    agent._codex_reasoning_replay_rejected = True
    replay_stats = agent._disable_codex_reasoning_replay(messages, keep_replay=keep_replay)
    # The retry is rebuilt from the request copy; with replay kept on it would resend the stale blob.
    for _m in api_messages if isinstance(api_messages, list) else []:
        if isinstance(_m, dict):
            _m.pop("codex_reasoning_items", None)
    action = "stripped stale" if keep_replay else "disabled replay on this route and stripped"
    _vlines(
        agent,
        f"⚠️  Encrypted reasoning replay was rejected by the provider — "
        f"{action} {replay_stats['items']} item(s) from {replay_stats['messages']} message(s), retrying...",
    )
    logger.warning(
        "%sInvalid encrypted reasoning recovery: %s %d items from %d messages",
        agent.log_prefix, action, replay_stats["items"], replay_stats["messages"],
    )
    return True


def _repair_sent_replay(
    agent: Any, retry: TurnRetryState, transport: Any, messages: list[dict[str, Any]], api_messages: Any, rejected: Any,
) -> bool:
    """Both rungs for a classified 401, limited to what ``rejected``'s request serialized: first the sent items not
    stamped by exactly this endpoint + model, then (spending the route visit) the rest it sent. An item goes only
    when the wire, the request copy and the transcript each hold it exactly once and this route would replay the
    transcript's copy; unsent or ambiguous history stays and replay stays on. Middleware exposure, an input
    override, or a wire item the request copy lacks makes this history unsafe to edit."""
    from agent.codex_responses_adapter import (
        _canonical_issuer_kind, _model_can_read_blob, strip_unverified_reasoning_items,
    )
    from agent.turn_recovery import _vlines

    if (
        retry.classified_replay_input_unproven or transport._last_input_overridden
        or rejected.__dict__.get("_hermes_relay_input_overridden", False)
    ):
        return False
    issuer, model = transport._last_issuer_kind, transport._last_issuer_model
    sent, held = _opaque_counts(_wire_items(rejected)), _opaque_counts(_reasoning_items(api_messages))
    if issuer is None or model is None or any(key not in held for key in sent):
        return False
    source = _reasoning_items(messages)
    owners = _opaque_counts(source)
    owned = [item for item in source if sent[key := _opaque_key(item)] == held[key] == owners[key] == 1
             and _canonical_issuer_kind(item.get("_issuer_kind")) in (None, issuer)
             and _model_can_read_blob(issuer, item.get("_issuer_model"), model)]
    if not owned:
        return False
    visit = route_visit(agent)
    keys = set()
    # At most two changed retries per API call per route: each rung is one-shot, even with Azure's newest-only replay.
    # A tool follow-up after a successful response is a distinct API call with fresh retry state.
    if retry.classified_replay_unverified_retry_visit != visit:
        probe = [{"role": "assistant", "codex_reasoning_items": owned}]
        strip_unverified_reasoning_items(probe, issuer_kind=issuer, issuer_model=model)
        keys = {_opaque_key(item) for item in owned} - {_opaque_key(item) for item in _reasoning_items(probe)}
        if keys:
            retry.classified_replay_unverified_retry_visit = visit
    if not keys:
        retry.invalid_encrypted_content_retry_visit = visit
        keys = {_opaque_key(item) for item in owned}
    for msgs in (messages, api_messages):
        _drop_opaque(msgs, keys)
    _vlines(agent, f"⚠️  Encrypted reasoning replay was rejected — dropped {len(keys)} item(s) that request sent, retrying...")
    logger.warning("%sClassified replay rejection: dropped %d sent item(s)", agent.log_prefix, len(keys))
    return True


def _opaque_key(item: Any) -> tuple[str, str] | None:
    """A replayed item's stable identity: preflight and the SDK rewrite its id, summary and provenance, not this."""
    if isinstance(item, dict) and item.get("type") in ("reasoning", "compaction"):
        blob = item.get("encrypted_content")
        return (item["type"], blob) if isinstance(blob, str) and blob else None
    return None


def _opaque_counts(items: list) -> Counter:
    return Counter(key for key in map(_opaque_key, items) if key is not None)


def _reasoning_items(messages: Any) -> list:
    return [item for msg in (messages if isinstance(messages, list) else []) if isinstance(msg, dict)
            and msg.get("role") == "assistant" and isinstance(msg.get("codex_reasoning_items"), list)
            for item in msg["codex_reasoning_items"]]


def _wire_items(error: Any) -> list:
    """The ``input`` the rejected request serialized. ``extra_body`` and request middleware apply after preflight, so
    only the request body the SDK sent is authoritative; without one nothing is attributable."""
    try:
        try:
            request = error.request
        except AttributeError:
            request = None
        body = json.loads((request or error.response.request).content)
    except (AttributeError, RuntimeError, TypeError, ValueError):  # no request, or an unread/undecodable body
        return []
    items = body.get("input") if isinstance(body, dict) else None
    return items if isinstance(items, list) else []


def _drop_opaque(messages: Any, keys: set) -> None:
    """Rebind each assistant's items without ``keys``, leaving the linked-ID trim marker."""
    for msg in messages if isinstance(messages, list) else []:
        items = msg.get("codex_reasoning_items") if isinstance(msg, dict) and msg.get("role") == "assistant" else None
        if isinstance(items, list):
            kept = [item for item in items if _opaque_key(item) not in keys]
            if len(kept) == len(items):
                continue
            # The replay adapter must still suppress this turn's linked msg_* ID after the last blob goes.
            msg["codex_reasoning_trimmed"] = True
            if kept:
                msg["codex_reasoning_items"] = kept
            else:
                msg.pop("codex_reasoning_items")


def _codex_soft_failure_error(response: Any) -> dict[str, Any]:
    """``response.error`` of a Codex ``failed``/``cancelled`` Response as ``{"code", "message"}``
    (the SDK types it as ``ResponseError``; the raw-SSE assembler keeps the dict); ``{}`` when absent."""
    error_obj = getattr(response, "error", None)
    if not error_obj:
        return {}
    if isinstance(error_obj, dict):
        fields = error_obj
    elif hasattr(error_obj, "code") or hasattr(error_obj, "message"):
        fields = {"code": getattr(error_obj, "code", None), "message": getattr(error_obj, "message", None)}
    else:
        fields = {"message": str(error_obj)}
    return {k: v for k, v in fields.items() if isinstance(v, str) and v.strip()}


class _CodexSoftFailure(Exception):
    """A Codex HTTP-200 ``status=failed`` Response reshaped so ``classify_api_error`` and
    ``extract_api_error_context`` read ``response.error`` exactly like an SDK error body."""

    def __init__(self, error: dict[str, Any]) -> None:
        super().__init__(error.get("message") or "")
        self.body = {"error": error}


def classify_codex_soft_failure(agent: Any, response: Any) -> tuple[Any, dict[str, Any]]:
    """``(classified, error_context)`` for a Codex ``failed``/``cancelled`` Response, or
    ``(None, {})`` when it is not one. The SDK never raises on these HTTP-200 soft failures,
    so this is the only place their quota/billing/auth semantics reach the credential pool."""
    if agent.api_mode != "codex_responses":
        return None, {}
    if str(getattr(response, "status", "") or "").strip().lower() not in {"failed", "cancelled"}:
        return None, {}
    exc = _CodexSoftFailure(_codex_soft_failure_error(response))
    classified = classify_api_error(
        exc, provider=getattr(agent, "provider", "") or "", model=getattr(agent, "model", "") or "",
        base_url=str(getattr(agent, "base_url", "") or ""), api_key=getattr(agent, "api_key", None),
    )
    return classified, agent._extract_api_error_context(exc)
