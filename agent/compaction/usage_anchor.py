"""Usage-anchored token accounting: the provider's real ``usage.prompt_tokens`` is the only
authoritative context size; the local ``bytes/4`` estimate covers ONLY messages appended since.

An anchor = provider usage at capture + a snapshot of the transcript position it priced:
``base_count`` (len(messages) at capture; the reply is not yet appended and is covered by
``completion_tokens``, so the delta walk skips an assistant row at that index), ``base_last_role``
and ``base_last_fp`` (content fingerprint of the last priced message; compaction, splices and
rewinds replace it → anchor fails closed → full estimation until the next real reading).
A ``prompt_only`` anchor's reply was discarded for a retry: it owns no reply, so nothing is skipped.

The fingerprint (not ``id()``) is the identity: the gateway re-reads the transcript from the DB
every turn and a resumed session runs in a fresh process, so object identity is never stable
across the surfaces where the estimate mattered most (#99421, #104462). The anchor also persists
on the session row (``model_config._usage_anchor``) so a restarted process can restore it; a
restored anchor is honored only while the durable transcript still matches its fingerprint.
"""

from __future__ import annotations

import hashlib
import json
import logging
from itertools import chain, repeat
from typing import Any, NamedTuple, Optional

from agent.frozen_value import freeze_or_unique
from persistence.workers.vocabulary import CONTEXT_ROUTE_MODEL_CONFIG_KEY, USAGE_ANCHOR_MODEL_CONFIG_KEY

logger = logging.getLogger(__name__)

# Identity of a priced message = the provider-visible fields that round-trip the session DB
# byte-for-byte. Display/persistence metadata (timestamps, row ids, display kinds) is rewritten
# on reload and would only ever fail the match closed.
_FINGERPRINT_KEYS = ("role", "content", "api_content", "tool_call_id", "tool_calls")


def message_fingerprint(msg: Any) -> Optional[str]:
    """Stable digest of one transcript message over its provider-visible, persisted fields."""
    if not isinstance(msg, dict):
        return None
    payload = {k: msg.get(k) for k in _FINGERPRINT_KEYS if msg.get(k) is not None}
    try:
        raw = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=True, separators=(",", ":"))
    except (TypeError, ValueError):
        raw = repr(sorted(payload.items()))
    return hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest()


class PricedPrefix(NamedTuple):
    """A digested prefix beside the exact immutable values it was taken of, one entry per message."""

    digest: str
    fps: tuple[Optional[str], ...]
    rows: tuple[Any, ...]


class UsageAnchor(dict):
    """The anchor mapping, carrying the :class:`PricedPrefix` it was captured from or last matched, so that
    checking it again digests only messages whose values differ. A copy or pickle is a plain dict: the
    transcript never travels with the anchor."""

    __slots__ = ("priced",)

    def __init__(self, anchor: dict[str, Any], priced: Optional[PricedPrefix] = None) -> None:
        super().__init__(anchor)
        self.priced = priced

    def __reduce_ex__(self, _protocol: Any) -> tuple[Any, ...]:
        return dict, (dict(self),)


def _price_prefix(messages: list[dict[str, Any]], base_count: int,
                  known: Optional[PricedPrefix] = None) -> Optional[PricedPrefix]:
    """Stable digest of the whole provider-priced prefix.

    The last priced message fingerprint proves only that one row survived at
    ``base_count - 1``. A compaction can preserve that row while rewriting the
    earlier prefix, so the anchor must also bind to the full priced prefix it
    represents. ``known`` lends its fingerprint to each message that still holds the same values.
    """
    if base_count <= 0 or len(messages) < base_count:
        return None
    prefix = messages[:base_count]
    if not all(isinstance(msg, dict) for msg in prefix):
        return None
    rows = tuple([freeze_or_unique([msg.get(k) for k in _FINGERPRINT_KEYS]) for msg in prefix])
    if known is not None and rows == known.rows:
        return known
    before = zip(known.rows, known.fps) if known is not None else ()
    fps = tuple([old_fp if row == old_row else message_fingerprint(msg)
                 for msg, row, (old_row, old_fp) in zip(prefix, rows, chain(before, repeat((None, None))))])
    raw = json.dumps([(msg.get("role"), fp) for msg, fp in zip(prefix, fps)], separators=(",", ":"), ensure_ascii=True)
    return PricedPrefix(hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest(), fps, rows)


def _priced(anchor: Any) -> Optional[PricedPrefix]:
    return anchor.priced if isinstance(anchor, UsageAnchor) else None


def capture_usage_anchor(prompt_tokens: Any, completion_tokens: Any, messages: list[dict[str, Any]],
                         *, previous: Any = None) -> Optional[dict[str, Any]]:
    """Build a usage anchor from provider-reported usage, or None when usage is unusable. ``previous`` is an
    anchor of the same transcript, whose digests are reused where its messages are unchanged."""
    try:
        pt = int(prompt_tokens or 0)
        ct = int(completion_tokens or 0)
    except (TypeError, ValueError):
        return None
    if pt <= 0 or not isinstance(messages, list) or not messages:
        return None  # some endpoints omit usage — caller keeps its anchor
    last = messages[-1]
    priced = _price_prefix(messages, len(messages), _priced(previous))
    return UsageAnchor({
        "prompt_tokens": pt,
        "completion_tokens": max(0, ct),
        "base_count": len(messages),
        "base_last_role": last.get("role") if isinstance(last, dict) else None,
        "base_last_fp": priced.fps[-1] if priced is not None else message_fingerprint(last),
        "base_prefix_fp": priced.digest if priced is not None else None,
    }, priced)


def _anchor_matches(messages: list[dict[str, Any]], anchor: dict[str, Any]) -> bool:
    try:
        base_count = int(anchor.get("base_count") or 0)
    except (TypeError, ValueError):
        return False
    if base_count <= 0 or len(messages) < base_count:
        return False
    base_msg = messages[base_count - 1]
    if not isinstance(base_msg, dict) or base_msg.get("role") != anchor.get("base_last_role"):
        return False
    fp = anchor.get("base_last_fp")
    if not isinstance(fp, str) or not fp or message_fingerprint(base_msg) != fp:
        return False
    prefix_fp = anchor.get("base_prefix_fp")
    if not isinstance(prefix_fp, str) or not prefix_fp:
        return False
    priced = _price_prefix(messages, base_count, _priced(anchor))
    if priced is None or priced.digest != prefix_fp:
        return False
    if isinstance(anchor, UsageAnchor):
        anchor.priced = priced
    return True


def unpriced_delta(messages: list[dict[str, Any]], anchor: dict[str, Any]) -> list[dict[str, Any]]:
    """Skip the first assistant only if the anchor owns that reply."""
    delta = messages[int(anchor.get("base_count") or 0):]
    if not anchor.get("prompt_only") and delta and isinstance(delta[0], dict) and delta[0].get("role") == "assistant":
        return delta[1:]
    return delta


def anchored_context_tokens(messages: list[dict[str, Any]], anchor: Optional[dict[str, Any]], *, charge_stale_thinking: bool = True) -> Optional[int]:
    """Anchored prompt+completion tokens plus a rough estimate of ONLY the messages appended since;
    None when the anchor is missing or stale. The anchored response's own reply is skipped (already
    in completion_tokens). ``charge_stale_thinking`` is forwarded to the delta estimate."""
    if not isinstance(anchor, dict) or not isinstance(messages, list) or not _anchor_matches(messages, anchor):
        return None
    from agent.model_metadata import estimate_messages_tokens_rough

    total = int(anchor["prompt_tokens"]) + int(anchor.get("completion_tokens") or 0)
    delta = unpriced_delta(messages, anchor)
    if delta:
        total += estimate_messages_tokens_rough(delta, charge_stale_thinking=charge_stale_thinking)
    return total


def repriced_usage_anchor(anchor: Any, before: list[dict[str, Any]], after: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """*anchor* re-priced for an in-place rewrite of rows it priced (same rows, bodies replaced by
    recoverable stubs): its prompt count less the rough size the rewrite removed from the priced prefix,
    the fingerprints moved to *after*. Only the removed rough size is credited, so the provider-vs-rough
    gap stays whole; rows after the prefix stay in the rough delta. None when *anchor* does not price
    *before*, the row count changed, the prefix grew, or nothing would remain."""
    anchor = _serialize(anchor)
    if anchor is None or not isinstance(before, list) or not isinstance(after, list) or len(after) != len(before):
        return None
    if not _anchor_matches(before, anchor):
        return None
    from agent.model_metadata import estimate_messages_tokens_rough

    base = anchor["base_count"]
    credit = estimate_messages_tokens_rough(before[:base]) - estimate_messages_tokens_rough(after[:base])
    prompt_tokens = anchor["prompt_tokens"] - credit
    last = after[base - 1]
    if credit < 0 or prompt_tokens <= 0 or not isinstance(last, dict):
        return None
    priced = _price_prefix(after, base)
    if priced is None or not priced.fps[-1]:
        return None
    return {**anchor, "prompt_tokens": prompt_tokens, "base_last_role": last.get("role"),
            "base_last_fp": priced.fps[-1], "base_prefix_fp": priced.digest}


def anchored_reading(messages: list[dict[str, Any]], anchor: Any, *, charge_stale_thinking: bool = True) -> Optional[tuple[int, str]]:
    """``(tokens, context_source)`` from *anchor* while it still prices *messages*, else None: exact
    (``provider_usage``) at its own position, ``provider_usage_plus_estimate`` once messages followed."""
    serialized = _serialize(anchor)
    if not serialized:
        return None
    anchor = UsageAnchor(serialized, _priced(anchor))
    used = anchored_context_tokens(messages, anchor, charge_stale_thinking=charge_stale_thinking)
    if used is None:
        return None
    delta = unpriced_delta(messages, anchor)
    return used, ("provider_usage_plus_estimate" if delta else "provider_usage")


def _serialize(anchor: Any) -> Optional[dict[str, Any]]:
    if not isinstance(anchor, dict):
        return None
    try:
        pt, ct, base_count = (int(anchor.get(k) or 0) for k in ("prompt_tokens", "completion_tokens", "base_count"))
    except (TypeError, ValueError):
        return None
    fp, role = anchor.get("base_last_fp"), anchor.get("base_last_role")
    prefix_fp = anchor.get("base_prefix_fp")
    if (
        pt <= 0
        or base_count <= 0
        or not isinstance(fp, str)
        or not fp
        or not isinstance(prefix_fp, str)
        or not prefix_fp
    ):
        return None
    return {"prompt_tokens": pt, "completion_tokens": max(0, ct), "base_count": base_count,
            "base_last_role": role if isinstance(role, str) else None, "base_last_fp": fp,
            "base_prefix_fp": prefix_fp, **({"prompt_only": True} if anchor.get("prompt_only") is True else {})}


def _known_window(agent: Any) -> Optional[int]:
    """The window the agent's compressor already resolved from a source (not a default, not the
    ``model.context_length`` pin, which config keeps): what an idle read of this route may draw against
    when it cannot resolve one offline. Never resolves one."""
    compressor = getattr(agent, "context_compressor", None)
    window = getattr(compressor, "_resolved_context_length", None)
    from agent.context_default_record import was_context_confirmed
    if type(window) is not int or window <= 0 or not was_context_confirmed(
            window, getattr(compressor, "model", ""), getattr(compressor, "base_url", "")):
        return None  # a default or catalog guess the route's endpoint never confirmed is not its window
    from agent.compaction.context_pin import agent_context_marker
    return None if agent_context_marker(agent) else window


def persist_usage_anchor(agent: Any, anchor: Optional[dict[str, Any]], *, reading: bool = True) -> None:
    """Write (or clear, ``None``) the session row's anchor blob. Best-effort: the row may not exist yet.
    ``reading=False`` (a re-priced anchor, not a new provider reading) leaves the row's route as it was."""
    if getattr(agent, "_persist_disabled", False):
        return
    from agent.agent_init_session import agent_interface
    session_id = getattr(agent, "session_id", None)
    store = agent_interface(agent)
    patcher = (store.sessions.patch_model_config if store is not None
               else getattr(getattr(agent, "_session_db", None), "patch_session_model_config", None))
    if not session_id or not callable(patcher):
        return
    patch = {USAGE_ANCHOR_MODEL_CONFIG_KEY: _serialize(anchor)}
    route = {key: getattr(agent, key, None) for key in ("model", "provider", "base_url")}
    # Only beside a new provider reading: a clear (compaction, rewind) or a prompt-only rewrite of an earlier
    # reading (possibly after a fallback switched the route) leaves the row as it was.
    measured = reading and anchor is not None and not anchor.get("prompt_only")
    if measured and all(isinstance(value, str) for value in route.values()) and route["model"]:
        if window := _known_window(agent):
            route["context_length"] = window
        patch[CONTEXT_ROUTE_MODEL_CONFIG_KEY] = route
    try:
        patcher(session_id, patch)
    except Exception:
        logger.debug("usage anchor persist failed", exc_info=True)


def set_usage_anchor(agent: Any, anchor: Optional[dict[str, Any]], *, turn_base: bool = False, reading: bool = True) -> None:
    """Install ``anchor`` on the agent and mirror it to the session row. ``None`` clears it, together with
    everything else that would keep a rewritten transcript's text and media in memory."""
    agent._usage_anchor = anchor
    if anchor is None:
        agent._current_response_anchor = agent._media_digests = None
    if turn_base or anchor is None:
        agent._turn_base_usage_anchor = anchor
    persist_usage_anchor(agent, anchor, reading=reading)


def release_discarded_reply(agent: Any, messages: list[dict[str, Any]]) -> None:
    """Retain only this attempt's priced input. A later unmetered reply is part of the delta."""
    anchor = getattr(agent, "_usage_anchor", None)
    if not isinstance(anchor, dict) or anchor is not getattr(agent, "_current_response_anchor", None):
        return
    if anchor.get("base_count") != len(messages) or not _anchor_matches(messages, anchor):
        return
    turn_base = getattr(agent, "_turn_base_usage_anchor", None) is anchor
    released = UsageAnchor({**anchor, "completion_tokens": 0, "prompt_only": True}, _priced(anchor))
    set_usage_anchor(agent, released, turn_base=turn_base)


def restore_usage_anchor(agent: Any, conversation_history: Optional[list[dict[str, Any]]]) -> None:
    """On a resumed session, adopt the persisted anchor when ``conversation_history`` still carries
    the priced prefix; otherwise clear the stale blob so it can never suppress compression."""
    if getattr(agent, "_usage_anchor", None) is not None or getattr(agent, "_persist_disabled", False):
        return
    from agent.agent_init_session import agent_interface
    session_id = getattr(agent, "session_id", None)
    store = agent_interface(agent)
    getter = (store.sessions.get_model_config_value if store is not None
              else getattr(getattr(agent, "_session_db", None), "get_session_model_config_value", None))
    if not session_id or not callable(getter) or not isinstance(conversation_history, list):
        return
    try:
        anchor = _serialize(getter(session_id, USAGE_ANCHOR_MODEL_CONFIG_KEY, None))
    except Exception:
        logger.debug("usage anchor load failed", exc_info=True)
        return
    if anchor is None:
        return
    anchor = UsageAnchor(anchor)
    if _anchor_matches(conversation_history, anchor):
        agent._usage_anchor = anchor
    else:
        persist_usage_anchor(agent, None)


def persisted_anchor_tokens(session_db: Any, session_id: Any, messages: Any, *, persistence: Any = None) -> Optional[int]:
    """Anchored token figure from the session row's persisted anchor, for callers without a live
    agent (gateway hygiene); None when absent, unreadable, or stale against ``messages``."""
    from agent.agent_init_session import writer_interface
    store = writer_interface(persistence, session_db)
    getter = (store.sessions.get_model_config_value if store is not None
              else getattr(session_db, "get_session_model_config_value", None))
    if not session_id or not callable(getter) or not isinstance(messages, list):
        return None
    try:
        anchor = _serialize(getter(session_id, USAGE_ANCHOR_MODEL_CONFIG_KEY, None))
    except Exception:
        logger.debug("usage anchor load failed", exc_info=True)
        return None
    return anchored_context_tokens(messages, anchor) if anchor else None
