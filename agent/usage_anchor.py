"""Usage-anchored token accounting: the provider's real ``usage.prompt_tokens`` is the only
authoritative context size; the local ``bytes/4`` estimate covers ONLY messages appended since.

An anchor = provider usage at capture + a snapshot of the transcript position it priced:
``base_count`` (len(messages) at capture; the reply is not yet appended and is covered by
``completion_tokens``, so the delta walk skips an assistant row at that index), ``base_last_role``
and ``base_last_fp`` (content fingerprint of the last priced message; compaction, splices and
rewinds replace it → anchor fails closed → full estimation until the next real reading).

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
from typing import Any, Dict, List, Optional

from persistence.workers.vocabulary import CONTEXT_ROUTE_MODEL_CONFIG_KEY, USAGE_ANCHOR_MODEL_CONFIG_KEY

logger = logging.getLogger(__name__)

# Identity of a priced message = the provider-visible fields that round-trip the session DB
# byte-for-byte. Display/persistence metadata (timestamps, row ids, display kinds) is rewritten
# on reload and would only ever fail the match closed.
_SCALAR_FINGERPRINT_KEYS = ("role", "content", "api_content", "tool_call_id")
_FINGERPRINT_KEYS = (*_SCALAR_FINGERPRINT_KEYS, "tool_calls")
_IMMUTABLE_LEAVES = frozenset((type(None), str, int, float, bool))
_MISSING = object()
_UNMEMOIZABLE = object()
_MAX_TOOL_CALLS_DEPTH = 5


class _Anchor(dict):
    _rows: list[Any] | tuple[Any, ...] = ()
    _prefix_fp: Optional[str] = None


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


def _snapshot_tool_calls(value: Any, depth: int = _MAX_TOOL_CALLS_DEPTH) -> Any:
    """Capture an object-identity snapshot of ``tool_calls`` down to immutable leaves.

    Returns ``_UNMEMOIZABLE`` if the tree exceeds ``depth`` or contains any non-plain
    container, non-string dict key, or mutable leaf; the caller then re-hashes the row.
    """
    if type(value) in _IMMUTABLE_LEAVES:
        return value
    if depth <= 0:
        return _UNMEMOIZABLE
    if type(value) is list:
        children = []
        for item in value:
            child = _snapshot_tool_calls(item, depth - 1)
            if child is _UNMEMOIZABLE:
                return _UNMEMOIZABLE
            children.append(child)
        return (list, value, tuple(children))
    if type(value) is dict:
        children = []
        for k, v in value.items():
            if type(k) is not str:
                return _UNMEMOIZABLE
            child = _snapshot_tool_calls(v, depth - 1)
            if child is _UNMEMOIZABLE:
                return _UNMEMOIZABLE
            children.append((k, child))
        return (dict, value, tuple(children))
    return _UNMEMOIZABLE


def _matches_tool_calls(value: Any, snap: Any) -> bool:
    if value is snap:
        return True
    if type(snap) is not tuple:
        return False
    kind, obj, children = snap
    if value is not obj or len(value) != len(children):
        return False
    if kind is list:
        return all(item is child or _matches_tool_calls(item, child) for item, child in zip(value, children))
    for k, child in children:
        item = value.get(k, _MISSING)
        if item is not child and (item is _MISSING or not _matches_tool_calls(item, child)):
            return False
    return True


def _priced_row(msg: dict[str, Any], old: Any) -> tuple[tuple[Any, ...], bool]:
    if old is not None and old[0] is msg:
        _, _, saved_scalars, saved_tc, _ = old
        tc = msg.get("tool_calls")
        if (
            msg.get("role") is saved_scalars[0]
            and msg.get("content") is saved_scalars[1]
            and msg.get("api_content") is saved_scalars[2]
            and msg.get("tool_call_id") is saved_scalars[3]
            and (tc is saved_tc or _matches_tool_calls(tc, saved_tc))
        ):
            return old, True
    role = msg.get("role")
    scalars = (role, msg.get("content"), msg.get("api_content"), msg.get("tool_call_id"))
    saved_scalars = tuple(v if (v is None or type(v) is str) else _UNMEMOIZABLE for v in scalars)
    saved_tc = _snapshot_tool_calls(msg.get("tool_calls"))
    return (msg, role, saved_scalars, saved_tc, message_fingerprint(msg)), False


def _priced_rows(messages: list[dict[str, Any]], count: int, memo: Any = ()) -> tuple[list[Any], bool]:
    rows: list[Any] = []
    memo_len = len(memo)
    all_hit = True
    for i in range(count):
        msg = messages[i]
        if not isinstance(msg, dict):
            return [], False
        row, hit = _priced_row(msg, memo[i] if i < memo_len else None)
        if not row[4]:
            return [], False
        rows.append(row)
        all_hit = all_hit and hit
    return rows, all_hit


def _prefix_fingerprint(rows: list[Any]) -> Optional[str]:
    if not rows:
        return None
    raw = json.dumps([(row[1], row[4]) for row in rows], separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest()


def _priced_prefix_fingerprint(messages: list[dict[str, Any]], base_count: int) -> Optional[str]:
    """Stable digest of the whole provider-priced prefix.

    The last priced message fingerprint proves only that one row survived at
    ``base_count - 1``. A compaction can preserve that row while rewriting the
    earlier prefix, so the anchor must also bind to the full priced prefix it
    represents.
    """
    if base_count <= 0 or len(messages) < base_count:
        return None
    rows, _ = _priced_rows(messages, base_count)
    return _prefix_fingerprint(rows)


def capture_usage_anchor(
    prompt_tokens: Any,
    completion_tokens: Any,
    messages: list[dict[str, Any]],
    *,
    prior: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """Build a usage anchor from provider-reported usage, or None when usage is unusable."""
    try:
        pt = int(prompt_tokens or 0)
        ct = int(completion_tokens or 0)
    except (TypeError, ValueError):
        return None
    if pt <= 0 or not isinstance(messages, list) or not messages:
        return None  # some endpoints omit usage — caller keeps its anchor
    last = messages[-1]
    memo = prior._rows if isinstance(prior, _Anchor) else ()
    rows, all_hit = _priced_rows(messages, len(messages), memo)
    unchanged = len(memo) == len(messages) and all_hit
    prefix_fp = (
        prior._prefix_fp
        if unchanged and isinstance(prior, _Anchor) and prior._prefix_fp is not None
        else _prefix_fingerprint(rows)
    )
    anchor = _Anchor({
        "prompt_tokens": pt,
        "completion_tokens": max(0, ct),
        "base_count": len(messages),
        "base_last_role": last.get("role") if isinstance(last, dict) else None,
        "base_last_fp": rows[-1][4] if rows else message_fingerprint(last),
        "base_prefix_fp": prefix_fp,
    })
    anchor._rows, anchor._prefix_fp = rows, prefix_fp
    return anchor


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
    if not isinstance(fp, str) or not fp:
        return False
    memo = anchor._rows if isinstance(anchor, _Anchor) else ()
    # The last row first: a stale anchor fails on one hash instead of the whole prefix.
    last_old = memo[base_count - 1] if len(memo) == base_count else None
    last_row, last_hit = _priced_row(base_msg, last_old)
    if last_row[4] != fp:
        return False
    rows, all_hit = _priced_rows(messages, base_count - 1, memo)
    if len(rows) != base_count - 1:
        return False
    rows.append(last_row)
    unchanged = len(memo) == base_count and all_hit and last_hit
    prefix_fp = anchor.get("base_prefix_fp")
    matches = (
        isinstance(prefix_fp, str)
        and bool(prefix_fp)
        and (
            anchor._prefix_fp
            if unchanged and isinstance(anchor, _Anchor) and anchor._prefix_fp is not None
            else _prefix_fingerprint(rows)
        )
        == prefix_fp
    )
    if matches and isinstance(anchor, _Anchor) and not unchanged:
        anchor._rows, anchor._prefix_fp = rows, prefix_fp
    return matches


def anchored_context_tokens(messages: list[dict[str, Any]], anchor: Optional[dict[str, Any]], *, charge_stale_thinking: bool = True) -> Optional[int]:
    """Anchored prompt+completion tokens plus a rough estimate of ONLY the messages appended since;
    None when the anchor is missing or stale. The anchored response's own reply is skipped (already
    in completion_tokens). ``charge_stale_thinking`` is forwarded to the delta estimate."""
    if not isinstance(anchor, dict) or not isinstance(messages, list) or not _anchor_matches(messages, anchor):
        return None
    from agent.model_metadata import estimate_messages_tokens_rough

    total = int(anchor["prompt_tokens"]) + int(anchor.get("completion_tokens") or 0)
    delta = messages[int(anchor["base_count"]):]
    if delta and isinstance(delta[0], dict) and delta[0].get("role") == "assistant":
        delta = delta[1:]
    if delta:
        total += estimate_messages_tokens_rough(delta, charge_stale_thinking=charge_stale_thinking)
    return total


def anchored_reading(messages: list[dict[str, Any]], anchor: Any, *, charge_stale_thinking: bool = True) -> Optional[tuple[int, str]]:
    """``(tokens, context_source)`` from *anchor* while it still prices *messages*, else None: exact
    (``provider_usage``) at its own position, ``provider_usage_plus_estimate`` once messages followed."""
    normalized = _serialize(anchor)
    if not normalized:
        return None
    checked = anchor if isinstance(anchor, _Anchor) and normalized == anchor else normalized
    used = anchored_context_tokens(messages, checked, charge_stale_thinking=charge_stale_thinking)
    if used is None:
        return None
    delta = messages[normalized["base_count"]:]
    if delta and isinstance(delta[0], dict) and delta[0].get("role") == "assistant":
        delta = delta[1:]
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
            "base_prefix_fp": prefix_fp}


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
    from agent.context_pin import agent_context_marker
    return None if agent_context_marker(agent) else window


def persist_usage_anchor(agent: Any, anchor: Optional[dict[str, Any]]) -> None:
    """Write (or clear, ``None``) the session row's anchor blob. Best-effort: the row may not exist yet."""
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
    # Only beside a provider reading: a clear (compaction, rewind) leaves the row as it was.
    if anchor is not None and all(isinstance(value, str) for value in route.values()) and route["model"]:
        if window := _known_window(agent):
            route["context_length"] = window
        patch[CONTEXT_ROUTE_MODEL_CONFIG_KEY] = route
    try:
        patcher(session_id, patch)
    except Exception:
        logger.debug("usage anchor persist failed", exc_info=True)


def set_usage_anchor(agent: Any, anchor: Optional[dict[str, Any]], *, turn_base: bool = False) -> None:
    """Install ``anchor`` on the agent (``None`` clears) and mirror it to the session row."""
    agent._usage_anchor = anchor
    if turn_base or anchor is None:
        agent._turn_base_usage_anchor = anchor
    persist_usage_anchor(agent, anchor)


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
    anchor = _Anchor(anchor)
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
    return anchored_context_tokens(messages, _Anchor(anchor)) if anchor else None
