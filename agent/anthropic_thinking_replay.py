"""Durable request-local suppression for Anthropic thinking rejected by signature validation.

Canonical history stays untouched. We persist only fingerprints of rejected opaque
signature/data values, then filter those blocks from each rebuilt request copy. This is
needed beyond the immediate retry because context selection and process resume can rebuild
from canonical history later. The state belongs to one session (and is carried onto its
compression continuation); it applies only where the upstream signs the blocks.

The fingerprinting is deliberately coarse: one signature 400 marks every signed block in the
rejected request, so the session falls back to stripping that history (one cache miss, then
stable) while blocks produced later still replay. The 400's ``messages.N.content.M`` path indexes
the converted wire, but recovery only sees the pre-conversion ``api_messages``; system extraction,
tool-result folding and same-role merges shift both indexes, so targeting one block from that path
could suppress a valid block and resend the bad one.

Recovery covers every native model, including last-turn-only ones: their latest turn still carries
signed blocks in ordered carriers, which the old ``reasoning_details``-only repair left in place.

Chat Completions routes share the store for sealed ``reasoning_details`` entries: OpenRouter refuses them
once routing reaches another endpoint than the one that made them.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

from persistence.workers.vocabulary import ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY

logger = logging.getLogger(__name__)

_THINKING_TYPES = frozenset({"thinking", "redacted_thinking"})
_CARRIERS = ("reasoning_details", "anthropic_content_blocks", "_anthropic_content_blocks")


def _fingerprint(block: Any) -> str | None:
    if not isinstance(block, dict) or block.get("type") not in _THINKING_TYPES:
        return None
    kind = block["type"]
    value = block.get("signature" if kind == "thinking" else "data")
    if value in (None, "", b""):
        return None
    payload = value if isinstance(value, str) else repr(value)
    return hashlib.sha256(f"{kind}\0{payload}".encode("utf-8", "replace")).hexdigest()


def tracks_rejected_thinking(agent: Any) -> bool:
    """Signed-replay routes only (Anthropic and its cloud platforms, MiniMax): Kimi, DeepSeek and
    third-party routes keep their own replay contract and the one-request ``reasoning_details`` repair."""
    from agent.anthropic_thinking_policy import SIGNED_REPLAY_ROUTES, anthropic_thinking_route

    return getattr(agent, "api_mode", None) == "anthropic_messages" and anthropic_thinking_route(
        getattr(agent, "base_url", None), getattr(agent, "model", None)
    ) in SIGNED_REPLAY_ROUTES


def _sealed_details(message: Any) -> set[str]:
    """Fingerprints of a message's encrypted or signed ``reasoning_details`` entries and declared
    opaque message carriers (e.g. Copilot's ``reasoning_opaque`` top-level or inside a
    ``hermes.native_assistant`` record). Hashed apart from ``_fingerprint``: a refusal here says
    nothing about replaying the same block to Anthropic itself."""
    if not isinstance(message, dict):
        return set()
    from agent.reasoning_carriers import CARRIER_TYPE, declared_carrier_keys

    opaque_keys, _ = declared_carrier_keys()
    sealed: list[str] = []
    details = message.get("reasoning_details")
    if isinstance(details, list):
        for entry in details:
            if not isinstance(entry, dict):
                continue
            if value := (entry.get("data") or entry.get("signature")):
                sealed.append(value)
            if entry.get("type") == CARRIER_TYPE:
                for key in opaque_keys:
                    if isinstance(val := entry.get(key), str) and val:
                        sealed.append(val)
    for key in opaque_keys:
        if isinstance(val := message.get(key), str) and val:
            sealed.append(val)
    return {hashlib.sha256(f"chat\0{v}".encode("utf-8", "replace")).hexdigest() for v in sealed if v}


def rejected_thinking_fingerprints(session_db: Any, session_id: Any, *, persistence: Any = None) -> set[str]:
    """The persisted rejection fingerprints of ``session_id``."""
    from agent.agent_init_session import writer_interface
    store = writer_interface(persistence, session_db)
    getter = (store.sessions.get_model_config_value if store is not None
              else getattr(session_db, "get_session_model_config_value", None))
    if not session_id or not callable(getter):
        return set()
    try:
        raw = getter(session_id, ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY, [])
    except Exception:
        logger.debug("Anthropic thinking suppression restore failed", exc_info=True)
        return set()
    return {value for value in raw if isinstance(value, str) and value} if isinstance(raw, list) else set()


def session_rejected_thinking(holder: Any, session_db: Any, session_id: Any, *, persistence: Any = None) -> set[str]:
    """``holder``'s fingerprints for ``session_id``: the persisted ones merged into its in-memory set. The merge
    keeps local entries whose persist failed, and picks up what another live client on the same session stored
    (a compaction there commits in place, so the id never changes), so a later write-back carries the other
    client's entries instead of erasing them. Merged into the cached set itself, which the compressor shares."""
    persisted = rejected_thinking_fingerprints(session_db, session_id, persistence=persistence)
    cached = getattr(holder, "_anthropic_rejected_thinking", None)
    if isinstance(cached, tuple) and cached[0] == session_id:
        cached[1].update(persisted)
        return cached[1]
    return persisted


def _bind(agent: Any, session_id: Any, rejected: set[str]) -> None:
    # The compressor's tail walk must price the same replay as the agent's preflight, so it shares
    # the agent's set object (later in-place updates reach both).
    agent._anthropic_rejected_thinking = (session_id, rejected)
    compressor = getattr(agent, "context_compressor", None)
    if compressor is not None:
        compressor._anthropic_rejected_thinking = agent._anthropic_rejected_thinking


def _rejected(agent: Any) -> set[str]:
    # Keyed by session: /new, /resume, /branch and compression rotate ``session_id`` on a live agent.
    from agent.agent_init_session import agent_interface
    session_id = getattr(agent, "session_id", None)
    rejected = session_rejected_thinking(agent, getattr(agent, "_session_db", None), session_id,
                                         persistence=agent_interface(agent))
    _bind(agent, session_id, rejected)
    return rejected


def _persist(agent: Any, rejected: set[str]) -> None:
    if getattr(agent, "_persist_disabled", False):
        return
    from agent.agent_init_session import agent_interface
    store = agent_interface(agent)
    patcher = (store.sessions.patch_model_config if store is not None
               else getattr(getattr(agent, "_session_db", None), "patch_session_model_config", None))
    session_id = getattr(agent, "session_id", None)
    if not session_id or not callable(patcher):
        return
    try:
        patcher(session_id, {ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY: sorted(rejected)})
    except Exception:
        logger.debug("Anthropic thinking suppression persist failed", exc_info=True)


def _mirrored_readable_thinking(message: dict) -> str | None:
    from agent.anthropic_message_convert import assistant_replay_carrier

    _, carrier = assistant_replay_carrier(message)
    readable = [
        block["thinking"]
        for block in carrier
        if block.get("type") == "thinking" and isinstance(block.get("thinking"), str) and block["thinking"]
    ]
    return "\n\n".join(readable) if readable else None


def strip_rejected_thinking(message: Any, rejected: set[str] | None) -> int:
    """Drop rejected thinking blocks (every thinking block when ``rejected`` is None) from one request
    copy. Rebinds carrier keys on ``message`` only; the nested canonical lists are never mutated."""
    if not isinstance(message, dict):
        return 0

    mirror = _mirrored_readable_thinking(message) if message.get("role") == "assistant" else None
    removed = 0
    for key in _CARRIERS:
        blocks = message.get(key)
        if not isinstance(blocks, list):
            continue
        kept = []
        for block in blocks:
            fingerprint = _fingerprint(block)
            if (
                isinstance(block, dict)
                and block.get("type") in _THINKING_TYPES
                and (rejected is None or (fingerprint is not None and fingerprint in rejected))
            ):
                removed += 1
            else:
                kept.append(block)
        if kept:
            message[key] = kept
        else:
            message.pop(key, None)

    # Once a signed carrier is rejected, do not let its canonical readable mirror
    # re-enter native conversion as unsigned reasoning after context replacement.
    # The stored mirror is masked at build time (redact_reasoning_fields); the signed carrier is not.
    if removed and mirror is not None:
        from agent.redact import redact_sensitive_text

        # force=True too: a row masked before security.redact_secrets was turned off must still match.
        mirrors = (mirror, redact_sensitive_text(mirror), redact_sensitive_text(mirror, force=True))
        for key in ("reasoning", "reasoning_content"):
            if message.get(key) in mirrors:
                message.pop(key, None)
    return removed


def _strip_chat_carriers(message: Any, carrier_keys: tuple[str, ...]) -> bool:
    if not isinstance(message, dict):
        return False
    hit = False
    for key in carrier_keys:
        if key in message:
            message.pop(key, None)
            hit = True
    return hit


def apply_rejected_thinking_suppression(agent: Any, messages: Any) -> int:
    """Filter rejected thinking from a request copy rebuilt from canonical history."""
    chat = getattr(agent, "api_mode", None) == "chat_completions"
    if not isinstance(messages, list) or not (chat or tracks_rejected_thinking(agent)):
        return 0
    if chat and not any(map(_sealed_details, messages)):
        return 0  # nothing sealed to compare: most chats never read the store
    rejected = _rejected(agent)
    if not rejected:
        return 0
    if chat:
        from agent.reasoning_carriers import declared_carrier_keys

        opaque_keys, text_keys = declared_carrier_keys()
        carrier_keys = ("reasoning_details", *opaque_keys, *text_keys)
        return sum(_strip_chat_carriers(message, carrier_keys)
                   for message in messages if _sealed_details(message) & rejected)
    return sum(strip_rejected_thinking(message, rejected) for message in messages)


def _signed_fingerprints(messages: list) -> set[str]:
    return {
        fingerprint
        for message in messages
        if isinstance(message, dict)
        for key in _CARRIERS
        for block in (message.get(key) if isinstance(message.get(key), list) else ())
        if (fingerprint := _fingerprint(block)) is not None
    }


def remember_rejected_thinking(agent: Any, api_messages: Any) -> int:
    """Fingerprint the rejected request and repair its retry copy without mutating history."""
    if not isinstance(api_messages, list):
        return 0

    current = _signed_fingerprints(api_messages)
    # The provider-visible history changed while the canonical content fingerprint did
    # not, so a previous prompt-token anchor is no longer valid for this request shape.
    from agent.compaction.context_accounting import set_usage_anchor

    set_usage_anchor(agent, None)
    if not current:
        # Nothing to fingerprint: repair this retry copy only. A persisted strip-all would also
        # drop every valid signature the session produces later.
        return sum(strip_rejected_thinking(message, None) for message in api_messages)
    rejected = _rejected(agent)
    rejected.update(current)
    _persist(agent, rejected)
    return sum(strip_rejected_thinking(message, rejected) for message in api_messages)


def thinking_retired_by_compaction(kept: list) -> set[str]:
    """The fingerprints a committed compaction retires: every signed block and sealed chat carrier
    in the rows it kept.

    A signature binds the system prompt, the tools and every message before its block. Compaction
    summarizes the head and rebuilds the system prompt, so each block in the rows it kept was signed
    against a prefix the API never sees again, and preserved-thinking enforcement refuses the first
    one with a 400 (#139791). Retiring them through the same store the 400 recovery writes spares
    that failed request and its second full-prompt cache write; blocks produced after the boundary
    still replay. Recorded whatever route compacts: a session that compacts on another provider and
    switches back to a signed route would otherwise replay them, and the suppression itself stays
    gated by the route each request is built for (``apply_rejected_thinking_suppression``). Both commit
    paths use it: the agent's ``compress_context`` and the gateway's ``session.mutate compress`` receipt."""
    retired = _signed_fingerprints(kept)
    for message in kept:
        retired.update(_sealed_details(message))
    return retired


def retire_thinking_at_compaction(agent: Any, kept: list) -> int:
    """Store ``thinking_retired_by_compaction`` for ``agent``'s session before its next request is
    built. Returns how many fingerprints were retired."""
    current = thinking_retired_by_compaction(kept)
    if not current:
        return 0
    rejected = _rejected(agent)
    rejected.update(current)
    _persist(agent, rejected)
    return len(current)


def drop_rejected_details(agent: Any, api_messages: Any) -> int:
    """Drop ``reasoning_details`` from the refused request's retry copy. On Chat Completions the sealed
    entries it carried stay suppressed, so later turns are not refused again; newer ones still replay."""
    if getattr(agent, "api_mode", None) == "chat_completions":
        current = {fingerprint for message in api_messages for fingerprint in _sealed_details(message)}
        if current:
            from agent.compaction.context_accounting import set_usage_anchor
            set_usage_anchor(agent, None)
            rejected = _rejected(agent)
            rejected.update(current)
            _persist(agent, rejected)
    from agent.reasoning_carriers import declared_carrier_keys

    opaque_keys, text_keys = declared_carrier_keys()
    carrier_keys = ("reasoning_details", *opaque_keys, *text_keys)
    return sum(_strip_chat_carriers(message, carrier_keys) for message in api_messages)


def inherit_rejected_thinking(fork: Any, parent: Any) -> None:
    """A same-route fork replays *parent*'s history without the entries it already had refused (same request
    prefix). A copy: what the fork learns never reaches the parent. Call again after moving the fork to another
    ``session_id``, which the set is keyed by."""
    from agent.agent_init_session import agent_interface
    session_id = getattr(fork, "session_id", None)
    _bind(fork, session_id, set(session_rejected_thinking(
        parent, getattr(parent, "_session_db", None), session_id, persistence=agent_interface(parent))))
