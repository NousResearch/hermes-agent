"""Boundary repair for providers that stream reasoning as discrete summary parts.

Reasoning-summary models (OpenAI gpt-5.x and Responses-API relays onto the chat wire) emit one
``reasoning_content`` delta per *completed* summary part, each opening with a bold heading.
The chat wire lacks the Responses API's ``summary_index`` delimiter (verified live on Nous
Portal ``openai/gpt-5.6-sol``), so plain concatenation glues ``**One****Two**`` into one
half-bold paragraph. The boundary is re-derived from a delta opening a bold heading, matching
the blank-line join Hermes' own Responses adapter does.
"""

from __future__ import annotations

import re
from typing import Any

from session_rules.turns import flatten_message_text

__all__ = ["append_streamed_reasoning_detail", "readable_reasoning_text", "redact_reasoning_fields",
           "separate_glued_reasoning_blocks"]


def separate_glued_reasoning_blocks(previous: str, delta: Any) -> str:
    """Return *delta*, prefixed with a paragraph break when it glues onto *previous*.

    A break is inserted when *delta* opens a *closed* bold heading and *previous* is mid-line
    (heading butting heading, or prose butting heading). Token-streamed reasoning is left
    alone: its deltas carry their own whitespace, and a fragment that merely opens emphasis
    (``**`` alone) is not a part boundary — summary parts carry the whole heading in one delta.
    """
    # Relays also emit content-part lists/dicts; fragments carry their own whitespace.
    delta = flatten_message_text(delta, sep="")
    glued = previous and delta and not previous[-1].isspace() and delta.startswith("**") and "**" in delta[2:]
    return f"\n\n{delta}" if glued else delta


# reasoning_details entry types whose consecutive fragments are ONE logical block.
_MERGEABLE_DETAIL_TEXT_KEYS = {"reasoning.text": "text", "reasoning.summary": "summary"}
_BACKFILL_DETAIL_KEYS = ("signature", "id", "format", "index")
# Bedrock Converse persists unsigned reasoning (non-Claude models) as Anthropic-shape ``thinking``.
_REDACTABLE_DETAIL_TEXT_KEYS = {**_MERGEABLE_DETAIL_TEXT_KEYS, "thinking": "thinking"}


def streamed_reasoning_detail_text(detail: Any) -> str:
    """Readable text from a detail delta; never expose opaque replay material."""
    dtype = detail.get("type") if isinstance(detail, dict) else getattr(detail, "type", None)
    key = _MERGEABLE_DETAIL_TEXT_KEYS.get(dtype) if isinstance(dtype, str) else None
    if key is None:
        return ""
    text = detail.get(key) if isinstance(detail, dict) else getattr(detail, key, None)
    return text if isinstance(text, str) else ""


def append_streamed_reasoning_detail(details_acc: list, detail: Any) -> None:
    """Accumulate one streamed ``reasoning_details`` delta entry into *details_acc*.

    OpenRouter streams ``reasoning_details`` as word-level deltas: consecutive
    ``reasoning.text`` / ``reasoning.summary`` entries are fragments of one logical
    block and are merged (later fragments backfill ``signature``/``id`` the first
    omitted); encrypted/opaque entries stay discrete. Unmerged, a long thought
    replays as hundreds of one-word entries and providers that validate the
    sequence shape on the next turn reject it. SDK objects are normalized to dicts.
    """
    if not isinstance(detail, dict):
        if hasattr(detail, "model_dump"):
            detail = detail.model_dump(warnings=False)
        elif hasattr(detail, "__dict__"):
            detail = dict(detail.__dict__)
        else:
            return
    dtype = detail.get("type")
    merge_key = _MERGEABLE_DETAIL_TEXT_KEYS.get(dtype)
    last = details_acc[-1] if details_acc else None
    if last is not None and merge_key and last.get("type") == dtype and isinstance(detail.get(merge_key), str):
        last[merge_key] = (last.get(merge_key) or "") + detail[merge_key]
        for k in _BACKFILL_DETAIL_KEYS:
            if last.get(k) in (None, "") and detail.get(k) not in (None, ""):
                last[k] = detail[k]
        return
    details_acc.append(dict(detail))


def _redact_unsigned_detail(detail: Any) -> Any:
    """Copy of an unsigned ``reasoning.text`` / ``reasoning.summary`` / ``thinking`` entry with its
    text redacted."""
    if not isinstance(detail, dict) or any(detail.get(k) for k in ("signature", "encrypted_content", "data")):
        return detail
    dtype = detail.get("type")
    key = _REDACTABLE_DETAIL_TEXT_KEYS.get(dtype) if isinstance(dtype, str) else None
    text = detail.get(key) if key else None
    if not isinstance(text, str) or not text:
        return detail
    redacted = _redact_reasoning_text(text)
    return detail if redacted == text else {**detail, key: redacted}


# Chat-completions relays of Responses models (Venice, #157091) inline the signed reasoning item in
# plain ``reasoning_content`` as ``__ENCRYPTED_REASONING__id=rs_…`` + ciphertext; the provider
# verifies it on replay, and its ``gAAAA…`` body matches the Fernet token pattern. Only a whole
# recognized block is exempt: a bare marker mentioned in readable text is ordinary text.
_ENCRYPTED_REASONING_BLOCK = re.compile(
    r"(__ENCRYPTED_REASONING__id=rs_[A-Za-z0-9_-]+\s*gAAAA[A-Za-z0-9_=-]+)")


def _redact_reasoning_text(text: str) -> str:
    """Redact readable reasoning; inline encrypted-reasoning blocks are replay material, kept byte-exact."""
    from agent.redact import redact_sensitive_text
    parts = _ENCRYPTED_REASONING_BLOCK.split(text)
    # split() with one capture group alternates readable text (even) and sealed blocks (odd).
    return "".join(p if i % 2 else redact_sensitive_text(p) for i, p in enumerate(parts))


def readable_reasoning_text(text: str) -> str:
    """The part of *text* a person can read, redacted; inline encrypted-reasoning blocks are left out."""
    from agent.redact import redact_sensitive_text
    return redact_sensitive_text(_ENCRYPTED_REASONING_BLOCK.sub("", text)).strip()


def redact_reasoning_fields(msg: dict) -> None:
    """Redact the mutable reasoning copies on an assistant storage dict (in place; no-op with
    ``security.redact_secrets`` off).

    ``reasoning`` / ``reasoning_content`` are unsigned plain text (must-echo providers check
    presence, not bytes) and unsigned detail text is a readable copy, so masking them is
    replay-safe. Signed or opaque entries (``signature``, ``encrypted_content``, encrypted /
    native-carrier types) stay byte-exact: providers verify them on replay. Detail dicts are
    replaced, never mutated, because they may be the SDK response's own objects.
    """
    for key in ("reasoning", "reasoning_content"):
        value = msg.get(key)
        if isinstance(value, str) and value.strip():
            msg[key] = _redact_reasoning_text(value)
    details = msg.get("reasoning_details")
    if isinstance(details, list):
        msg["reasoning_details"] = [_redact_unsigned_detail(d) for d in details]


def collect_streamed_reasoning(delta, carriers, reasoning_text, reasoning_parts, reasoning_details,
                               detail_display_parts, *, suppressed: bool) -> tuple[str, str]:
    """Keep replay fields and live display aligned, dropping both when reasoning is disabled."""
    if suppressed:
        return "", ""
    # A profile-declared text carrier doubles as the readable reasoning.
    reasoning_text = carriers.feed(delta, reasoning_text)
    if reasoning_text:
        # Summary-part models omit the separator between markdown blocks; re-insert it.
        reasoning_text = separate_glued_reasoning_blocks(
            reasoning_parts[-1] if reasoning_parts else "", reasoning_text)
        reasoning_parts.append(reasoning_text)
    # Structured reasoning_details deltas carry the provider's replay data; the
    # non-streaming path already keeps them, so dropping them here lost
    # reasoning continuity on nearly every turn. Pydantic parks unknown fields
    # in ``model_extra``.
    rd_delta = getattr(delta, "reasoning_details", None)
    if rd_delta is None and isinstance(getattr(delta, "model_extra", None), dict):
        rd_delta = delta.model_extra.get("reasoning_details")
    detail_text_parts = []
    for rd in rd_delta if isinstance(rd_delta, (list, tuple)) else ():
        detail_text_parts.append(streamed_reasoning_detail_text(rd))
        append_streamed_reasoning_detail(reasoning_details, rd)
    # Details may carry the full text while ordinary reasoning is only
    # a sparse fragment or a mirror. Deliver one representation per
    # chunk, without rewriting either persisted/replayed field.
    # Summary-part boundaries need the same repair the plain path applies:
    # de-glue against the detail display's own accumulator (not
    # ``reasoning_parts`` — with mirrored fields that would insert a
    # spurious break on the first chunk), so the live box and the
    # persisted ``reasoning_content`` agree.
    detail_text = "".join(detail_text_parts)
    if detail_text:
        detail_text = separate_glued_reasoning_blocks(
            detail_display_parts[-1] if detail_display_parts else "", detail_text)
        detail_display_parts.append(detail_text)
    return reasoning_text or "", detail_text
