"""One-line stub for dynamic ``mcp_*`` tool results."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable

# Dynamic MCP names (``mcp__<server>__<tool>`` and the older ``mcp_<server>_<tool>``) have no row
# in the exact-name table, so they used to fall through to a char-count line (#88042).
MCP_RESULT_PREFIX = "mcp_"
# ``_is_summary_stub`` keeps a ``[tool] ... (N chars result)`` line only under 400 characters.
_MCP_STUB_MAX_CHARS = 399
_MCP_HASH_LEN = 12
# Keys the MCP handler stores together. ``_meta`` is paging metadata, not the document.
_MCP_ENVELOPE_KEYS = frozenset({"result", "structuredContent", "_meta"})

Message = dict[str, Any]


def _clipped(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _rows_tokens(rows: Iterable[Message]) -> int:
    from agent.compaction.stubs import _cc

    return sum(map(_cc()._estimate_msg_budget_tokens, rows))


def mcp_tool_result_stub(tool_name: str, args: dict, content: str, content_len: int) -> str:
    """One-line MCP stub: arguments, payload fingerprint, line count, stored size, outcome.

    The fingerprint identifies this stored result during pruning. It does not stop a later
    call: ``_dedupe_tool_results`` only collapses identical rows already in the transcript.
    The document stays out of the line because MCP text is untrusted.
    """
    from agent.compaction.stubs import stub_arguments

    text, lines, failure = _mcp_stub_parts(content)
    digest = hashlib.md5(text.encode("utf-8", errors="replace"), usedforsecurity=False).hexdigest()[:_MCP_HASH_LEN]
    tail = f" hash={digest} lines={lines} ({content_len:,} chars result){failure}"
    head = f"[{tool_name}]{stub_arguments(args)}"
    room = _MCP_STUB_MAX_CHARS - len(tail)
    if len(head) > room:
        head = head[:room]
    return head + tail


def _mcp_stub_parts(content: str) -> tuple[str, int, str]:
    """``(fingerprint text, line count, failure suffix)`` for one MCP result.

    The wrapper is removed with ``_unwrapped``. The handler stores one JSON object, and the
    host may append notes after it (the elision notice, a subdirectory hint). Those notes are
    not the document: the leading object is parsed so they change neither the fingerprint nor
    the verdict.

    Fingerprint:
    - An envelope (keys only ``result``, ``structuredContent``, ``_meta``) with a string
      ``result`` identifies that text. When the handler also kept a distinct
      ``structuredContent`` (``tools/mcp/handlers.py``), the fingerprint includes its
      canonical JSON, so the same text with different structured data does not match.
      ``_meta`` is left out.
    - Any other JSON object identifies the leading object, notes excluded.
    - Non-JSON text identifies the unwrapped body.

    A wrapped failure is the fixed verdict `` FAILED``. The external reason stays out of the
    stub, including when host notes follow the JSON. An unwrapped payload keeps the usual
    `` FAILED: <reason>`` suffix.
    """
    from agent.compaction.stubs import _result_failure_suffix, _unwrapped

    body = _unwrapped(content)
    payload, leading = _mcp_leading_object(body)
    wrapped = body != content
    if payload is None:
        text = body
        failure = _result_failure_suffix(content)
    else:
        text = _mcp_fingerprint_text(payload, leading)
        failure = _mcp_failure_suffix(payload, wrapped)
    lines = text.count("\n") + 1 if text.strip() else 0
    if payload is not None and isinstance(payload.get("result"), str) and set(payload) <= _MCP_ENVELOPE_KEYS:
        document = payload["result"]
        lines = document.count("\n") + 1 if document.strip() else 0
    return text, lines, failure


def _mcp_leading_object(text: str) -> tuple[dict | None, str]:
    """The leading JSON object and its source text; ``(None, text)`` when the body is not one object."""
    try:
        payload, end = json.JSONDecoder().raw_decode(text)
    except (ValueError, RecursionError):
        return None, text
    if not isinstance(payload, dict):
        return None, text
    return payload, text[:end]


def _mcp_fingerprint_text(payload: dict, leading: str) -> str:
    """Text hashed for an MCP payload. See ``_mcp_stub_parts`` for the fingerprint rules."""
    result = payload.get("result")
    if set(payload) <= _MCP_ENVELOPE_KEYS and isinstance(result, str):
        if "structuredContent" not in payload:
            return result
        structured = json.dumps(
            payload["structuredContent"], sort_keys=True, ensure_ascii=False, default=str)
        return result + "\n" + structured
    return leading


def _mcp_failure_suffix(payload: dict, wrapped: bool) -> str:
    """`` FAILED`` for a wrapped MCP error; the reasoned suffix only when the payload was not wrapped."""
    from agent.compaction.stubs import _failure_suffix, _payload_failure_suffix

    suffix = _payload_failure_suffix(payload)
    if not suffix:
        return ""
    return _failure_suffix(None) if wrapped else suffix
