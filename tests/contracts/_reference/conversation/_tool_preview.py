"""Tool-output previews of the in-memory reference: long generic tool results cut to ``tool_preview_chars``.

The SQLite backend slices the same rows in SQL (``persistence/sqlite/conversation/_store/tool_preview.py``);
both read the policy tables in ``persistence.conversation.messages``, and the parity tests hold the two to the
same preview.
"""

from __future__ import annotations

import itertools
import json
import re
from typing import Any, Mapping, Sequence

from persistence.conversation.messages import (
    CONTENT_JSON_PREFIX,
    GENERIC_LARGE_TEXT_TOOL_NAMES,
    TOOL_PREVIEW_ENVELOPE_FAMILIES,
    WHOLE_CARD_TOOL_NAMES,
)

# The agent-delivery command (``hermes -p <agent> chat -q "Message from ..."``); SQLite matches it with LIKE.
_DELIVERY_COMMAND_RE = re.compile(r"-p\s+.*chat.*-q\s+.*Message from", re.IGNORECASE | re.DOTALL)


def apply_tool_preview_python(
    rows: Sequence[Mapping[str, Any]],
    *,
    limit: int,
    extra_whole_tool_names: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """The in-memory reference's tool-output preview over decoded row dicts, mirroring the SQLite projection."""
    if type(limit) is not int or limit <= 0:
        raise ValueError("tool_preview_chars must be a positive int")
    whole_names = WHOLE_CARD_TOOL_NAMES | frozenset(extra_whole_tool_names)
    generic_names = frozenset(GENERIC_LARGE_TEXT_TOOL_NAMES)

    out: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        msg = dict(row)
        content = msg.get("content")
        tool_name = msg.get("tool_name") or ""
        if (
            msg.get("role") != "tool"
            or not isinstance(content, str)
            or len(content) <= limit
            or content.startswith(CONTENT_JSON_PREFIX)
            or not tool_name
            or tool_name in whole_names
            or "MEDIA:" in content
        ):
            out.append(msg)
            continue

        # Agent-delivery terminal call: the issuing call is the nearest earlier assistant row.
        call_id = msg.get("tool_call_id")
        if tool_name == "terminal" and call_id:
            issuer = next((prev for prev in reversed(rows[:idx]) if prev.get("role") == "assistant"), None)
            calls = issuer.get("tool_calls") if issuer else None
            elements = calls if isinstance(calls, list) else list(calls.values()) if isinstance(calls, dict) else []
            if any(_issued_by(call, call_id) and _DELIVERY_COMMAND_RE.search(json.dumps(call)) for call in elements):
                out.append(msg)
                continue

        # Plugin-media non-generic tool followed later in its turn by an assistant MEDIA: attachment.
        if tool_name not in generic_names:
            turn_rest = itertools.takewhile(lambda nxt: nxt.get("role") != "user", rows[idx + 1:])
            if any(
                nxt.get("role") == "assistant"
                and isinstance(nxt.get("content"), str)
                and "MEDIA:" in nxt["content"]
                for nxt in turn_rest
            ):
                out.append(msg)
                continue

        msg["content"] = _slice_content_python(content, limit, tool_name)
        msg["content_truncated"] = True
        msg["content_bytes"] = len(content.encode("utf-8"))
        msg["content_chars"] = len(content)
        out.append(msg)
    return out


def _issued_by(call: Any, call_id: str) -> bool:
    """Whether *call* issued the result *call_id*: its ``call_id`` or ``id`` equal, or a bridged ``call_id|item`` id."""
    ids = (call.get("call_id"), call.get("id")) if isinstance(call, dict) else ()
    return any(isinstance(i, str) and (i == call_id or i.startswith(call_id + "|")) for i in ids)


def _slice_content_python(content: str, limit: int, tool_name: str) -> str:
    """Slice one tool output like the SQLite envelope projection (``ltrim`` strips spaces only, as in SQLite)."""
    family = next((f for f in TOOL_PREVIEW_ENVELOPE_FAMILIES if tool_name in f[0]), None)
    if family is None or not content.lstrip(" ").startswith("{"):
        return content[:limit]
    try:
        parsed = json.loads(content)
    except ValueError:
        return content[:limit]
    _names, body_keys, scalar_keys = family
    if not isinstance(parsed, dict) or not any(isinstance(parsed.get(k), str) for k in body_keys):
        return content[:limit]
    both_std = isinstance(parsed.get("stdout"), str) and isinstance(parsed.get("stderr"), str)
    rebuilt: dict[str, Any] = {}
    for key in body_keys:
        if isinstance(parsed.get(key), str):
            rebuilt[key] = parsed[key][:max(limit // 2, 1) if both_std and key in ("stdout", "stderr") else limit]
    for key, cap in (("error", limit), *((k, 256) for k in scalar_keys)):
        value = parsed.get(key)
        if isinstance(value, (bool, int, float)):
            rebuilt[key] = value
        elif isinstance(value, str):
            rebuilt[key] = value[:cap]
    return json.dumps(rebuilt, separators=(",", ":"), ensure_ascii=False)
