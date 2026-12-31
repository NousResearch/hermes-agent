"""Rows a deterministic prune puts back whole after planning its stubs.

- ``keep_frozen_rows`` restores the indices a caller freezes (the signed-reasoning replay span, the protected
  head, the pending tool round of an overflow prune).
- ``retain_instruction_reads`` restores the last delivered native ``read_file`` of each instruction file
  (``AGENTS.md``, ``CLAUDE.md``, ``.cursorrules`` ...) and range: those rows are the model's copy of the rules it
  must follow. The cost-only proactive prune applies it before the reclaim gate and before any archive is
  written; full compaction can still demote them.

A prune never adds, drops or reorders rows, so the indices of the original and the pruned list line up.
"""

from __future__ import annotations

import json
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any, Iterable

from agent.compaction.attempt import _tc_get

Message = dict[str, Any]
_FAILURE_FLAGS = ("error", "not_found", "is_binary", "is_image", "is_directory")


def keep_frozen_rows(
    messages: list[Message], pruned: list[Message], frozen: Iterable[int],
) -> tuple[list[Message], int]:
    """*pruned* with every index in *frozen* put back to its original row, and how many shortened rows that
    restored. A prune never adds, drops or reorders rows, so indices line up."""
    out = list(pruned)
    restored = 0
    for idx in frozen:
        if 0 <= idx < min(len(messages), len(out)) and out[idx] is not messages[idx]:
            restored += out[idx] != messages[idx]
            out[idx] = messages[idx]
    return out, restored


def _read_payload(content: Any) -> dict:
    """The delivered ``read_file`` result, or ``{}`` for a failure, a non-text file or an empty body."""
    if not isinstance(content, str):
        return {}
    try:
        # Native hints can follow the JSON result. Do not treat them as file contents.
        result, _ = json.JSONDecoder().raw_decode(content.lstrip())
    except ValueError:
        return {}
    if not isinstance(result, dict) or result.get("success") is False or any(result.get(f) for f in _FAILURE_FLAGS):
        return {}
    body = result.get("content")
    return result if result.get("content_returned") is not False and isinstance(body, str) and body.strip() else {}


def _arguments(arguments: Any) -> dict:
    """The JSON-object arguments string of a call, or ``{}``."""
    try:
        parsed = json.loads(arguments) if isinstance(arguments, str) else {}
    except (ValueError, RecursionError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _read_key(arguments: Any, content: Any, index: int) -> tuple | None:
    """Group only reads known to address the same backend file and range."""
    from agent.subdirectory_hints import _HINT_FILENAMES

    args = _arguments(arguments)
    path = args.get("path")
    if not isinstance(path, str) or not path:
        return None
    lexical = PureWindowsPath(path) if PureWindowsPath(path).drive else PurePosixPath(path)
    if lexical.name not in _HINT_FILENAMES or not (result := _read_payload(content)):
        return None
    offset, limit = args.get("offset", 1), args.get("limit")
    if type(offset) is not int or offset == 0 or (limit is not None and (type(limit) is not int or limit < 1)):
        return None
    partial = bool(result.get("truncated") or result.get("truncated_lines"))
    # Cwd, truncation and EOF-relative offsets can change what the same request returns.
    independent = not lexical.is_absolute() or partial or offset < 0
    return (path, offset, limit, partial, index if independent else None)


def _calls_by_id(message: Message) -> dict:
    """The step's ``function`` per call ID; a reused ID is ambiguous, so it maps to nothing."""
    calls: dict = {}
    reused = set()
    for call in message.get("tool_calls") or []:
        call_id = _tc_get(call, "id")
        if call_id in calls:
            reused.add(call_id)
        calls[call_id] = _tc_get(call, "function") or {}
    return {call_id: function for call_id, function in calls.items() if call_id not in reused}


def _latest_reads(messages: list[Message]) -> list[int]:
    """Index of the last delivered instruction read per source and range."""
    pending: dict = {}
    latest: dict = {}
    for index, message in enumerate(messages):
        role = message.get("role")
        if role != "tool":
            pending = _calls_by_id(message) if role == "assistant" else {}
            continue
        function = pending.pop(message.get("tool_call_id"), {})
        if _tc_get(function, "name") == "read_file":
            key = _read_key(_tc_get(function, "arguments"), message.get("content"), index)
            if key is not None:
                latest[key] = index
    return list(latest.values())


def retain_instruction_reads(messages: list[Message], pruned: list[Message]) -> int:
    """Restore in ``pruned`` the last delivered instruction read per source/range; returns how many rows changed."""
    restored = 0
    for index in _latest_reads(messages):
        if pruned[index] != messages[index]:
            pruned[index] = messages[index].copy()
            restored += 1
    return restored
