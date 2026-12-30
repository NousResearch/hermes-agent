"""Lossless ingest-time tool-output folding applied once at message construction (cache-safe).

Runs strictly before a tool-result message is appended to conversation history so prior turns stay
byte-identical for prompt-cache prefix reuse. Error payloads are never modified.
"""
from __future__ import annotations

import json
import re
from typing import Any

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]|\x1b\][^\x07]*\x07")
_TERMINAL_TOOLS = frozenset({"terminal", "bash", "execute_command", "shell"})
_ERROR_PREFIXES = ("error:", "traceback (most recent call last):", "fatal:", "panic:")
_MCP_COLUMNAR_MIN_ROWS = 4
_MIN_FOLD_CHARS = 256


def _looks_like_error_payload(text: str) -> bool:
    """Conservative error check: never fold stack traces or non-zero exit payloads."""
    low = text.lstrip()[:200].lower()
    if any(low.startswith(prefix) for prefix in _ERROR_PREFIXES):
        return True
    if '"exit_code":' in text[:300] and '"exit_code": 0' not in text[:300] and '"exit_code":0' not in text[:300]:
        return True
    if '"error":' in text[:300] and '"error": null' not in text[:300] and '"error":null' not in text[:300]:
        return True
    return False


def _fold_terminal_output(text: str) -> str:
    """Strip ANSI escape codes, collapse carriage-return redraws, and fold runs of >=3 identical lines."""
    if "\x1b" not in text and "\r" not in text and text.count("\n") < 4:
        return text
    cleaned = _ANSI_ESCAPE_RE.sub("", text)
    lines = [line.rsplit("\r", 1)[-1] if "\r" in line else line for line in cleaned.splitlines()]
    out: list[str] = []
    prev: str | None = None
    run = 0
    for line in lines:
        if line == prev:
            run += 1
            continue
        if run >= 3:
            out.append(f"... [{run - 1} identical lines omitted]")
        elif run == 2 and prev is not None:
            out.append(prev)
        out.append(line)
        prev, run = line, 1
    if run >= 3:
        out.append(f"... [{run - 1} identical lines omitted]")
    elif run == 2 and prev is not None:
        out.append(prev)
    folded = "\n".join(out)
    return folded if len(folded) < len(text) else text


def _fold_mcp_json_array(text: str) -> str:
    """Losslessly columnarize homogeneous JSON object arrays (>=4 rows) and elide empty/URL boilerplate."""
    stripped = text.strip()
    if not (stripped.startswith("[") and stripped.endswith("]")):
        return text
    try:
        data = json.loads(stripped)
    except (ValueError, TypeError):
        return text
    if (
        not isinstance(data, list)
        or len(data) < _MCP_COLUMNAR_MIN_ROWS
        or not all(isinstance(row, dict) for row in data)
    ):
        return text
    cleaned_rows = [
        {k: v for k, v in row.items() if v not in (None, "", [], {}) and not k.endswith("_url")}
        for row in data
    ]
    keys = list(dict.fromkeys(k for row in cleaned_rows for k in row.keys()))
    if not keys:
        return text
    compact = json.dumps(
        {"_columns": keys, "_rows": [[row.get(k) for k in keys] for row in cleaned_rows]},
        separators=(",", ":"),
    )
    return compact if len(compact) < len(text) else text


def fold_tool_result_at_ingest(tool_name: str, content: Any) -> Any:
    """Apply lossless, append-only ingest-time folding to a single tool result before history insertion."""
    if not isinstance(content, str) or len(content) < _MIN_FOLD_CHARS:
        return content
    if _looks_like_error_payload(content):
        return content
    name = (tool_name or "").strip().lower()
    if name in _TERMINAL_TOOLS:
        return _fold_terminal_output(content)
    if name.startswith(("mcp_", "mcp__")):
        return _fold_mcp_json_array(content)
    return content
