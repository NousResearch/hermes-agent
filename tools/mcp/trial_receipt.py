"""Tool-list digest and one-call test receipt for staging an MCP server in an organization.

A team member proves a remote server works from their own client before an owner releases it to
the team. The receipt carries the server's tool metadata, its digest, which read-only tool was
called once and how long it took, and this client's name and version. It never carries the call's
arguments, its result, headers, tokens or OAuth state.

The digest must match a JavaScript ``JSON.stringify`` implementation byte for byte:

1. keep each tool's ``name``, ``description``, ``inputSchema`` and the ``annotations`` hints
   ``readOnlyHint``, ``destructiveHint``, ``idempotentHint``, ``openWorldHint`` and ``title``,
   omitting absent fields (never ``null``);
2. sort tools by name and every object's keys recursively (UTF-16 code-unit order) and serialize
   with no whitespace;
3. ``digest = "sha256:" + hex(sha256(utf8(json)))``.

``canonical_json`` reproduces the JavaScript details Python's ``json`` differs on: object keys that
are array indices come first in numeric order, numbers print as JavaScript prints them (``1`` not
``1.0``, ``1e+21``, ``1.5e-7``) and lone surrogates are escaped.
"""

from __future__ import annotations

import hashlib
import math
from decimal import Decimal
from typing import Any, Iterable

ANNOTATION_KEYS = ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint", "title")
MAX_TOOLS = 200
MAX_MANIFEST_BYTES = 256 * 1024
MAX_NAME_CHARS = 128
MAX_DESCRIPTION_CHARS = 4000
MAX_TITLE_CHARS = 256
CLIENT_NAME = "hermes-agent"

_ESCAPES = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\f": "\\f", "\n": "\\n", "\r": "\\r", "\t": "\\t"}
_MAX_SAFE_INT = 2**53
_MAX_ARRAY_INDEX = 2**32 - 2


def _js_string(text: str) -> str:
    out = ['"']
    for ch in text:
        code = ord(ch)
        if ch in _ESCAPES:
            out.append(_ESCAPES[ch])
        elif code < 0x20 or 0xD800 <= code <= 0xDFFF:
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _js_number(value: float) -> str:
    """ECMAScript ``Number::toString`` for a value parsed from JSON."""
    if isinstance(value, int) and abs(value) <= _MAX_SAFE_INT:
        return str(value)
    value = float(value)
    if not math.isfinite(value):
        return "null"
    if value == 0:
        return "0"
    sign, digit_tuple, raw_exponent = Decimal(repr(value)).as_tuple()
    digits = "".join(map(str, digit_tuple)).rstrip("0")
    exponent = int(raw_exponent) + len(digit_tuple) - len(digits)
    k, n = len(digits), len(digits) + exponent
    if k <= n <= 21:
        body = digits + "0" * (n - k)
    elif 0 < n <= 21:
        body = f"{digits[:n]}.{digits[n:]}"
    elif -6 < n <= 0:
        body = "0." + "0" * -n + digits
    else:
        mantissa = digits if k == 1 else f"{digits[0]}.{digits[1:]}"
        body = f"{mantissa}e{'+' if n - 1 >= 0 else '-'}{abs(n - 1)}"
    return ("-" if sign else "") + body


def _utf16_order(key: str) -> bytes:
    return key.encode("utf-16-be", "surrogatepass")


def _is_array_index(key: str) -> bool:
    return key.isascii() and key.isdigit() and (key == "0" or key[0] != "0") and int(key) <= _MAX_ARRAY_INDEX


def _js_key_order(keys: Iterable[str]) -> list[str]:
    keys = list(keys)
    indices = sorted((k for k in keys if _is_array_index(k)), key=int)
    return indices + sorted((k for k in keys if not _is_array_index(k)), key=_utf16_order)


def canonical_json(value: Any) -> str:
    """``JSON.stringify`` of ``value`` with every object's keys sorted, no whitespace."""
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, (int, float)):
        return _js_number(value)
    if isinstance(value, str):
        return _js_string(value)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(canonical_json(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ",".join(f"{_js_string(k)}:{canonical_json(value[k])}" for k in _js_key_order(value)) + "}"
    raise TypeError(f"not JSON data: {type(value).__name__}")


def manifest_json(tools: list[dict[str, Any]]) -> str:
    return canonical_json(sorted(tools, key=lambda tool: _utf16_order(tool["name"])))


def tool_digest(tools: list[dict[str, Any]]) -> str:
    return "sha256:" + hashlib.sha256(manifest_json(tools).encode("utf-8", "surrogatepass")).hexdigest()


def manifest_entry(tool: Any) -> dict[str, Any]:
    """One ``tools/list`` entry reduced to the digested fields (an SDK ``Tool`` or a plain dict)."""
    if not isinstance(tool, dict):
        annotations = getattr(tool, "annotations", None)
        tool = {
            "name": tool.name,
            "description": getattr(tool, "description", None),
            "inputSchema": getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None),
            "annotations": annotations.model_dump(by_alias=True, mode="json") if annotations is not None else None,
        }
    entry: dict[str, Any] = {"name": tool["name"]}
    for key in ("description", "inputSchema"):
        if tool.get(key) is not None:
            entry[key] = tool[key]
    hints = {k: v for k, v in (tool.get("annotations") or {}).items() if k in ANNOTATION_KEYS and v is not None}
    if hints:
        entry["annotations"] = hints
    return entry


def manifest_problems(tools: list[dict[str, Any]]) -> list[str]:
    """Why a review would refuse this tool list (empty when it is within the published limits)."""
    problems = []
    if not 1 <= len(tools) <= MAX_TOOLS:
        problems.append(f"the server lists {len(tools)} tools; a review accepts 1 to {MAX_TOOLS}")
    names = [tool["name"] for tool in tools]
    if duplicates := sorted({name for name in names if names.count(name) > 1}):
        problems.append(f"tool names listed twice: {', '.join(duplicates)}")
    for tool in tools:
        if not 1 <= len(tool["name"]) <= MAX_NAME_CHARS:
            problems.append(f"tool name over {MAX_NAME_CHARS} characters: {tool['name'][:40]}...")
        if len(tool.get("description", "")) > MAX_DESCRIPTION_CHARS:
            problems.append(f"'{tool['name']}' description is over {MAX_DESCRIPTION_CHARS} characters")
        if len(tool.get("annotations", {}).get("title", "")) > MAX_TITLE_CHARS:
            problems.append(f"'{tool['name']}' title is over {MAX_TITLE_CHARS} characters")
    if len(manifest_json(tools).encode("utf-8", "surrogatepass")) > MAX_MANIFEST_BYTES:
        problems.append(f"the tool list is over {MAX_MANIFEST_BYTES // 1024} KiB")
    return problems


def read_only_problem(tools: list[dict[str, Any]], tool_name: str) -> str | None:
    """Why ``tool_name`` may not be the test call: absent, not marked read-only, or destructive."""
    tool = next((t for t in tools if t["name"] == tool_name), None)
    if tool is None:
        return f"'{tool_name}' is not in the server's tool list"
    hints = tool.get("annotations", {})
    if hints.get("readOnlyHint") is not True or hints.get("destructiveHint") is True:
        return f"'{tool_name}' is not marked read-only by the server (readOnlyHint true, not destructive)"
    return None


def build_receipt(tools: list[dict[str, Any]], tool_name: str, duration_ms: int, client_version: str) -> dict:
    """The bare receipt: tool metadata, digest, the tested tool's name and timing, this client."""
    return {
        "tools": tools,
        "digest": tool_digest(tools),
        "test": {"tool": tool_name, "outcome": "ok", "durationMs": max(0, int(duration_ms))},
        "client": {"name": CLIENT_NAME, "version": client_version[:64] or "unknown"},
    }
