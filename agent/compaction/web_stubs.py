"""Metadata-only rendering for deterministic Web and Browser tool-result stubs."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

from session_rules.tool_result_pairing import AMBIGUOUS, UNPAIRED

WEB_STUB_TOOLS = frozenset({
    "web_search", "web_extract", "browser_navigate", "browser_click", "browser_snapshot",
    "browser_type", "browser_scroll", "browser_vision",
})
_WRAPPER_SAMPLE = "placeholder for a canonical web result"


def is_web_stub_tool(name: str) -> bool:
    return isinstance(name, str) and name in WEB_STUB_TOOLS


@lru_cache(maxsize=len(WEB_STUB_TOOLS))
def _web_wrapper_edges(name: str) -> tuple[str, str]:
    """Match the exact envelope that the dispatch producer generates."""
    from agent.tool_dispatch_helpers import _maybe_wrap_untrusted

    head, _, tail = _maybe_wrap_untrusted(name, _WRAPPER_SAMPLE).partition(_WRAPPER_SAMPLE)
    return head, tail


_NOTICE_BOUNDARY = r"(?=\n\n|\Z)"
_NOTICE_END = re.compile(r"\.\]" + _NOTICE_BOUNDARY)
_AVAILABLE_NOTICE = re.compile(r"\[System note: plugin [\w.-]+ available\]" + _NOTICE_BOUNDARY)


def _is_plugin_notice_suffix(text: str) -> bool:
    # Both canonical notice endings share ".]". Match it only before the
    # queue separator or at end of input. An unescaped diagnostic can still
    # mimic a boundary; reject an unknown remainder instead of retrying with
    # a later end that could absorb arbitrary trailing text.
    start = 0
    while start < len(text):
        if not text.startswith("\n\n[System note: plugin ", start):
            return False
        start += 2
        # Legacy single-line "available" notices have no final period.
        match = _AVAILABLE_NOTICE.match(text, start) or _NOTICE_END.search(text, start)
        if match is None or not _is_plugin_notice(text[start:match.end()]):
            return False
        start = match.end()
    return True


def _is_plugin_notice(note: str) -> bool:
    """Recognize live_notice framing, never use the notice as evidence of tool outcome."""
    header, newline, details = note.partition("\n")
    start = r"\[System note: plugin [\w.-]+ "
    if not newline:
        return bool(re.fullmatch(start + r"(?:available|was installed and is live in this chat now\.)\]", note))
    if not note.endswith("]") or not re.fullmatch(
        start + r"was installed and is live in this chat now \(a Hermes note, not tool output\)\.", header,
    ):
        return False
    in_diagnostic = False
    lines = details[:-1].split("\n")
    for i, line in enumerate(lines):
        if not in_diagnostic:
            if re.fullmatch(r"(?:- Skill |- MCP server |Its MCP tools |Next session: )[^\[\]\r]+", line) and not re.match(
                r"- MCP server [\w.-]+: not connected \(", line,
            ):
                continue
            prefix = re.match(r"- MCP server [\w.-]+: not connected \(", line)
            if prefix is None:
                return False
            line = line[prefix.end():]
            # Preserve the conservative fallback for a damaged leading OS error
            # code. Brackets elsewhere in the exception are free text.
            if re.match(r"\[(?:Errno|WinError) -?\d+\b(?!\])", line):
                return False
        # A sentence in the diagnostic itself may also end in ").".
        in_diagnostic = not (line.endswith(").") and (
            i + 1 == len(lines) or lines[i + 1].startswith(("- MCP server ", "Its MCP tools ", "Next session: "))
        ))
    return not in_diagnostic


def _web_result_body(name: str, content: str) -> str:
    head, tail = _web_wrapper_edges(name)
    if not tail or not content.startswith(head):
        return content
    body, closing, suffix = content[len(head):].partition(tail)
    if not closing or not _is_plugin_notice_suffix(suffix):
        return content
    return body if len(body) >= 32 and "untrusted_tool_result" not in body.lower() else content


def _web_stub_head(name: str, args: dict[str, Any]) -> str:
    if name == "web_search":
        detail = f"query='{args.get('query', '?')}'"
    elif name == "web_extract":
        urls = args.get("urls")
        first = urls[0] if isinstance(urls, list) and urls else "?"
        if isinstance(first, dict):
            first = first.get("url") or first.get("href") or "?"
        more = f" (+{len(urls) - 1} more)" if isinstance(urls, list) and len(urls) > 1 else ""
        detail = f"{first if isinstance(first, str) else '?'}{more}"
    else:
        url, ref = args.get("url"), args.get("ref")
        detail = str(url) if url else f"ref={ref}" if ref else ""
    from agent.redact import redact_derived_text

    preview = " ".join(redact_derived_text(detail).split())[:120]
    return f"[{name}] {preview}" if preview else f"[{name}]"


def _unique_web_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate web result fields")
    return fields


def _web_result_fields(body: str) -> dict[str, Any]:
    from agent.compaction.stubs import _without_failure_guidance

    if not body.lstrip().startswith("{"):
        return {}
    try:
        # Unlike the general renderer, do not accept additional paragraphs after a warning.
        if "\n\n" not in body.partition("\n\n[Tool loop ")[2]:
            body = _without_failure_guidance(body)
        fields = json.loads(body, object_pairs_hook=_unique_web_fields)
    except (ValueError, RecursionError):
        return {}
    return fields if isinstance(fields, dict) else {}


def _looks_like_web_steer(name: str, fields: dict[str, Any]) -> bool:
    """Only suppress an ambiguous synthetic steer, never assert an authorization decision."""
    from tools.results import GUARDRAIL_REFUSAL_KEY

    guard = fields.get("guardrail")
    return (
        set(fields) == {"error", "executed", "guardrail", GUARDRAIL_REFUSAL_KEY}
        and fields[GUARDRAIL_REFUSAL_KEY] is True and fields["executed"] is False
        and isinstance(guard, dict) and guard.get("action") == "steer" and guard.get("tool_name") == name
        and fields["error"] == f"[Tool loop steer: {guard.get('code')}; count={guard.get('count')}; {guard.get('message')}]"
    )


def summarize_web_result(name: str, args: dict[str, Any], content: str, disposition: str | None = None) -> tuple[str, str]:
    """Render metadata from the result, without interpreting stored text as an internal stub."""
    from agent.compaction.stubs import _summarize_refused_tool_result, unfinished_outcome

    body = _web_result_body(name, content)
    # Marker literals inside a complete JSON object are data. Never recursively unwrap.
    fields = _web_result_fields(body)
    readable = bool(fields) or (not body.lstrip().startswith("{") and "untrusted_tool_result" not in body.lower())
    if disposition == "none":
        if readable and (refusal := _summarize_refused_tool_result(name, {}, body, disposition)):
            return refusal, refusal
        return f"[{name}] not run", "not run"
    if disposition == "unknown" or readable:
        if label := unfinished_outcome(name, body if readable else "", disposition):
            # A tool can return the dispatcher's interruption code after actually running.
            if fields.get("error") != "tool_dispatch_interrupted" or disposition == "unknown":
                return f"[{name}] {label}", label
    # A synthetic steer is not a failed execution. Without row evidence, don't assert a refusal either.
    failed = fields.get("error") or fields.get("success") is False
    outcome = " FAILED" if failed and not _looks_like_web_steer(name, fields) else ""
    unit = "chars result" if name == "web_search" else "chars"
    return f"{_web_stub_head(name, args)} ({len(body):,} {unit}){outcome}", outcome


def web_result_stub(name, args, content, content_len, line_count):
    return summarize_web_result(name, args, content)[0]


def _fallback_web_tool(msg: dict[str, Any], call: tuple[str, str]) -> tuple[str, str] | None:
    if msg.get("role") != "tool":
        return None
    if call is AMBIGUOUS:
        return "", ""
    names = (msg.get("name"), msg.get("tool_name"))
    if call[0] != "unknown":
        if not is_web_stub_tool(call[0]):
            return None
        return ("", "") if any(name not in (None, "", call[0]) for name in names) else call
    if any(isinstance(name, str) and is_web_stub_tool(name) for name in names):
        return "", ""
    content = msg.get("content")
    if isinstance(content, str) and any(content.startswith(_web_wrapper_edges(tool)[0]) for tool in WEB_STUB_TOOLS):
        return "", ""
    return None


def fallback_web_result(msg: dict[str, Any], call: tuple[str, str]) -> tuple[str, str] | None:
    """Use the paired call and runtime effect evidence before exposing an outcome."""
    match = _fallback_web_tool(msg, call)
    if match is None:
        return None
    name, args = match
    if not name:
        return "[unpaired web tool result]", ""
    content = msg.get("content")
    from agent.compaction.stubs import _json_dict

    parsed_args = _json_dict(args)
    if not isinstance(content, str):
        content = ""
    return summarize_web_result(name, parsed_args, content, msg.get("effect_disposition"))


def fallback_summary_turns(
    turns: list[dict[str, Any]], calls: dict[int, tuple[str, str]],
) -> list[dict[str, Any]]:
    """Exclude Web tool bodies from deterministic anchor and skill-marker scans."""
    return [
        {**msg, "content": ""} if _fallback_web_tool(msg, calls.get(i, UNPAIRED)) is not None else msg
        for i, msg in enumerate(turns)
    ]
