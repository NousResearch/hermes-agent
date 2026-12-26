"""Bounded fallback tool summaries and recognition across compression passes."""

from __future__ import annotations

from agent.compaction.compression_marker import _COMPRESSION_MARKER_RE, _elision_marker, elide
from agent.context_compressor_prune import _unwrapped, is_outcome_stub, stub_arguments
from agent.context_compressor_tail import is_demoted_stub, without_skill_safety_rule


def _has_terminal_compression_marker(content: str) -> bool:
    """Whether ``content`` ends in one complete, count-bearing compression marker."""
    return content.endswith("⟫") and any(
        match.end() == len(content) - 1
        for match in _COMPRESSION_MARKER_RE.finditer(content)
    )


def is_summary_stub(content: str) -> bool:
    """True for a bounded result summary or a lean-tail demotion stub."""
    from agent.context_compressor import _AUTO_FOCUS_MAX_CHARS

    content = without_skill_safety_rule(content)
    if not content.startswith("["):
        return False
    if content.startswith("[mcp__") and " chars result): " in content:
        return len(content) <= _AUTO_FOCUS_MAX_CHARS and _has_terminal_compression_marker(
            content.removesuffix("\n</untrusted_tool_result>")
        )
    return (
        (" chars)" in content or " chars result)" in content) and len(content) < 400
        or is_outcome_stub(content)
        or is_demoted_stub(content)
    )


def summarize_unknown_tool_result(tool_name: str, args: dict, content: str) -> str:
    """Keep bounded MCP evidence; other unknown tools retain the count-only fallback."""
    from agent.context_compressor import _AUTO_FOCUS_MAX_CHARS, _AUTO_FOCUS_TURN_MAX_CHARS, _result_failure_suffix

    content_len = len(content)
    first_arg = stub_arguments(args)
    prefix = f"[{tool_name}]{first_arg} ({content_len:,} chars result)"
    failure = _result_failure_suffix(content)
    if not tool_name.startswith("mcp__") or not content:
        return prefix + failure

    # Never truncate the external-data warning or expose a failed call's text.
    body = _unwrapped(content)
    opening = closing = ""
    if content.startswith("<untrusted_tool_result"):
        if failure or body == content or not content.endswith("\n</untrusted_tool_result>"):
            return prefix + failure
        opening = content.partition("\n\n")[0] + "\n\n"
        closing = "\n</untrusted_tool_result>"

    header = f"{prefix}:{failure} {opening}"
    budget = min(_AUTO_FOCUS_TURN_MAX_CHARS, _AUTO_FOCUS_MAX_CHARS - len(header) - len(closing))
    excerpt = elide(" ".join(body.split()) or "[whitespace-only result]", budget)
    if not _has_terminal_compression_marker(excerpt):
        excerpt += _elision_marker(omitted=0, total=len(excerpt))
    if len(header) + len(excerpt) + len(closing) > _AUTO_FOCUS_MAX_CHARS:
        return prefix + failure
    return header + excerpt + closing
