"""One-line tool-result summary renderers and ghost-skill prune markers for ``agent/compaction/``.

Pure, exception-safe transforms turning historical tool calls + results into compact 1-line stubs
for pruning and fallback summarization.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

from agent.compaction.compression_marker import _COMPRESSION_MARKER_RE, _elision_marker, elide
from agent.compaction.context_compressor_prune import (
    _failure_suffix,
    _json_dict,
    _payload_failure_suffix,
    _result_dict,
    _result_failure_suffix,
    _unwrapped,
    delegate_stub,
    is_outcome_stub,
    search_stub,
    stub_arguments,
    terminal_stub,
    tool_output_text,
    unfinished_outcome,
    without_loop_text,
)
from agent.compaction.context_compressor_tail import is_demoted_stub, without_skill_safety_rule
from tools.builtin.files.v4a import patch_shape

logger = logging.getLogger(__name__)

_PRUNED_TOOL_PLACEHOLDER = "[Old tool output cleared to save context space]"
# Shared floor; the clarify summary cap must stay strictly BELOW it so a preserved
# user answer is never re-summarized away on a later prune pass.
_PRUNE_MIN_CHARS = 200

# Ghost-skill defense: the ONE canonical prune marker; emit sites and presence
# checks must use the same string so they cannot drift.
SKILL_PRUNED_MARKER_PREFIX = "[SKILL_PRUNED:"
_MAX_PRUNED_SKILL_MARKERS = 20


def _skill_pruned_marker(skill_name: str) -> str:
    """Return the canonical prune marker for *skill_name* (shared by emit and check sites)."""
    return (
        f"{SKILL_PRUNED_MARKER_PREFIX} content lost in compression; "
        f"reload with skill_view(name='{skill_name}')]"
    )


_SKILL_PRUNED_MARKER_RE = re.compile(
    re.escape(SKILL_PRUNED_MARKER_PREFIX) + r"[^\]]*?reload with skill_view\(name='([^']+)'\)",
)


def _extract_pruned_skill_names(text: str) -> list[str]:
    """Return skill names referenced by prune markers in *text*, in order."""
    return list(dict.fromkeys(m.group(1) for m in _SKILL_PRUNED_MARKER_RE.finditer(text or "")))


def _has_terminal_compression_marker(content: str) -> bool:
    """Whether ``content`` ends in one complete, count-bearing compression marker."""
    return content.endswith("⟫") and any(
        match.end() == len(content) - 1
        for match in _COMPRESSION_MARKER_RE.finditer(content)
    )


def _is_summary_stub(content: str) -> bool:
    """True for a ``[tool] ... (N chars)`` summary or a lean-tail demotion stub."""
    s = without_skill_safety_rule(content)
    if s.startswith("[mcp__") and " chars result): " in s:
        from agent.compaction.context_compressor_handoff import _AUTO_FOCUS_MAX_CHARS

        return len(s) <= _AUTO_FOCUS_MAX_CHARS and _has_terminal_compression_marker(
            s.removesuffix("\n</untrusted_tool_result>")
        )
    return is_outcome_stub(s) or is_demoted_stub(s) or (
        s.startswith("[") and len(s) < 400 and (" chars)" in s or " chars result)" in s)
    )


def _is_demotable_text(content: Any, min_prune_chars: int) -> bool:
    """A string tool body the prune may still shorten: not empty, not already a placeholder or stub."""
    return (
        isinstance(content, str) and len(content) > min_prune_chars and content != _PRUNED_TOOL_PLACEHOLDER
        and not content.startswith(("[Duplicate tool output", "[screenshot removed")) and not _is_summary_stub(content)
    )


def _is_protected_skill_row(tool_name: str, tool_args: str, protected_skills: Optional[set[str]]) -> bool:
    """A skill_view result whose skill (lower-cased) is in ``protected_skills``; None protects nothing."""
    return bool(protected_skills) and tool_name == "skill_view" and isinstance(
        skill := _json_dict(tool_args).get("name", ""), str) and bool(skill) and skill.lower() in protected_skills


def _skill_view_failed(content: Any) -> bool:
    """True for a ``skill_view`` that loaded nothing: the raw failure payload or its ``[skill_view] … FAILED`` stub."""
    if not isinstance(content, str):
        return False
    return bool(_result_failure_suffix(content) or unfinished_outcome("skill_view", content)) or (
        content.startswith("[skill_view] ") and (is_outcome_stub(content) or " FAILED" in content.split(" (", 1)[0])
    )


def _str_arg(args: dict, key: str, default: str = "") -> str:
    """Coerce a parsed tool arg to ``str`` (models emit non-string values)."""
    val = args.get(key, default)
    return val if isinstance(val, str) else default if val is None else str(val)


def _summarize_tool_result(
    tool_name: str, tool_args: str, tool_content: str, disposition: str | None = None,
) -> str:
    """1-line summary of a tool call + result. Never raises: a malformed historical call must not crash-loop compression."""
    try:
        return _summarize_tool_result_unguarded(tool_name, tool_args, tool_content, disposition)
    except Exception as exc:
        logger.debug("Tool-result summary failed for %s: %s", tool_name, exc)
        _len = len(tool_content) if isinstance(tool_content, str) else 0
        return f"[{tool_name}] ({_len:,} chars result)"


def _sum_terminal(name, args, content, content_len, line_count):
    return terminal_stub(args, content, line_count)


def _sum_write_file(name, args, content, content_len, line_count):
    if failed := _result_failure_suffix(content):
        return f"[write_file] {args.get('path', '?')}{failed}"
    written_lines = _str_arg(args, "content").count("\n") + 1 if args.get("content") else "?"
    return f"[write_file] wrote to {args.get('path', '?')} ({written_lines} lines)"


def _sum_search_files(name, args, content, content_len, line_count):
    return search_stub(args, content)


def _sum_browser(name, args, content, content_len, line_count):
    url, ref = args.get("url", ""), args.get("ref", "")
    detail = f" {url}" if url else (f" ref={ref}" if ref else "")
    return f"[{name}]{detail} ({content_len:,} chars)" + _result_failure_suffix(content)


def _sum_web_extract(name, args, content, content_len, line_count):
    urls = args.get("urls", [])
    first = urls[0] if isinstance(urls, list) and urls else "?"
    if isinstance(first, dict):
        first = first.get("url") or first.get("href") or "?"
    elif not isinstance(first, str):
        first = "?"
    if isinstance(urls, list) and len(urls) > 1:
        first += f" (+{len(urls) - 1} more)"
    return f"[web_extract] {first} ({content_len:,} chars)" + _result_failure_suffix(content)


def _sum_delegate_task(name, args, content, content_len, line_count):
    return delegate_stub(args, content, content_len)


def _sum_execute_code(name, args, content, content_len, line_count):
    code_str = _str_arg(args, "code")
    code_preview = code_str[:60].replace("\n", " ") + ("..." if len(code_str) > 60 else "")
    return f"[execute_code] `{code_preview}` ({line_count} lines output)"


def _sum_skill_view(name, args, content, content_len, line_count):
    skill = args.get("name", "?")
    failed = _result_failure_suffix(content) or (" FAILED" if _skill_view_failed(content) else "")
    keep = SKILL_PRUNED_MARKER_PREFIX in content if _is_summary_stub(content) else not failed
    marker = " " + _skill_pruned_marker(str(skill)) if skill != "?" and keep else ""
    return f"[skill_view] name={skill}{failed} ({content_len:,} chars)" + marker


_CLARIFY_NON_RESPONSE_PREFIXES = (
    "The user did not provide a response",
    "[user did not respond",
    "[clarify prompt could not be delivered",
    "[oneshot mode:",
)
_CLARIFY_NON_RESPONSE_TEXTS = (
    "The user cancelled. Use your best judgement to proceed.",
)

_CLARIFY_QUOTED_TEXT = r"(?:'[^'\\]*(?:\\.[^'\\]*)*'|\"[^\"\\]*(?:\\.[^\"\\]*)*\")"
_CLARIFY_HEADLESS_NOTICE = re.compile(
    r"\[(?:oneshot mode: no user available\. |"
    rf"single-query mode: no user available to answer {_CLARIFY_QUOTED_TEXT}\. )"
    r"(?:Make the most reasonable assumption you can and continue\.|"
    rf"Pick the best (?:option|subset) from \[{_CLARIFY_QUOTED_TEXT}"
    rf"(?:,\s*{_CLARIFY_QUOTED_TEXT})*\] using your own judgment and continue\.)\]",
    re.DOTALL,
)


def _is_clarify_non_response(item) -> bool:
    if not isinstance(item, str):
        return False
    text = item.strip()
    return (
        text in _CLARIFY_NON_RESPONSE_TEXTS
        or text.startswith(_CLARIFY_NON_RESPONSE_PREFIXES)
        or _CLARIFY_HEADLESS_NOTICE.fullmatch(text) is not None
    )


def _filter_legacy_clarify_answers(values):
    """Remove complete notices, including contiguous comma-normalized fragments."""
    answers = []
    index = 0
    while index < len(values):
        item = values[index]
        if isinstance(item, str) and item.strip().startswith((
            "[oneshot mode: no user available.",
            "[single-query mode: no user available to answer ",
        )):
            text = ""
            notice_end = None
            for end in range(index, len(values)):
                if not isinstance(values[end], str):
                    break
                text += ("," if end > index else "") + values[end].strip()
                if _CLARIFY_HEADLESS_NOTICE.fullmatch(text):
                    notice_end = end
                    break
            if notice_end is not None:
                index = notice_end + 1
                continue
        if not _is_clarify_non_response(item):
            answers.append(item)
        index += 1
    return answers


def _sum_clarify(name, args, content, content_len, line_count):
    response_prefix = "[clarify] user responded: "
    max_summary_chars = _PRUNE_MIN_CHARS - 1
    payload = _json_dict(content)
    responses = payload.get("responses")
    if not isinstance(responses, list) and "user_response" in payload:
        responses = [payload]
    answers: list = []
    for entry in responses if isinstance(responses, list) else ():
        if isinstance(entry, dict) and (
            entry.get("status") == "answered"
            or ("status" not in entry and "user_response" in entry)
        ):
            value = entry.get("user_response")
            values = value if isinstance(value, list) else [value]
            if "status" not in entry:
                values = _filter_legacy_clarify_answers(values)
            answers.extend(values)
    answers = [answer for answer in answers if isinstance(answer, str) and answer]
    if not answers:
        return "[clarify] asked user a question"
    serialized = json.dumps(
        answers[0] if len(answers) == 1 else answers, ensure_ascii=False,
    ).encode("utf-8", errors="backslashreplace")
    return elide(response_prefix + serialized.decode("utf-8"), max_summary_chars)


def _sum_skill_manage(name, args, content, content_len, line_count):
    ops = args.get("operations")
    if isinstance(ops, list) and ops:
        rendered = []
        for op in ops:
            if not isinstance(op, dict):
                continue
            action = _str_arg(op, "action", "?")
            op_name = _str_arg(op, "name", "?")
            rendered.append(f"{action} {op_name}")
        summary = f"[skill_manage] {'; '.join(rendered[:3])}"
        if len(ops) > 3:
            summary += f" (+{len(ops) - 3} more)"
    else:
        action = _str_arg(args, "action", "?")
        op_name = _str_arg(args, "name", "?")
        summary = f"[skill_manage] {action} {op_name}"
    return f"{summary}{_result_failure_suffix(content)} ({content_len:,} chars)"


def _sum_skills_list(name, args, content, content_len, line_count):
    category = _str_arg(args, "category")
    scope = f" category={category}" if category else ""
    payload = _json_dict(content)
    count = payload.get("count")
    listed = f" {count} skills" if isinstance(count, int) else ""
    return f"[skills_list]{scope}{listed}{_result_failure_suffix(content)} ({content_len:,} chars)"


def _sum_cronjob_manage(name, args, content, content_len, line_count):
    """``[cronjob] <action>``, plus the outcome of the run it triggered."""
    stub = f"[cronjob] {args.get('action', '?')}"
    payload = _json_dict(content)
    suffix = _payload_failure_suffix(payload)
    if not suffix:
        job = payload.get("job")
        job = job if isinstance(job, dict) else {}
        error, skipped = job.get("execution_error"), job.get("execution_skipped")
        if error is not None or (skipped is None and job.get("execution_success") is False):
            suffix = _failure_suffix(error)
        elif skipped is not None:
            suffix = _failure_suffix(skipped, "SKIPPED")
    return stub + suffix


def _sum_process_manage(name, args, content, content_len, line_count):
    """``[process] <action> session=<id>``, plus how the process itself ended."""
    stub = f"[process] {args.get('action', '?')} session={args.get('session_id', '?')}"
    payload = _json_dict(content)
    suffix = _payload_failure_suffix(payload)
    if not suffix:
        exit_code = payload.get("exit_code")
        if (
            isinstance(exit_code, int) and not isinstance(exit_code, bool) and exit_code != 0
            and payload.get("completion_reason") != "killed"
        ):
            suffix = _failure_suffix(f"exit code {exit_code}")
    return stub + suffix


def _sum_template(template: str, **defaults):
    """Summarizer formatting ``template`` from parsed args plus ``content_len`` and outcome."""
    def summarize(name, args, content, content_len, line_count):
        return (
            template.format_map({**defaults, **args, "content_len": content_len})
            + _result_failure_suffix(content)
        )
    return summarize


_TOOL_RESULT_SUMMARIZERS = {
    "terminal": _sum_terminal,
    "read_file": _sum_template("[read_file] read {path} from line {offset} ({content_len:,} chars)", path="?", offset=1),
    "write_file": _sum_write_file,
    "search_files": _sum_search_files,
    "patch": lambda name, args, *rest, _sum=_sum_template("[patch] {shape} in {path} ({content_len:,} chars result)", path="?"):
        _sum(name, {**args, "shape": getattr(patch_shape(args), "value", "replace")}, *rest),
    **dict.fromkeys(
        ("browser_navigate", "browser_click", "browser_snapshot", "browser_type", "browser_scroll", "browser_vision"),
        _sum_browser,
    ),
    "web_search": _sum_template("[web_search] query='{query}' ({content_len:,} chars result)", query="?"),
    "web_extract": _sum_web_extract,
    "delegate_task": _sum_delegate_task,
    "execute_code": _sum_execute_code,
    "skill_view": _sum_skill_view,
    "skills_list": _sum_skills_list,
    "skill_manage": _sum_skill_manage,
    "vision_analyze": lambda name, args, content, content_len, line_count: (
        f"[vision_analyze] '{_str_arg(args, 'question')[:50]}' ({content_len:,} chars)"
        + _result_failure_suffix(content)
    ),
    "memory": _sum_template("[memory] {action} on {target}", action="?", target="?"),
    "todo_list": lambda *a: "[todo] updated task list",
    "clarify": _sum_clarify,
    "text_to_speech": _sum_template("[text_to_speech] generated audio ({content_len:,} chars)"),
    "cronjob_manage": _sum_cronjob_manage,
    "process_manage": _sum_process_manage,
}


def _summarize_refused_tool_result(
    tool_name: str, args: dict, content: str, disposition: str | None = None,
) -> str | None:
    """Preserve non-completion and no-retry instructions before any tool-specific success summary."""
    payload = _result_dict(content)
    status = payload.get("status")
    error = payload.get("error") if isinstance(payload.get("error"), str) else ""
    if not error and content.lstrip().startswith("BLOCKED"):
        error = content.strip()
    if status == "pending_approval":
        outcome = "awaiting the user's approval, not run"
    elif error and (status == "blocked" or error.lstrip().startswith("BLOCKED")):
        outcome = "BLOCKED, not run"
        if "NOT consented" in error:
            outcome += "; the user did NOT consent, do not retry or reach the same outcome another way"
    elif (outcome := unfinished_outcome(tool_name, content, disposition)) is None:
        return None
    target = _str_arg(args, "command") or _str_arg(args, "path")
    if not target and not outcome.startswith(("BLOCKED", "awaiting")):
        target = stub_arguments(args).strip()
    target = f" `{target if len(target) <= 60 else target[:57] + '...'}`" if target else ""
    return f"[{tool_name}]{target} {outcome}"[:_PRUNE_MIN_CHARS - 1]


def _summarize_tool_result_unguarded(
    tool_name: str, tool_args: str, tool_content: str, disposition: str | None = None,
) -> str:
    """Build the summary line (unguarded; see ``_summarize_tool_result``)."""
    args = _json_dict(tool_args)
    content = without_loop_text(tool_name, tool_content or "")
    if (refused := _summarize_refused_tool_result(tool_name, args, content, disposition)) is not None:
        return refused
    content_len = len(content)
    output_text = tool_output_text(tool_name, content)
    line_count = output_text.count("\n") + 1 if output_text.strip() else 0
    summarizer = _TOOL_RESULT_SUMMARIZERS.get(tool_name)
    if summarizer is not None:
        return summarizer(tool_name, args, content, content_len, line_count)
    return _summarize_unknown_tool_result(tool_name, args, content)


def _summarize_unknown_tool_result(tool_name: str, args: dict, content: str) -> str:
    """Keep bounded MCP evidence; other unknown tools retain the count-only fallback."""
    from agent.compaction.context_compressor_handoff import _AUTO_FOCUS_MAX_CHARS, _AUTO_FOCUS_TURN_MAX_CHARS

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
