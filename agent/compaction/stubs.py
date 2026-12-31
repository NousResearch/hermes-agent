"""Tool-result stubs: elision markers, one-line tool summaries, the proactive prune and its call sites.

One module owns every way compaction shortens a tool result without an LLM:

- **Elision markers** — the model-visible, non-imitable ``⟪HERMES-CONTEXT-COMPRESSION: …⟫`` marker,
  its matchers, and ``elide`` / ``elide_middle``, which every model-visible renderer truncates through.
- **One-line summaries** — ``_summarize_tool_result`` and the per-tool renderers that turn a historical
  call + result into a ``[tool] …`` stub, plus the ``[SKILL_PRUNED: …]`` ghost-skill marker.
- **The proactive prune** — ``ProactivePruneMixin`` (deterministic passes plus the in-place row commit,
  #124102), the pressure pass over the protected tail and the unread head/tail excerpt (#137105).
- **Prune call sites** — after a tool round, at turn start on a cold cache, on a route change, and the
  idle-chat offload.

Origin-module (``agent.compaction.context_compressor``) symbols are read through ``_cc()`` at call time: it avoids
the import cycle and keeps tests that patch ``agent.compaction.context_compressor.X`` effective. Nothing here imports
``agent.conversation_loop`` at module level (cycle).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional

from agent.compaction.host_views import prompt_cache_event
from agent.compaction.protocols import ArchiveCompactor, PrunedRowRewriter, SessionBound, class_provides
from agent.compaction.turn_state_access import turn_state_of
from agent.compaction.attempt import is_demoted_stub, without_skill_safety_rule
from session_rules.recovery import tool_may_have_side_effect
from session_rules.tool_outcomes import is_unfinished_tool_result

# The elision-marker half is imported by light, widely used modules (tools/calls.py, the LSP reporter,
# platform adapters, CLI helpers), so the heavy dependencies (message metadata, tool-result archives,
# the prompt-cache clock, the V4A patch parser, persistence vocabulary) are imported at call time:
# importing ``elide`` must not pull in the prune's runtime.

# Log name parity with the origin module (the prune's commit/skip lines have always logged there).
logger = logging.getLogger("agent.context_compressor")

# ------------------------------------------------------------------------------------------------
# Elision marker (model-visible; see #83714, #121548)
# ------------------------------------------------------------------------------------------------

# #83714 — this text lands inside the model's OWN replayed tool call, so it must not read like
# something the model would write itself: the bare "...[truncated]" it replaced was imitated into
# new calls and written to disk. Non-prose delimiters, an explicit "not original content"
# disclaimer, and per-instance counts keep a copied marker visibly wrong; the counts also make a
# verbatim copy stale, which is why the marker must never be re-applied.
_COMPRESSION_MARKER_PREFIX = "⟪HERMES-CONTEXT-COMPRESSION:"
_COMPRESSION_MARKER_TEMPLATE = (
    _COMPRESSION_MARKER_PREFIX
    + " {omitted:,} of {total:,} chars omitted here by Hermes's context compressor. "
    "This is NOT part of the original tool call and must never be reproduced in new "
    "output — always write full, untruncated content.⟫"
)

# A rendered omitted/total count inside a minted marker.
_MARKER_COUNT_RE = r"\d[\d,]*"

# Full rendered first sentence of a minted marker; renderer tests assert this shape
# (the dispatch guard uses _COMPRESSION_MARKER_ARTIFACT_RE below).
_COMPRESSION_MARKER_RE = re.compile(
    re.escape(_COMPRESSION_MARKER_TEMPLATE.split(". ", 1)[0] + ".")
    .replace(re.escape("{omitted:,}"), _MARKER_COUNT_RE)
    .replace(re.escape("{total:,}"), _MARKER_COUNT_RE)
)

# A marker cut by a later boundary may never reach the fixed sentence above. The
# dispatch guard therefore recognizes a minted marker as soon as its first numeric
# count is present. Requiring that rendered count keeps the bare prefix/template
# editable in source and documentation.
_COMPRESSION_MARKER_ARTIFACT_RE = re.compile(
    re.escape(_COMPRESSION_MARKER_PREFIX) + r"\s+" + _MARKER_COUNT_RE
)

# #121548 — every OTHER model-visible elision (turn text, summaries, skill bodies, diagnostics)
# mints the args marker's first sentence only (so the dispatch-boundary artifact
# matcher catches a copy from any renderer) and fits small caps like clarify's 199.
_ELISION_MARKER_TEMPLATE = _COMPRESSION_MARKER_TEMPLATE.split(". ", 1)[0] + ".⟫"


def _elision_marker(omitted: int, total: int) -> str:
    """Render the non-imitable elision marker with per-instance byte counts."""
    return _ELISION_MARKER_TEMPLATE.format(omitted=omitted, total=total)


# Widest marker for any text under ~1 TB: callers with a small leftover budget skip the item
# when the budget cannot hold the marker plus content, instead of emitting a marker-only line.
ELISION_MARKER_MAX_LEN = len(_elision_marker(omitted=10**12 - 1, total=10**12 - 1))


def elide(text: str, limit: int) -> str:
    """Cap ``text`` at ``limit`` chars, marking the elision with ``_elision_marker``.

    Every model-visible renderer must truncate through here (#121548). ``text`` is
    returned unchanged when it already fits. Otherwise the result is ``head + marker``
    with accurate omitted/total counts and never exceeds ``limit`` (sized against the
    widest rendering the counts can take), unless ``limit`` cannot hold the marker at
    all, in which case the marker alone is returned.
    """
    if len(text) <= limit:
        return text
    total = len(text)
    head_len = limit - len(_elision_marker(omitted=total, total=total))
    if head_len <= 0:
        return _elision_marker(omitted=total, total=total)
    kept = text[:head_len].rstrip()
    return kept + _elision_marker(omitted=total - len(kept), total=total)


def elide_middle(text: str, head: int, tail: int) -> str:
    """Keep ``head`` chars from the start and ``tail`` from the end, eliding the middle."""
    if len(text) <= head + tail:
        return text
    marker = _elision_marker(omitted=len(text) - head - tail, total=len(text))
    return text[:head] + marker + text[len(text) - tail:]


# ------------------------------------------------------------------------------------------------
# Proactive tool-result prune: outcome parsing, stub renderers, the prune mixin
# ------------------------------------------------------------------------------------------------

# Reclaim gate on an already-expired provider cache: there is no cache break to amortize.
_COLD_CACHE_MIN_RECLAIM_TOKENS = 16_000
_EFFECT_UNKNOWN = "effect unknown; check before repeating"
_UNTRUSTED_BLOCK_RE = re.compile(
    r'<untrusted_tool_result source="[^"\n]*">\n[^\n]*\n\n(.*)\n</untrusted_tool_result>', re.DOTALL)


def _json_dict(text: Any) -> dict:
    """Parse ``text`` as a JSON object; ``{}`` for empty, invalid, non-object, too-deep or oversized-integer input."""
    try:
        parsed = json.loads(text) if text else {}
    except (ValueError, TypeError, RecursionError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _result_dict(content: str) -> dict:
    """Read a result followed by failure guidance, not arbitrary bracketed text."""
    body, marker, note = content.partition("\n\n[Tool loop ")
    if marker and re.fullmatch(
        r"(?:warning: (?:repeated_exact_failure_warning|same_tool_failure_warning)|hard stop: same_tool_failure_halt)"
        r"; count=[0-9]+; .+\]", note.partition("\n\n")[0],
    ):
        return _json_dict(body)
    return _json_dict(content)


def _failure_suffix(reason: Any, label: str = "FAILED") -> str:
    """`` FAILED: <reason>`` on one line, or `` FAILED`` when the payload carries no message."""
    preview = " ".join(str(reason).split())[:80] if reason else ""
    return f" {label}: {preview}" if preview else f" {label}"


def _result_failure_suffix(content: str) -> str:
    """`` FAILED: <error>`` for any tool payload with a top-level ``error`` / ``success: false``, else ``""``.
    Without the outcome in the stub a failed call compresses into the same line as a success and the
    post-compaction agent reports the success or chases the stub text as the error (#112710,
    #131244). Bounded to one line so the stub stays a stub. A payload read from under an appended note
    is marked without its text, which may be an external tool's."""
    if (body := _unwrapped(content)) != content:  # external text stays out of the unwrapped stub
        return _failure_suffix(None) if _payload_failure_suffix(_result_dict(body)) else ""
    if payload := _json_dict(content):
        return _payload_failure_suffix(payload)
    return _failure_suffix(None) if _payload_failure_suffix(_result_dict(content)) else ""


def _unwrapped(content: str) -> str:
    """The tool's own text inside the untrusted-data block ``make_tool_result_message`` puts around web, browser
    and MCP results; other content unchanged."""
    match = _UNTRUSTED_BLOCK_RE.match(content)
    return match.group(1) if match else content


def is_outcome_stub(content: str) -> bool:
    """Recognize our short verdicts even when the backend omitted an archive pointer."""
    from tools.results import ARCHIVE_POINTER_SEP

    content = content.partition(ARCHIVE_POINTER_SEP)[0]
    return content.startswith("[") and "] " in content and len(content) < 400 and (
        content.endswith((" FAILED", ", not run", " INTERRUPTED, did not complete", _EFFECT_UNKNOWN))
        or " BLOCKED, not run; the user did NOT consent" in content)


def unfinished_outcome(tool_name: str, content: str, disposition: str | None = None) -> str | None:
    """Fixed wording for a call that did not finish, else None. The row's own ``effect_disposition`` decides whether
    it may have acted: a worker that returned nothing leaves the same text whether or not it had started."""
    outcome = _outcome_from_text(tool_name, content)
    label = outcome.partition(",")[0] + ", " if outcome else ""
    if disposition == "unknown":
        return label + _EFFECT_UNKNOWN
    if disposition == "none" and outcome and (outcome == "FAILED" or outcome.endswith(_EFFECT_UNKNOWN)):
        return label + "not run"
    return outcome


def _outcome_from_text(tool_name: str, content: str) -> str | None:
    """The outcome the result text itself states. The per-tool summaries describe the call as done
    ("wrote to ..."), so a skipped, interrupted or timed-out call would read as a success. Only the runtime's own
    messages count, at the start of the result: a marker quoted in ordinary output is data."""
    body = _unwrapped(content)
    if body.startswith("[Tool execution skipped — "):
        return "CANCELLED, not run"
    if body.startswith("Error executing tool: "):
        return f"FAILED, {_EFFECT_UNKNOWN}"
    if body.startswith("[Tool execution cancelled") and " was abandoned: " not in body.partition("]")[0]:
        return "CANCELLED, not run"
    if body.startswith("[Orphan recovery: ") and "read-only tool" in body.partition("]")[0]:
        return "INTERRUPTED, did not complete"
    if body.startswith(("[Tool execution interrupted", "[Tool execution cancelled", "[Orphan recovery: ")):
        return f"INTERRUPTED, {_EFFECT_UNKNOWN}"
    if body.startswith("Error executing tool '"):
        return f"TIMED OUT, {_EFFECT_UNKNOWN}" if "': timed out after " in body[:200] else "FAILED"
    return _unfinished_payload(tool_name, _result_dict(body))


def _unfinished_payload(tool_name: str, payload: dict) -> str | None:
    if tool_name == "execute_code":
        if payload.get("status") == "timeout":
            return f"TIMED OUT, {_EFFECT_UNKNOWN}"
        if payload.get("status") == "interrupted":
            return f"INTERRUPTED, {_EFFECT_UNKNOWN}"
    error = payload.get("error")
    if not isinstance(error, str):
        return None
    if error == "tool_dispatch_interrupted":
        return "CANCELLED, not run"
    uncertain_write = (error.startswith("MCP call failed: RuntimeError: MCP tools/call ")
                       and " teardown; " in error and "verify its effect before re-invoking" in error)
    if (uncertain_write or payload.get("outcome_uncertain") is True
            or error.startswith(("MCP call interrupted: ", "Tool execution cancelled. "))):
        return f"INTERRUPTED, {_EFFECT_UNKNOWN}"
    if tool_name.startswith("browser_") and payload.get("code") == "human_has_control" and error.startswith("A human took over"):
        return f"INTERRUPTED, {_EFFECT_UNKNOWN}"
    if error.startswith(("MCP call failed: TimeoutError:", "MCP call failed: MCPError: Request 'tools/call' timed out",
                         "browser-use exec timed out after ", "CDP call timed out after ",
                         "CDP call via supervisor failed: TimeoutError:")):
        return f"TIMED OUT, {_EFFECT_UNKNOWN}"
    return None


def _payload_failure_suffix(payload: dict) -> str:
    """``_result_failure_suffix`` for an already-parsed payload."""
    error = payload.get("error")
    if not error and payload.get("success") is not False:
        return ""
    return _failure_suffix(error)


def _cc():
    """The origin module, resolved lazily: avoids the import cycle and keeps tests that patch
    ``agent.compaction.context_compressor.X`` effective (attributes are read at call time)."""
    from agent.compaction import context_compressor
    return context_compressor


def shortened_result(row: dict[str, Any], content: str, tool_name: str = "") -> dict[str, Any]:
    """Tool *row* with the shorter *content*. The marker saying its call may have run without finishing goes with the
    cut text, so it is kept as the row's ``effect_disposition``, which a resume reads. Decided from the whole result,
    never from a stub; a disposition the row already has stands. *tool_name* is for older rows stored without one:
    the call the row answers (``tool_calls_by_result_index``), as a later call may reuse its id."""
    shortened = {**row, "content": content}
    name = row.get("tool_name") or row.get("name") or tool_name
    if row.get("effect_disposition") is None and tool_may_have_side_effect(name) and is_unfinished_tool_result(row):
        shortened["effect_disposition"] = "unknown"
    return shortened


def excerpt_running_turn(rows: list[dict[str, Any]], engine: Any) -> None:
    """Shrink a UID-less engine's restored tool round, not its ask, call IDs or loaded skills.

    Apply the engine's threshold to the aggregate: many modest results can fill the
    window together. Keep the newest output whole once the round fits the budget.
    """
    tools = [i for i, row in enumerate(rows) if isinstance(row, dict) and row.get("role") == "tool"
             and isinstance(row.get("content"), str)]
    size = sum(len(rows[i]["content"]) for i in tools)
    # A plugin engine may publish its own prune floor without implementing the rest of ``EngineSizing``.
    configured = getattr(engine, "proactive_prune_min_result_chars", None)
    budget = configured if isinstance(configured, int) and configured > 0 else 8000
    if size <= budget:
        return
    from agent.message_metadata import is_unread_excerpt, mark_unread_excerpt

    cc = _cc()
    calls = tool_calls_by_result_index(rows)
    protected = cc._collect_protected_skill_names(rows, 0)
    # A full unread stub per call can itself overflow a wide parallel round.
    # Keep both ends even at the expense of the target when markers alone won't fit.
    share = budget // len(tools)
    edge = max(1, (share - ELISION_MARKER_MAX_LEN) // 2)
    for i in tools:
        original = rows[i]
        body = original["content"]
        name, args = calls.get(i, ("unknown", ""))
        if cc._is_protected_skill_row(name, args, protected) or not cc._is_demotable_text(body, 0):
            continue
        if len(body) <= share:
            continue
        excerpt = body if is_unread_excerpt(original) else unread_excerpt_stub(name, args, body, original.get("effect_disposition"))
        if len(excerpt) > share:
            excerpt = elide_middle(body, edge, edge)
        if len(excerpt) >= len(body):
            continue
        rows[i] = shortened_result(original, excerpt, name)
        mark_unread_excerpt(rows[i])
        rows[i].pop("api_content", None)
        size -= len(body) - len(excerpt)
        if size <= budget:
            break


# Opens each text the agent loop itself appends after a finished tool result (AGENTS.md hints from
# ``subdirectory_hints``, loop warnings and repeat notices from ``tool_guardrails``, and the notices
# ``plugin_live_notes`` puts on the next result: late LSP verdicts, plugin go-live, MCP reconcile).
_LOOP_APPENDED_OPENERS = tuple(
    f"\n\n[{label}: " for label in (
        "Subdirectory context discovered", "Tool loop warning", "Tool loop hard stop", "Tool loop steer", "hermes note",
    )
) + (
    "\n\n[SYSTEM NOTICE — iteration budget checkpoint] ",
    "\n\n[SYSTEM NOTICE — run time budget nearly exhausted] ",
    "\n\nLSP diagnostics introduced by your earlier edit of ",
    "\n\n[System note: plugin ",
    "\n\n<system-reminder>\nMCP servers reconciled",
)


# Every key an executor refusal can carry. A tool that ran adds its own (``bytes_written``, ``output``), so its text is not believed.
@cache
def _executor_refusal_keys() -> frozenset[str]:
    from tools.results import GUARDRAIL_REFUSAL_KEY

    return frozenset({"error", "message", "argument_paths", "guardrail", GUARDRAIL_REFUSAL_KEY, "executed"})


def _is_native_refusal(tool_name: str, body: Any) -> bool:
    """*body* has the exact shape a built-in tool gives a call it refused to run. Command output and file
    text cannot take it: terminal's guards leave ``output`` empty, the write guards return only ``error``."""
    if not isinstance(body, dict) or not isinstance(error := body.get("error"), str):
        return False
    if body.get("executed") is False and set(body) <= _executor_refusal_keys():
        return True
    if error.startswith("BLOCKED"):
        if set(body) == {"error"}:  # policy, plugin, or write guard
            return True
        if set(body) == {"status", "operation", "tool", "readback", "error"}:
            return body["status"] == "blocked" and body["tool"] == tool_name
    if tool_name == "terminal":
        return body.get("output") == "" and (
            body.get("executed") is False
            or (body.get("exit_code") in (-1, 1) and body.get("status") in ("blocked", "pending_approval"))
        )
    return False


def without_loop_text(tool_name: str, content: str) -> str:
    """A built-in tool's refusal without the hint, warning or notice the agent loop appended after its JSON; any
    other content unchanged. With that text the refusal no longer parses, so the stub said "ran" or
    "wrote to" for a call the user denied."""
    if tool_name not in ("terminal", "write_file", "patch") or not content.startswith("{") or "\n\n" not in content:
        return content
    try:
        body, end = json.JSONDecoder().raw_decode(content)
    except (ValueError, RecursionError):
        return content
    if content.startswith(_LOOP_APPENDED_OPENERS, end) and _is_native_refusal(tool_name, body):
        return content[:end]
    return content


def _search_fields(content: str) -> dict:
    # Project instructions are appended after dispatch, outside the result JSON.
    body = content.partition("\n\n[Subdirectory context discovered: ")[0]
    if body.startswith("<persisted-output>\n"):
        preview = re.search(r"\nPreview \(first \d+ chars\):\n", body)
        if not preview:
            return {}
        body = body[preview.end():]
    # Dense search previews keep scalar fields before the untrusted match text.
    if body.startswith("<tool-result-metadata>\n"):
        header, end, _ = body.partition("\n</tool-result-metadata>")
        return _cc()._json_dict(header.split("\n", 1)[1]) if end else {}
    return _cc()._json_dict(body)


def search_stub(args: dict, content: str) -> str:
    """A paged search may have counted only one match beyond the returned page."""
    result = _search_fields(content)
    count = result.get("total_count")
    if type(count) is not int or count < 0:
        count = "?"
    elif result.get("total_count_is_lower_bound") is True:
        count = f"at least {count}"
    suffix = " (truncated)" if result.get("truncated") is True else ""
    return (
        f"[search_files] {args.get('target', 'content')} search for "
        f"'{args.get('pattern', '?')}' in {args.get('path', '.')} -> {count} matches{suffix}"
    )


def terminal_stub(args: dict, content: str, line_count: int) -> str:
    """One-line terminal stub. Lines are counted on the decoded ``output`` (the JSON envelope has no
    literal newlines), and a failed command keeps its last non-empty output line. The whole stub stays
    under ``_PRUNE_MIN_CHARS``, so a later pass never takes it for a result to summarise again."""
    cmd = " ".join(_cc()._str_arg(args, "command").splitlines())
    cmd = cmd if len(cmd) <= 80 else cmd[:77] + "..."
    body = _cc()._json_dict(content)
    if body.get("executed") is False:  # refused before execution (terminal_tool ``_Rejected``)
        reason = " ".join(str(body.get("error") or "").split())
        stub = f"[terminal] did not run `{cmd}`"
        room = _cc()._PRUNE_MIN_CHARS - 1 - len(stub) - len(" | ")
        return stub + (f" | {reason[:room]}" if reason and room >= 20 else "")
    exit_code = m.group(1) if (m := re.search(r'"exit_code"\s*:\s*(-?\d+)', content)) else "?"
    output = body.get("output")
    lines = output.splitlines() if isinstance(output, str) else []
    if isinstance(output, str):
        line_count = len(lines)
    stub = f"[terminal] ran `{cmd}` -> exit {exit_code}, {line_count} {'line' if line_count == 1 else 'lines'} output"
    last = next((line.strip() for line in reversed(lines) if line.strip()), "")
    room = min(120, _cc()._PRUNE_MIN_CHARS - 1 - len(stub) - len(" | last: "))
    if exit_code not in ("?", "0") and last and room >= 20:
        stub += f" | last: {last[:room]}"
    return stub


def delegate_stub(args: dict, content: str, content_len: int) -> str:
    tasks = args.get("tasks")
    batch = isinstance(tasks, list) and bool(tasks)  # the tool runs the batch whenever tasks is non-empty
    first = tasks[0] if batch and isinstance(tasks[0], dict) else {}
    goal = " ".join(_cc()._str_arg(first if batch else args, "goal").splitlines())
    goal = goal if len(goal) <= 60 else goal[:57] + "..."
    detail = f"{len(tasks)} tasks, first: '{goal}'" if batch else f"'{goal}'"
    return f"[delegate_task] {detail} ({content_len:,} chars result)" + _cc()._result_failure_suffix(content)


def stub_arguments(args: dict) -> str:
    result = ""
    for key, value in args.items():
        preview = " ".join(str(value).splitlines())[:40]
        result += f" {key}={preview}"
        if len(result) >= 120:
            return result[:120]
    return result


def _changed_rows(messages: list[dict[str, Any]], pruned: list[dict[str, Any]]) -> int:
    return sum(original is not replacement and original != replacement for original, replacement in zip(messages, pruned))


def tool_calls_by_result_index(messages: list[dict[str, Any]]) -> dict[int, tuple[str, str]]:
    """``result index -> (tool_name, raw_arguments)`` for every paired ``tool`` row, by the one pairing rule
    (``session_rules.tool_result_pairing.calls_for_rows``: nearest preceding call carrying the id). A result
    with no preceding matching call is absent."""
    from session_rules.tool_result_pairing import UNPAIRED, calls_for_rows

    return {idx: call for idx, call in enumerate(calls_for_rows(messages)) if call is not UNPAIRED}


def carries_signed_reasoning(message: Any) -> bool:
    """An assistant row whose reasoning the provider verifies on replay: Anthropic-signed thinking (in
    ``reasoning_details`` or typed content blocks) or encrypted Codex/Responses reasoning items. Compaction
    checkpoints are not reasoning."""
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return False
    from agent.reasoning_promotion import is_signed_thinking_block

    for key in ("reasoning_details", "content"):
        blocks = message.get(key)
        if isinstance(blocks, list) and any(is_signed_thinking_block(block) for block in blocks):
            return True
    items = message.get("codex_reasoning_items")
    return isinstance(items, list) and any(
        isinstance(item, dict) and item.get("type") != "compaction" and item.get("encrypted_content")
        for item in items
    )


def signed_replay_span(messages: list[dict[str, Any]]) -> range:
    """Rows a provider replays verbatim against signed reasoning: from the latest user row through the last
    assistant row of that turn carrying signed thinking or encrypted reasoning (empty when the turn has
    none). The signature covers the turn's prefix as the model saw it, so shortening a row inside this span
    makes the next request replay reasoning over a transcript it was not produced from."""
    last_user = next((i for i in range(len(messages) - 1, -1, -1)
                      if isinstance(messages[i], dict) and messages[i].get("role") == "user"), -1)
    last_signed = next((i for i in range(len(messages) - 1, last_user, -1) if carries_signed_reasoning(messages[i])), -1)
    return range(max(last_user, 0), last_signed + 1) if last_signed >= 0 else range(0)


def keep_frozen_rows(
    messages: list[dict[str, Any]], pruned: list[dict[str, Any]], frozen: Iterable[int],
) -> tuple[list[dict[str, Any]], int]:
    """*pruned* with every index in *frozen* put back to its original row, and how many shortened rows that
    restored. A prune never adds, drops or reorders rows, so indices line up."""
    out = list(pruned)
    restored = 0
    for idx in frozen:
        if 0 <= idx < min(len(messages), len(out)) and out[idx] is not messages[idx]:
            restored += out[idx] != messages[idx]
            out[idx] = messages[idx]
    return out, restored


def _keep_running_turn(
    messages: list[dict[str, Any]], pruned: list[dict[str, Any]], turn_start: int | None,
) -> tuple[list[dict[str, Any]], int] | None:
    """*pruned* with the turn in progress (from its user row at *turn_start*) put back whole, and how many
    shortened rows that restored; ``None`` when *turn_start* names no user row (skip this round).

    The post-tool site runs between tool rounds of a live turn; a count-only tail let a long tool loop
    stub its own earlier calls, so the model re-ran them or answered blind. ``None`` means the list holds
    no running turn (the turn-start site prunes only the history before it). An index that is not a user
    row (``reanchor_current_turn_user_idx`` answers -1 when no user row survived a compaction) cannot say
    where the running turn starts, so the round fails closed instead of falling back to the count."""
    if turn_start is None:
        return pruned, 0
    if not (isinstance(turn_start, int) and 0 <= turn_start < len(messages)
            and isinstance(messages[turn_start], dict) and messages[turn_start].get("role") == "user"):
        return None
    return [*pruned[:turn_start], *messages[turn_start:]], _changed_rows(messages[turn_start:], pruned[turn_start:])


# Tools whose result is a JSON envelope ({"output": "...", "exit_code": N}) rather than bare text, so a
# line count taken on the raw string counts escaped newlines and always reports one line (#137105).
_JSON_ENVELOPE_TOOLS = frozenset({"terminal", "execute_code"})

# Head and tail kept from an unread tool result that the pressure pass must still demote. Large enough to
# carry the shape of the output (headers, the first rows, the final error), small enough to fit the tail share.
_UNREAD_STUB_EXCERPT_CHARS = 600
# Opens the note an excerpt stub appends after its one-line summary; the generated summary ends here.
_UNREAD_NOTE_SEP = " — the full output was demoted unread"


def tool_output_text(tool_name: str, content: str) -> str:
    """The text a tool result actually shows the model, for counting lines in it.

    A terminal/execute_code result is a JSON envelope (``{"output": "...\\n...", "exit_code": 0}``) whose
    newlines are escaped, so counting on the envelope reports 1 line for a 2,000-line output (#137105). Other
    results carry their payload bare. Unparseable content is its own text.
    """
    if tool_name not in _JSON_ENVELOPE_TOOLS or not content.lstrip().startswith("{"):
        return content
    try:
        parsed = json.loads(content)
    except (ValueError, TypeError, RecursionError):
        return content
    if not isinstance(parsed, dict):
        return content
    parts = [parsed[key] for key in ("output", "stdout", "result", "text") if isinstance(parsed.get(key), str)]
    return "\n".join(parts) if parts else content


def unread_excerpt_stub(tool_name: str, tool_args: str, content: str, disposition: str | None = None) -> str:
    """Stub for an unread tool result that must still give way (it alone exceeds the tail's hard share).

    A one-line summary leaves the model unable to tell what it lost, so it re-runs the call — side effects
    included — or answers blind. Keep the beginning and the end of the output and say how to page the rest,
    the same way the compaction stub points at session history (#137105)."""
    summary = _cc()._summarize_tool_result(tool_name, tool_args, content, disposition)
    output_text = tool_output_text(tool_name, content)
    if len(output_text) <= _UNREAD_STUB_EXCERPT_CHARS * 2:
        return summary
    head = output_text[:_UNREAD_STUB_EXCERPT_CHARS]
    tail = output_text[-_UNREAD_STUB_EXCERPT_CHARS:]
    return (
        f"{summary}{_UNREAD_NOTE_SEP}; its first {_UNREAD_STUB_EXCERPT_CHARS:,} and last "
        f"{_UNREAD_STUB_EXCERPT_CHARS:,} chars follow. Re-read the rest from the source (or page it with a "
        f"narrower command) rather than re-running this call."
        f"\n--- begin excerpt ---\n{head}\n--- end of head / start of tail ---\n{tail}\n--- end excerpt ---"
    )


def fallback_tool_action(tool_name: str, tool_args: str, msg: dict[str, Any], text: str) -> str:
    """Static-fallback Completed-Actions line for one dropped tool row, summarized from the whole
    (redacted) result: eliding a JSON envelope first broke it, so terminal's ``executed: false`` refusal
    marker was lost and a refused call read as one that ran. A row the prune already shortened (marked
    unread excerpt, or a ``[``-led stub naming its archived original; a JSON envelope merely quoting a
    pointer is still parsed) keeps its own generated summary: re-summarizing it turned "did not run" into
    "ran ... -> exit ?". Only that summary line is kept, never the excerpt of output after it."""
    from agent.message_metadata import is_unread_excerpt
    from tools.results import ARCHIVE_POINTER_SEP, has_archive_pointer

    cc = _cc()
    content = msg.get("content")
    if isinstance(content, str) and (
        is_unread_excerpt(msg) or is_outcome_stub(content) or (content.startswith("[") and has_archive_pointer(content))
    ):
        # A blocked multiline command can put its verdict after a newline.
        summary = content.partition(_UNREAD_NOTE_SEP)[0].rsplit(ARCHIVE_POINTER_SEP, 1)[0]
        return cc._compact_fallback_turn(summary)
    raw = cc._redact_compaction_text(content) if isinstance(content, str) else text
    return cc._compact_fallback_turn(cc._summarize_tool_result(tool_name, tool_args, raw or "", msg.get("effect_disposition")))


class ProactivePruneMixin:
    """``ContextCompressor`` mixin: the deterministic, no-LLM tool-result prune and its commit."""

    # The host skips this prune for a session with no store row (batch runs): their originals live nowhere else.
    prune_needs_session_store = True

    if TYPE_CHECKING:
        _prune_old_tool_results: Any
        _protect_head_size: Any
        _session_db: Any
        _session_id: str
        context_length: int
        max_tokens: Optional[int]
        _known_context_length: Any
        protect_last_n: int
        tail_token_budget: int
        proactive_prune_tokens: int
        proactive_prune_min_reclaim_tokens: int
        _warn_reclamation_no_op: Any
        _store_interface: Any

    def would_proactively_prune(self, current_tokens: int | None = None) -> bool:
        """Configured on AND above its trigger: the two state-free preconditions
        ``prune_tool_results_only`` checks first, published so the host can tell a withheld prune
        from a no-op. Not a prediction that a prune would commit (tail, runway and reclaim gate
        need the scan)."""
        return self.proactive_prune_tokens > 0 and (
            current_tokens is None or current_tokens >= self.proactive_prune_tokens
        )

    def note_projection_committed(self, credit: int) -> None:
        """A committed projection stubbed rows every recorded prompt count priced. A speculative display seed
        (``last_prompt_tokens`` above 0 and not paired with a real reading) priced the pre-projection rough
        request: back to 0, so the next gate re-measures. Real readings lose ``credit``, the provider count the
        caller re-priced its usage anchor by (0 without one: nothing proves the reading priced those rows), so
        the provider-vs-rough gap stays whole. The -1 post-compaction sentinel is left alone."""
        real = self.last_real_prompt_tokens
        if self.last_prompt_tokens > 0 and self.last_prompt_tokens != real:
            self.last_prompt_tokens = 0
        elif credit > 0 and self.last_prompt_tokens > 0:
            self.last_prompt_tokens = max(1, self.last_prompt_tokens - credit)
        if credit > 0 and real > 0:
            self.last_real_prompt_tokens = max(1, real - credit)

    def prune_tool_results_only(
        self, messages: list[dict[str, Any]], current_tokens: int | None = None, *, cold_cache: bool = False,
        turn_start: int | None = None, accept: Optional[Callable[[list[dict[str, Any]]], bool]] = None,
        account_as_cold: bool | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Deterministic, no-LLM tool-result prune: on an already-expired provider cache (``cold_cache``,
        on by default), else gated on ``proactive_prune_tokens`` (off by default).

        ``turn_start`` indexes the user row of the turn in progress: nothing from it on is shortened, and an
        index that names no user row skips the round. The protected tail never starts inside one assistant
        step's parallel results (its boundary moves back to the step); each older result is selected on its
        own. ``accept`` (optional) sees the archived candidate before anything durable is written; a
        ``False`` discards its archives and returns the input untouched. ``account_as_cold`` (default: ``cold_cache``)
        decides only the post-commit runway/credit update, for a caller that enters on the cold gate while the
        cache may still be warm. Every result that is shortened has its full original written to ``cache/pruned/`` first and its stub names the file; a
        result whose write fails is left whole, so no committed prune loses an original (unflushed rows
        included: the store never needs to have seen the body).

        Protects the tail by message COUNT only. A warm commit breaks the prompt cache, so it requires
        ``proactive_prune_min_reclaim_tokens`` (less what cold prunes freed since the last warm one) and a
        full regrowth runway; otherwise returns the INPUT object as ``(messages, 0)``. ``cold_cache`` (the
        provider cache has already expired) has nothing to break: no token trigger, the gate is
        ``_COLD_CACHE_MIN_RECLAIM_TOKENS`` (lower only when the warm prune is on with a lower gate) and the
        runway is neither checked nor moved. The rearm gate is
        measured on message bodies only, so it is bypassed (never the reclaim gate) when a provider-billed ``current_tokens`` reading already
        puts the request over ``threshold_tokens`` (#101889); every no-op taken while over threshold
        is logged once per distinct reason.

        ``_prune_old_tool_results`` runs all deterministic passes: (1) dedup byte-identical tool results —
        keeps the newest full copy and back-references older exact duplicates ANYWHERE in the list
        (including the protected tail), so no unique content is ever lost; (2) summarize non-tail tool
        results larger than ``min_prune_chars``; (3) truncate oversized tool_call arguments on non-tail
        assistant messages; (3.5) retire image payloads on all but the newest ``_MAX_KEEP_TOOL_IMAGES``
        image-bearing tool results, except a pending round that fits the hard share (#92699). Only pass (2)'s floor is
        raised by ``proactive_prune_min_result_chars``; passes (1) and (3) keep their own fixed floors. The
        recent-tail protection applies to passes (2) and (3); pass (1) is tail-agnostic by design because
        dedup is lossless.
        """
        # The cold path needs no trigger: an already-expired cache has no prefix left to break.
        if not (cold_cache or self.would_proactively_prune(current_tokens)):
            return messages, 0
        if len(messages) <= self.protect_last_n + self._protect_head_size(messages) + 1:
            self._warn_reclamation_no_op("prune:tail_only", current_tokens)
            return messages, 0
        _estimate_msg_budget_tokens = _cc()._estimate_msg_budget_tokens
        before = sum(_estimate_msg_budget_tokens(m) for m in messages)
        # Under-threshold runway skip is ordinary hysteresis (silent); above it the lockout is the bug.
        if (not cold_cache and before < self._proactive_prune_rearm_tokens
                and not self._billed_basis_over_threshold(current_tokens)):
            return messages, 0
        # Capability gate first: a store that cannot archive (no writer handle nor archive_and_compact, or no bound row) loses the originals.
        session_db, session_id = self._session_db, self._session_id
        if session_db and not (session_id and (self._store_interface() is not None
                                               or class_provides(session_db, ArchiveCompactor))):
            self._warn_reclamation_no_op("prune:store_cannot_persist", current_tokens)
            return messages, 0
        # The tail never starts inside one step's parallel results (a count-only tail split the step).
        # Only a boundary ON a tool row splits one; a group that ends right before it is already whole.
        boundary = len(messages) - self.protect_last_n
        if 0 < boundary < len(messages) and messages[boundary].get("role") == "tool":
            boundary = self._align_boundary_backward(messages, boundary)
        protect_tail = len(messages) - boundary
        pruned_msgs, pruned_count = self._prune_outside_protected_head(
            messages, protect_tail_count=protect_tail, protect_tail_tokens=None, min_prune_chars=self.proactive_prune_min_result_chars,
        )
        kept = _keep_running_turn(messages, pruned_msgs, turn_start)
        if kept is None:
            self._warn_reclamation_no_op("prune:running_turn_unknown", current_tokens)
            return messages, 0
        pruned_msgs, restored = kept
        # Signed thinking / encrypted reasoning replays against the turn's prefix as the model saw it.
        pruned_msgs, restored_signed = keep_frozen_rows(messages, pruned_msgs, signed_replay_span(messages))
        pruned_count = max(0, pruned_count - restored - restored_signed)
        if not pruned_count:
            # No-op contract: return the INPUT object so callers can gate on `result is not input`.
            self._warn_reclamation_no_op("prune:nothing_eligible", current_tokens)
            return messages, 0
        # Prompt-cache hysteresis: commit only when the reclaim is meaningful.
        gate = self.proactive_prune_min_reclaim_tokens
        # The warm gate lowers the cold one only when the warm prune is on (it is off by default).
        cold_gate = min(gate, _COLD_CACHE_MIN_RECLAIM_TOKENS) if self.proactive_prune_tokens > 0 else _COLD_CACHE_MIN_RECLAIM_TOKENS
        min_reclaim = cold_gate if cold_cache else max(cold_gate, gate - self._proactive_prune_cold_credit)
        if before - sum(_estimate_msg_budget_tokens(m) for m in pruned_msgs) < min_reclaim:
            self._warn_reclamation_no_op("prune:reclaim_below_minimum", current_tokens, before=before)
            return messages, 0
        return self._commit_prune(
            messages, pruned_msgs, pruned_count, before=before, min_reclaim=min_reclaim, current_tokens=current_tokens,
            accept=accept, account_as_cold=cold_cache if account_as_cold is None else account_as_cold,
        )

    def prune_for_overflow(
        self, messages: list[dict[str, Any]], *, accept: Callable[[list[dict[str, Any]]], bool],
    ) -> tuple[list[dict[str, Any]], int]:
        """Provider overflow (#170560): commit, on its own, the tool-result prune ``compress()`` makes before it
        summarizes, when ``accept`` says the pruned request fits. Returns the INPUT object as ``(messages, 0)``
        when nothing was committed, so the caller falls back to the summary pass.

        The plan is ``compress()``'s own (``_plan_compaction_window``: token-budget tail, every deterministic
        pass, the protected head kept whole), so the committed rows are a subset of what that pass would have
        rewritten. Unlike the proactive prune it reaches into the running turn: the provider already refused it
        whole. Two kinds of row stay as they are: signed-reasoning replay rows (the model saw them so), and the
        pending tool round, which the model has not read yet. ``compress()`` may excerpt an oversized pending round
        because its summary reads the originals; a resend with no summary would leave the model to ask for the same
        output again, and the next round would overflow the same way. Every shortened original is archived first
        (``_commit_prune``). A transcript already pruned this way plans nothing new, so a second rejection of the
        same request reaches the summary pass."""
        if self._session_db is None or not self._session_id:  # the originals would live nowhere else
            return messages, 0
        pruned_msgs, pruned_count = self._prune_outside_protected_head(
            messages, protect_tail_count=self.protect_last_n, protect_tail_tokens=self.tail_token_budget,
            allow_oversized_head=False,
        )
        frozen = {*signed_replay_span(messages), *_cc()._pending_tool_round(messages)}
        pruned_msgs, restored = keep_frozen_rows(messages, pruned_msgs, frozen)
        pruned_count = max(0, pruned_count - restored)
        if not pruned_count:
            return messages, 0
        _estimate_msg_budget_tokens = _cc()._estimate_msg_budget_tokens
        before = sum(_estimate_msg_budget_tokens(m) for m in messages)
        # A cache-breaking rewrite like a warm prune: the next warm prune waits for a full regrowth.
        return self._commit_prune(
            messages, pruned_msgs, pruned_count, before=before, min_reclaim=1, current_tokens=None, accept=accept,
            account_as_cold=False,
        )

    def _commit_prune(
        self, messages: list[dict[str, Any]], pruned_msgs: list[dict[str, Any]], pruned_count: int, *, before: int,
        min_reclaim: int, current_tokens: int | None, accept: Optional[Callable[[list[dict[str, Any]]], bool]],
        account_as_cold: bool,
    ) -> tuple[list[dict[str, Any]], int]:
        """Archive every shortened original, re-check the reclaim and ``accept`` on what is left, then commit the
        rows durably (in place, else through the fenced compaction commit). The INPUT object as ``(messages, 0)``
        whenever nothing was written."""
        # No information loss: every shortened result's original goes to disk first and its stub names the
        # file; a result whose write fails stays whole, so the gate is re-checked on what is left.
        from tools.results import archive_pruned_originals, discard_archives
        from agent.compaction.attempt import with_pruned_row_skill_safety_rule
        _estimate_msg_budget_tokens = _cc()._estimate_msg_budget_tokens
        session_db, session_id = self._session_db, self._session_id
        gate = self.proactive_prune_min_reclaim_tokens
        pruned_msgs, archives, unarchived = archive_pruned_originals(messages, pruned_msgs, session_id)
        pruned_msgs = with_pruned_row_skill_safety_rule(messages, pruned_msgs)
        pruned_count -= unarchived
        after = sum(_estimate_msg_budget_tokens(m) for m in pruned_msgs)
        reclaimed = max(0, before - after)
        if not pruned_count or reclaimed < min_reclaim:
            discard_archives(archives)
            self._warn_reclamation_no_op("prune:archive_write_failed" if unarchived else "prune:reclaim_below_minimum", current_tokens, before=before)
            return messages, 0
        if accept is not None:
            try:
                accepted = bool(accept(pruned_msgs))
            except Exception:
                discard_archives(archives)
                raise
            if not accepted:
                discard_archives(archives)
                return messages, 0
        if account_as_cold:
            # Nothing to protect: keep the warm runway and credit the reclaim to the next warm gate.
            next_rearm_tokens, cold_credit = self._proactive_prune_rearm_tokens, self._proactive_prune_cold_credit + reclaimed
        else:  # Require a full trigger-sized regrowth before the next cache-breaking rewrite.
            next_rearm_tokens, cold_credit = after + max(reclaimed, self.proactive_prune_tokens, gate), 0
        if session_db and session_id:
            _cc_ = _cc()
            from persistence.core.errors import HeldRowRewritten
            from persistence.workers.vocabulary import (
                PROACTIVE_PRUNE_COLD_CREDIT_MODEL_CONFIG_KEY, PROACTIVE_PRUNE_REARM_MODEL_CONFIG_KEY,
            )
            model_config_patch = {PROACTIVE_PRUNE_REARM_MODEL_CONFIG_KEY: next_rearm_tokens,
                                  PROACTIVE_PRUNE_COLD_CREDIT_MODEL_CONFIG_KEY: cold_credit}
            StaleHeldHistory = _cc_.StaleHeldHistory
            _DB_PERSISTED_MARKER = _cc_._DB_PERSISTED_MARKER
            rewritten = None
            try:
                # Raises StaleHeldHistory when another compaction already won, for both commit paths.
                store = self._store_interface()
                watermark = _cc_._archive_watermark_for(session_db, session_id, messages, persistence=store)
                rewritten = self._rewrite_pruned_rows_in_place(
                    session_db, session_id, messages, pruned_msgs, model_config_patch, persistence=store)
                if rewritten is None:
                    from agent.compaction.persistence.store import commit_compaction, coverage_for_commit
                    covered_ids, unresolved_held = coverage_for_commit(
                        session_db, session_id, messages, persistence=store)
                    commit_compaction(
                        session_db, store, session_id, pruned_msgs,
                        model_config_patch=model_config_patch,
                        watermark=watermark,
                        covered_ids=covered_ids, unresolved_held=unresolved_held,
                        held_for_cas=messages)
            except StaleHeldHistory:
                # Another compaction already committed this session's history; a lease-less prune of the
                # generation this process holds would publish beside the winner. Leave the input alone.
                logger.info("Proactive tool-result prune skipped: another compaction already committed this session")
                discard_archives(archives)
                self._warn_reclamation_no_op("prune:stale_generation", current_tokens, before=before)
                return messages, 0
            except HeldRowRewritten:
                # The full writer's in-transaction CAS fence tripped: a held row changed between the
                # precheck and the commit. Same disposition as StaleHeldHistory — nothing was written.
                logger.info("Proactive tool-result prune skipped: a held row was rewritten in place before the commit")
                discard_archives(archives)
                self._warn_reclamation_no_op("prune:stale_generation", current_tokens, before=before)
                return messages, 0
            except Exception as exc:  # health: allow BLE001 -- the commit boundary keeps the original transcript on any store failure (#124102)
                # Uncertain outcome (a worker may have committed and lost the reply): the transcript may already
                # point at these archives, so they stay; the reference-aware retention sweep reclaims unused ones.
                logger.warning("Proactive tool-result prune DB commit failed; keeping the original transcript: %s", exc)
                return messages, 0
            # Shared post-commit stamp site with the in-place commit.
            # See #98450. The in-place rewrite wrote no new rows, so only already-durable messages
            # carry the marker; unwritten ones reach the DB through the next flush.
            stamp_db_persisted_markers = _cc_.stamp_db_persisted_markers
            if rewritten is None:
                stamp_db_persisted_markers(pruned_msgs)
            else:
                stamp_db_persisted_markers([
                    replacement for original, replacement in zip(messages, pruned_msgs)
                    if original.get(_DB_PERSISTED_MARKER)])
        self._proactive_prune_rearm_tokens, self._proactive_prune_cold_credit = next_rearm_tokens, cold_credit
        # Reclamation just ran: let a future lockout warn again.
        self._last_reclaim_block_warn = None
        return pruned_msgs, pruned_count

    def _prune_outside_protected_head(
        self, messages: list[dict[str, Any]], *, allow_oversized_head: bool = True, **kwargs: Any,
    ) -> tuple[list[dict[str, Any]], int]:
        """``_prune_old_tool_results`` with the protected head (system prompt plus ``protect_first_n`` rows,
        decayed after the first compaction) put back whole: the head is the part of the transcript a
        configured ``protect_first_n`` promises to keep verbatim, so no pass may stub a row inside it.

        With ``allow_oversized_head=False`` (``compress()``'s plan) a head that alone exceeds the context
        window keeps its pruned rows: no compaction can fit a head that never shrinks, so restoring it would
        block every later turn. The pruned originals are archived byte-exact like any other stub."""
        pruned, count = self._prune_old_tool_results(messages, **kwargs)
        head = range(self._protect_head_size(messages))
        if not allow_oversized_head and self._head_exceeds_window(messages, head):
            return pruned, count
        pruned, restored = keep_frozen_rows(messages, pruned, head)
        return pruned, max(0, count - restored)

    def _head_exceeds_window(self, messages: list[dict[str, Any]], head: range) -> bool:
        """Whether the rows at *head* alone estimate above the context window."""
        window = self._known_context_length()
        if not isinstance(window, int) or isinstance(window, bool) or window <= 0:
            return False
        estimate = _cc()._estimate_msg_budget_tokens
        return sum(estimate(messages[i]) for i in head if i < len(messages) and isinstance(messages[i], dict)) > window

    def _rewrite_pruned_rows_in_place(
        self, session_db: Any, session_id: str, messages: list[dict[str, Any]],
        pruned_msgs: list[dict[str, Any]], model_config_patch: dict[str, Any], *, persistence: Any = None,
    ) -> Optional[int]:
        """Commit a prune by rewriting only its changed rows (#124102); ``None`` means use the full rewrite.

        A prune edits the content of a few existing messages and never adds, drops or reorders one, so the
        durable rows it touched can be updated where they are. That needs a store with
        ``rewrite_pruned_rows`` and unwritten messages only at the end (the next flush appends those in
        order; one sitting before durable rows would land out of order). A row the store cannot name
        exactly also falls back: ``archive_and_compact`` handles every shape. A row it *can* name whose
        stored body changed is not ambiguity but a lost race, and raises ``StaleHeldHistory`` so the
        caller skips the pass rather than republishing the held generation. With the storage interface
        handle *persistence* the rewrite goes through it, and each rewritten replacement takes its row's
        new ``_db_row_snapshot``.
        """
        if (persistence is None and not class_provides(session_db, PrunedRowRewriter)) or len(messages) != len(pruned_msgs):
            return None
        from persistence.core.errors import PruneRowStale, PruneRowUnresolved

        _DB_PERSISTED_MARKER = _cc()._DB_PERSISTED_MARKER
        ignored = {_DB_PERSISTED_MARKER, "_row_id"}
        changes: list[tuple] = []
        unwritten_seen = False
        for original, replacement in zip(messages, pruned_msgs):
            if not isinstance(original, dict) or not isinstance(replacement, dict):
                return None
            if not original.get(_DB_PERSISTED_MARKER):
                unwritten_seen = True
                continue
            if unwritten_seen:
                return None
            if ({k: v for k, v in original.items() if k not in ignored}
                    != {k: v for k, v in replacement.items() if k not in ignored}):
                changes.append((original, replacement))
        try:
            if persistence is None:
                assert class_provides(session_db, PrunedRowRewriter)
                return session_db.rewrite_pruned_rows(session_id, changes, model_config_patch=model_config_patch)
            from agent.compaction.persistence.store import held_message
            from persistence.conversation.messages import NewMessage, PrunedRowChange
            result = persistence.messages.rewrite_pruned_rows(session_id, [
                PrunedRowChange(held_message(original), NewMessage.from_live(replacement), NewMessage.from_live(original))
                for original, replacement in changes], model_config_patch=model_config_patch)
        except PruneRowStale as exc:
            # A named row whose stored body changed is another writer's generation, which is exactly
            # what StaleHeldHistory exists to catch — the in-place prune preserved the row ids, so
            # _archive_watermark_for could not see it. Falling back would hand this stale transcript to
            # archive_and_compact, which archives rows it never compared and republishes the held text
            # over the newer one. Fail closed; the caller skips the pass.
            raise _cc().StaleHeldHistory(str(exc)) from exc
        except PruneRowUnresolved as exc:
            logger.info("Proactive prune: in-place rewrite refused (%s); using the full rewrite", exc)
            return None
        for (_, replacement), snapshot in zip(changes, result.snapshots):
            if snapshot is not None:
                replacement["_db_row_snapshot"] = snapshot
        return result.rewritten

    @classmethod
    def _demote_unread_at(
        cls, result: list[dict[str, Any]], idx: int, calls: dict[int, tuple[str, str]],
        min_prune_chars: int, protected_skills: Optional[set[str]] = None,
    ) -> bool:
        """Like ``_demote_tool_result_at`` but keeps a head/tail excerpt: the row is output the model has
        not read yet, so a one-line stub makes it answer blind or re-run the call (#137105). A row the
        excerpt cannot shrink (an image payload, a body barely past the excerpt size) takes the ordinary
        demotion instead: an unread round over the hard share must still give way."""
        from agent.message_metadata import is_unread_excerpt, mark_unread_excerpt

        cc = _cc()
        msg = result[idx]
        if is_unread_excerpt(msg):
            return False
        content = msg.get("content", "")
        tool_name, tool_args = calls.get(idx, ("unknown", ""))
        if (
            msg.get("role") == "tool" and cc._is_demotable_text(content, min_prune_chars)
            and not cc._is_protected_skill_row(tool_name, tool_args, protected_skills)
            and len(excerpt := unread_excerpt_stub(tool_name, tool_args, content, msg.get("effect_disposition"))) < len(content)
        ):
            result[idx] = shortened_result(msg, excerpt, tool_name)
            mark_unread_excerpt(result[idx])
            return True
        return cls._demote_tool_result_at(result, idx, calls, min_prune_chars, protected_skills)

    def _pressure_demote_tail(
        self, result: list[dict[str, Any]], prune_boundary: int, protect_tail_tokens: int,
        calls: dict[int, tuple[str, str]], min_prune_chars: int, spared: range,
    ) -> int:
        """Pass 4: demote tool-result bodies inside the protected tail when it alone exceeds the soft
        budget (#61932). Keeps a short recent floor and the ``spared`` pending tool round verbatim; overrides
        the skill guard (else the dead-end recurs). Tool-call arguments stay byte-exact. Returns the number of
        tool results demoted."""
        cc = _cc()
        soft_ceiling = self._tail_soft_ceiling(protect_tail_tokens)
        demote_end = len(result) - min(cc._PRESSURE_KEEP_RECENT_MESSAGES, len(result))
        start = max(0, prune_boundary)
        # Every row of the round the model has not read yet, hard-share or not: when the round is too big to
        # spare, each of its results still gets an excerpt rather than a one-line stub (kvnloo on #156097).
        pending_round = cc._pending_tool_round(result)

        if demote_end <= prune_boundary:
            return 0
        # Repricing the tail after each visit is quadratic. Only replaced rows change its total.
        region_tokens = sum(cc._estimate_msg_budget_tokens(result[i]) for i in range(start, len(result)))
        if region_tokens <= soft_ceiling:
            return 0
        demoted = 0

        def _shrink_at(i: int) -> None:
            nonlocal demoted, region_tokens
            if i in spared:
                return
            # An unread row keeps a head/tail excerpt: a one-line stub for output the model never saw
            # invites the same blind answer or re-run this PR exists to stop (#137105, kvnloo on #156097).
            demote = self._demote_unread_at if i in pending_round else self._demote_tool_result_at
            original = result[i]
            if demote(result, i, calls, min_prune_chars):
                demoted += 1
                region_tokens += cc._estimate_msg_budget_tokens(result[i]) - cc._estimate_msg_budget_tokens(original)

        for i in range(start, demote_end):
            _shrink_at(i)
            if region_tokens <= soft_ceiling:
                break
        # If the recent floor is still dominated by huge tool bodies, demote all but the newest.
        if region_tokens > soft_ceiling:
            last_tool_idx = next((i for i in range(len(result) - 1, -1, -1) if result[i].get("role") == "tool"), None)
            for i in (i for i in range(start, len(result)) if i != last_tool_idx):
                _shrink_at(i)
            # Last resort, unless it is the spared pending round: the newest body may exceed the soft budget
            # alone (one 200KB read) and must still give way. An unread row keeps a head/tail excerpt so the
            # model can page it; any other row takes the plain one-line stub (#137105).
            if (
                last_tool_idx is not None and last_tool_idx not in spared and last_tool_idx >= prune_boundary
                and region_tokens > soft_ceiling
            ):
                _shrink_at(last_tool_idx)
        if demoted and not self.quiet_mode:
            logger.info(
                "Pre-compression pressure demotion: reclaimed protected-tail tool output (%d change(s); "
                "protected region now ~%s tokens, soft ceiling %s)",
                demoted, f"{region_tokens:,}", f"{soft_ceiling:,}",
            )
        return demoted

    def _spared_pending_tool_round(self, messages: list[dict[str, Any]]) -> range:
        """Return the pending round, owning assistant(tool_calls) row included, only when it fits the input window's
        hard share. The call's args are part of the unread round: the model reads its result next to them."""
        cc = _cc()
        pending = cc._pending_tool_round(messages)
        if pending and pending.start > 0 and messages[pending.start - 1].get("tool_calls"):
            pending = range(pending.start - 1, pending.stop)
        input_window = self._effective_input_window(
            self._known_context_length() or 0, self.max_tokens)
        hard_share = int(input_window * cc.TAIL_MAX_CONTEXT_FRACTION)
        return pending if sum(cc._estimate_msg_budget_tokens(messages[i]) for i in pending) <= hard_share else range(0)


# ------------------------------------------------------------------------------------------------
# One-line tool-result summaries and the [SKILL_PRUNED: ...] ghost-skill marker
# ------------------------------------------------------------------------------------------------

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


# A whole marker (canonical or paraphrased up to its closing bracket) plus the one space joining it to a stub
# line, so dropping a repeat leaves the line intact.
_SKILL_PRUNED_MARKER_SPAN_RE = re.compile(r"( ?)(?:" + _SKILL_PRUNED_MARKER_RE.pattern + r")[^\]\n]*\]?")


def _dedupe_pruned_skill_markers(text: str) -> str:
    """Leave one canonical prune marker per skill in *text*: the first recognized marker of each skill (a
    paraphrase included) becomes the canonical one, every later one is dropped. A summary that folds several
    loads of one skill (one stub line per load, or a previous summary's marker beside a fresh stub) still
    names that skill once."""
    seen: set[str] = set()

    def first_only(match: re.Match[str]) -> str:
        if match.group(2) in seen:
            return ""
        seen.add(match.group(2))
        return match.group(1) + _skill_pruned_marker(match.group(2))

    return _SKILL_PRUNED_MARKER_SPAN_RE.sub(first_only, text)


def _is_summary_stub(content: str) -> bool:
    """True for a ``[tool] ... (N chars)`` summary or a lean-tail demotion stub."""
    s = without_skill_safety_rule(content)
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


def _patch_shape(args: dict) -> str:
    """The ``patch`` call's edit shape as its wire value; ``"replace"`` when the arguments pick neither."""
    from tools.builtin.files.v4a import patch_shape

    shape = patch_shape(args)
    return shape.value if shape is not None else "replace"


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
        _sum(name, {**args, "shape": _patch_shape(args)}, *rest),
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
    if tool_name.startswith(_MCP_RESULT_PREFIX):
        return _mcp_tool_result_stub(tool_name, args, content, content_len)
    first_arg = stub_arguments(args)
    return f"[{tool_name}]{first_arg} ({content_len:,} chars result)" + _result_failure_suffix(content)


# Dynamic MCP names (``mcp__<server>__<tool>`` and the older ``mcp_<server>_<tool>``) have no row
# in the exact-name table, so they used to fall through to a char-count line (#88042).
_MCP_RESULT_PREFIX = "mcp_"
# ``_is_summary_stub`` keeps a ``[tool] ... (N chars result)`` line only under 400 characters.
_MCP_STUB_MAX_CHARS = 399
_MCP_HASH_LEN = 12
# Keys the MCP handler stores together. ``_meta`` is paging metadata, not the document.
_MCP_ENVELOPE_KEYS = frozenset({"result", "structuredContent", "_meta"})


def _mcp_tool_result_stub(tool_name: str, args: dict, content: str, content_len: int) -> str:
    """One-line MCP stub: arguments, payload fingerprint, line count, stored size, outcome.

    The fingerprint identifies this stored result during pruning. It does not stop a later
    call: ``_dedupe_tool_results`` only collapses identical rows already in the transcript.
    The document stays out of the line because MCP text is untrusted.
    """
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
    suffix = _payload_failure_suffix(payload)
    if not suffix:
        return ""
    return _failure_suffix(None) if wrapped else suffix


# ------------------------------------------------------------------------------------------------
# Prune call sites: post-tool round, cold turn start, route change, idle offload
# ------------------------------------------------------------------------------------------------

def run_proactive_prune(
    agent: Any, messages: list[dict[str, Any]], current_tokens: int, effective_task_id: Any,
) -> list[dict[str, Any]]:
    """Run the post-tool prune helper once (same gates, suppression accounting and commit contract);
    the read dedup resets on a commit. Returns the list the loop continues with."""
    from agent.compaction.turn.preflight_flow import _proactive_tool_result_prune

    return _proactive_tool_result_prune(agent, agent.context_compressor, messages, current_tokens,
                                        effective_task_id=effective_task_id)


def turn_start_cold_prune(agent: Any, out: Any, effective_task_id: Any) -> None:
    """Turn-start prune, only on an already-expired provider cache (the rewrite then costs no cache break).

    Runs on the history BEFORE this turn's user row and only while that row (and everything after it) is
    still unwritten: the commit then cannot touch it, so the turn-start persist and ``api_content`` stamp
    handle it exactly as on an unpruned turn. A row the TUI/Desktop already wrote at submit is skipped: the
    commit would clone it under a new id while the live dict keeps the old ``_row_id``. The prune replaces
    bodies in place and never drops rows, so ``current_turn_user_idx`` stays valid.
    """
    from agent.prompt_cache_clock import prompt_cache_is_cold

    idx = out.current_turn_user_idx
    _DB_PERSISTED_MARKER = _cc()._DB_PERSISTED_MARKER
    if (out.compressed or out.blocked or not agent.compression_enabled
            or not isinstance(idx, int) or not 0 < idx < len(out.messages)
            or any(isinstance(m, dict) and (m.get("_row_id") or m.get(_DB_PERSISTED_MARKER))
                   for m in out.messages[idx:])
            or not prompt_cache_is_cold(agent)):
        return
    from agent import turn_context as _tc

    prefix = out.messages[:idx]
    tokens = _tc._preflight_request_tokens(agent, out.messages, out.active_system_prompt or "")
    pruned = run_proactive_prune(agent, prefix, tokens, effective_task_id)
    if pruned is not prefix and len(pruned) == len(prefix):
        out.messages = pruned + out.messages[idx:]


@dataclass
class RouteOffloadVerdict:
    action: str
    messages: Any


def route_change_offload(
    agent: Any, *, messages: Any, current_turn_user_idx: Any, active_system_prompt: Any, effective_task_id: Any,
) -> RouteOffloadVerdict:
    """Before every request: the cold offload on a route that has not answered this prefix yet.

    A fallback switches provider/model inside the turn and its restart never reaches the turn-start prune,
    so without this the new route's first request writes all the old tool output and marks it warm. Only
    ``route_changed`` counts here (an expiry is the turn-start job). The running turn is never shortened
    (``turn_start``), so this is safe on any iteration. Each clock event is checked once per route: a retry
    on the same route before a response does not redo the estimate, and a commit makes the window
    ``compacted`` so the next iteration stands down."""
    from agent.prompt_cache_clock import _display_route, cache_window

    window = cache_window(agent)
    if window is None or window.reason != "route_changed" or not agent.compression_enabled:
        return RouteOffloadVerdict("fallthrough", messages)
    state = turn_state_of(agent)
    seen = (prompt_cache_event(agent), _display_route(agent))
    previous = state.route_offload_checked
    if previous is not None and previous[0] is seen[0] and previous[1] == seen[1]:
        return RouteOffloadVerdict("fallthrough", messages)
    state.route_offload_checked = seen
    from agent import turn_context as _tc
    from agent.compaction.turn.preflight_flow import _proactive_tool_result_prune

    tokens = _tc._preflight_request_tokens(agent, messages, active_system_prompt or "")
    pruned = _proactive_tool_result_prune(agent, agent.context_compressor, messages, tokens,
                                          turn_start=current_turn_user_idx, effective_task_id=effective_task_id)
    return RouteOffloadVerdict("fallthrough", pruned)


def offload_cold_history(agent: Any, messages: list[dict[str, Any]], task_id: Any = None) -> list[dict[str, Any]]:
    """Step 3's offload on an idle chat whose cache is over (``PromptCacheWarmer.claim_edge`` answered
    ``"offload"``):
    the same cold prune a return after expiry runs (byte-exact archive + pointer, protected tail, the
    16k reclaim gate), run by the surface that owns the chat so it is already small when the person comes
    back. Returns the history to keep (the input object when nothing committed)."""
    from agent.prompt_cache_clock import prompt_cache_is_cold

    if not messages or not agent.compression_enabled or not prompt_cache_is_cold(agent):
        return messages
    from agent.compaction.modes.manual import estimate_request_tokens

    pruned = run_proactive_prune(agent, messages, estimate_request_tokens(agent, messages),
                                 task_id or (agent.session_id if isinstance(agent, SessionBound) else None) or "default")
    return pruned if pruned is not messages and len(pruned) == len(messages) else messages
