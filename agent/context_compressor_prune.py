"""The proactive tool-result prune: deterministic passes plus the in-place row commit (#124102).

Split out of :mod:`agent.context_compressor` (FILE_LINES ratchet): the prune is a self-contained
reclamation feature. The origin module keeps the ``ContextCompressor`` class; this sibling owns
``prune_tool_results_only`` and its in-place commit helper, plus the pre-compression pressure pass over the
protected tail and the head/tail excerpt it gives a tool round the model has not read yet (#137105). Log name parity with the origin
module, and every origin-module symbol is read through ``_cc()`` at call time so tests that patch
``agent.context_compressor.X`` stay effective.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

from agent.message_metadata import is_unread_excerpt, mark_unread_excerpt
from persistence.workers.vocabulary import PROACTIVE_PRUNE_COLD_CREDIT_MODEL_CONFIG_KEY, PROACTIVE_PRUNE_REARM_MODEL_CONFIG_KEY
from tools.results import ARCHIVE_POINTER_SEP, has_archive_pointer

logger = logging.getLogger("agent.context_compressor")
# Reclaim gate on an already-expired provider cache: there is no cache break to amortize.
_COLD_CACHE_MIN_RECLAIM_TOKENS = 16_000


def _cc():
    """The origin module, resolved lazily: avoids the import cycle and keeps tests that patch
    ``agent.context_compressor.X`` effective (attributes are read at call time)."""
    from agent import context_compressor
    return context_compressor


def excerpt_running_turn(rows: list[dict[str, Any]], engine: Any) -> None:
    """Shrink a UID-less engine's restored tool round, not its ask, call IDs or loaded skills.

    Apply the engine's threshold to the aggregate: many modest results can fill the
    window together. Keep the newest output whole once the round fits the budget.
    """
    tools = [i for i, row in enumerate(rows) if isinstance(row, dict) and row.get("role") == "tool"
             and isinstance(row.get("content"), str)]
    size = sum(len(rows[i]["content"]) for i in tools)
    configured = getattr(engine, "proactive_prune_min_result_chars", None)
    budget = configured if isinstance(configured, int) and configured > 0 else 8000
    if size <= budget:
        return
    cc = _cc()
    calls = cc._tool_calls_by_id(rows)
    protected = cc._collect_protected_skill_names(rows, 0)
    from agent.compression_marker import ELISION_MARKER_MAX_LEN, elide_middle

    # A full unread stub per call can itself overflow a wide parallel round.
    # Keep both ends even at the expense of the target when markers alone won't fit.
    share = budget // len(tools)
    edge = max(1, (share - ELISION_MARKER_MAX_LEN) // 2)
    for i in tools:
        original = rows[i]
        body = original["content"]
        name, args = calls.get(original.get("tool_call_id", ""), ("unknown", ""))
        if cc._is_protected_skill_row(name, args, protected) or not cc._is_demotable_text(body, 0):
            continue
        if len(body) <= share:
            continue
        excerpt = body if is_unread_excerpt(original) else unread_excerpt_stub(name, args, body)
        if len(excerpt) > share:
            excerpt = elide_middle(body, edge, edge)
        if len(excerpt) >= len(body):
            continue
        rows[i] = {**original, "content": excerpt}
        mark_unread_excerpt(rows[i])
        rows[i].pop("api_content", None)
        size -= len(body) - len(excerpt)
        if size <= budget:
            break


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


def _code_result_payload(content: str) -> dict:
    # Subdirectory instructions can follow the JSON result on the same tool row.
    try:
        payload, _ = json.JSONDecoder().raw_decode(content.lstrip())
    except (ValueError, RecursionError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _kernel_note(payload: dict, status: str) -> str:
    kernel = payload.get("kernel")
    if not isinstance(kernel, dict):
        return ""
    if kernel.get("state_lost") is True or (
        status in ("timeout", "interrupted")
        and (kernel.get("mode") == "session" or kernel.get("remote") is True)
    ):
        return "kernel state lost"
    return "; ".join(note for key, note in (("state_reset", "kernel state reset"), ("ended", "kernel ended"))
                     if kernel.get(key) is True)


def _code_result_suffix(payload: dict) -> str:
    status = payload.get("status")
    status = status if isinstance(status, str) else ""
    label = {"error": "FAILED", "timeout": "TIMEOUT", "interrupted": "INTERRUPTED"}.get(status, "")
    error, exit_code = payload.get("error"), payload.get("exit_code")
    nonzero_exit = type(exit_code) is int and exit_code != 0
    if not label and (error or payload.get("success") is False or nonzero_exit):
        label = "FAILED"
    errors = payload.get("tool_errors")
    inner = None
    if isinstance(errors, list):
        inner = next((entry for entry in errors if isinstance(entry, dict) and entry.get("error")), None)
    notes = "; ".join(filter(None, (label, "inner tool failed" if inner else "", _kernel_note(payload, status))))
    if not notes:
        return ""
    reason = error
    if not reason and inner:
        reason = f"{_cc()._str_arg(inner, 'tool', 'tool')}: {inner['error']}"
    if not reason and nonzero_exit:
        reason = f"exit code {exit_code}"
    if isinstance(reason, str) and reason.lstrip().startswith("Traceback (most recent call last):"):
        reason = reason.rstrip().splitlines()[-1]
    return _cc()._failure_suffix(reason, notes)


def execute_code_outcome(content: str, args: dict) -> tuple[str | None, str]:
    """Keep refusals distinct from execution failures on both compaction paths."""
    payload = _code_result_payload(content)
    if payload.get("approval_pending") is True:
        payload = {**payload, "status": "pending_approval"}
    status, error = payload.get("status"), payload.get("error")
    if status in ("blocked", "pending_approval") or (
        isinstance(error, str) and error.lstrip().startswith("BLOCKED")
    ):
        refused = _cc()._summarize_refused_tool_result("execute_code", args, json.dumps(payload))
        if refused is not None:
            return refused, ""
    return None, _code_result_suffix(payload)


_REFUSAL_STUB = re.compile(
    r"(?s)^\[[\w.-]+\](?: `.{0,60}`)? (BLOCKED, not run|awaiting the user's approval, not run)"
    r"(; the user did NOT consent, do not retry or reach the same outcome another way)?"
    r"(?=$| — full result: | — the full output was demoted unread;)"
)


def _cell_prefix(args: dict) -> str:
    cc = _cc()
    code = cc._redact_compaction_text(cc._str_arg(args, "code"))
    preview = code[:60].replace("\n", " ") + ("..." if len(code) > 60 else "")
    return f"[execute_code] `{preview}` ("


def _fallback_outcomes(item: str, args: str) -> list[str]:
    """Read only the generated status fields, never code, error previews or archive paths."""
    if item.startswith(("[execute_code output demoted ", "[tool output demoted ")):
        item = item.partition("] ")[2]
    if item.startswith("[execute_code] `") and " lines output)" in item:
        # Match the actual call's prefix before whitespace folding. Neither code nor
        # exception text is a reliable delimiter for the generated status field.
        try:
            prefix = _cell_prefix(_cc()._json_dict(args))
        except RecursionError:
            return []
        if item.startswith(prefix) and (header := re.match(r"\d+ lines output\)", item[len(prefix):])):
            item = item[len(prefix) + header.end():].lstrip()
    refusal = _REFUSAL_STUB.match(item)
    if refusal:
        return ["denied" if refusal[2] else refusal[1]]
    labels = item.partition(":")[0].partition(" — ")[0].split("; ")
    return [label for label in labels if label in ("kernel state lost", "kernel state reset", "kernel ended")]


def fallback_actions(assistant: list[str], tools: list[tuple[str, list[str]]]) -> list[str]:
    """Reserve one slot per distinct outcome before repeated events consume the cap."""
    limit = 12
    # Preserve the original action order and repeated calls when everything fits.
    if len(assistant) + len(tools) <= limit:
        actions = assistant + [item for item, _ in tools]
        return [f"{i}. {item}" for i, item in enumerate(actions, 1)]

    representatives: dict[str, str] = {}
    priority, ordinary = [], []
    for item, outcomes in tools:
        for outcome in outcomes:
            representatives.setdefault(outcome, item)
        (priority if outcomes else ordinary).append(item)
    ranked = list(dict.fromkeys([*representatives.values(), *priority]))
    return [f"{i}. {item}" for i, item in enumerate((ranked + assistant + ordinary)[:limit], 1)]


def execute_code_stub(args: dict, content: str, line_count: int) -> str:
    """Keep the execution outcome when deterministic compaction drops the output."""
    cc = _cc()
    limit = cc._PRUNE_MIN_CHARS - 1
    # A second prune can receive an unread excerpt, or fallback can receive a lean stub.
    if content.startswith("[execute_code] ") and "\n--- begin excerpt ---\n" in content:
        # Both the code preview and the excerpt can quote the demotion marker.
        header = content.partition("\n--- begin excerpt ---\n")[0]
        content = header.rsplit(" — the full output was demoted unread;", 1)[0]
    if "\n" not in content and content.startswith(("[execute_code output demoted ", "[tool output demoted ")) and cc.is_demoted_stub(content):
        return content
    if content.startswith("[execute_code] ") and "\n" not in content:
        if len(content) <= limit or has_archive_pointer(content):
            return content

    refused, outcome = execute_code_outcome(content, args)
    if refused:
        return refused
    stub = f"{_cell_prefix(args)}{line_count} lines output)"
    return (stub + outcome)[:limit]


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
    except (ValueError, TypeError):
        return content
    if not isinstance(parsed, dict):
        return content
    parts = [parsed[key] for key in ("output", "stdout", "result", "text") if isinstance(parsed.get(key), str)]
    return "\n".join(parts) if parts else content


def unread_excerpt_stub(tool_name: str, tool_args: str, content: str) -> str:
    """Stub for an unread tool result that must still give way (it alone exceeds the tail's hard share).

    A one-line summary leaves the model unable to tell what it lost, so it re-runs the call — side effects
    included — or answers blind. Keep the beginning and the end of the output and say how to page the rest,
    the same way the compaction stub points at session history (#137105)."""
    summary = _cc()._summarize_tool_result(tool_name, tool_args, content)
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


def fallback_tool_action(
    tool_name: str, tool_args: str, msg: dict[str, Any], text: str,
) -> tuple[str, list[str]]:
    """Classify a tool result before whitespace folding and elision can hide its verdict."""
    cc = _cc()
    content = msg.get("content")
    if tool_name == "execute_code" and isinstance(content, str):
        # The cell formatter also handles unread excerpts and keeps existing archive pointers.
        stub = cc._summarize_tool_result(tool_name, tool_args, cc._redact_compaction_text(content))
    elif isinstance(content, str) and (
        is_unread_excerpt(msg) or (content.startswith("[") and has_archive_pointer(content))
    ):
        # A blocked multiline command can put its verdict after a newline.
        stub = content.partition(_UNREAD_NOTE_SEP)[0].rsplit(ARCHIVE_POINTER_SEP, 1)[0]
    elif isinstance(content, str) and content.startswith(f"[{tool_name}] ") and (refusal := _REFUSAL_STUB.match(content)):
        stub = refusal[0]
    else:
        # Parse the full envelope so terminal's executed=false survives long error messages.
        raw = cc._redact_compaction_text(content) if isinstance(content, str) else text
        stub = cc._summarize_tool_result(tool_name, tool_args, raw or "")
    return cc._compact_fallback_turn(stub), _fallback_outcomes(stub, tool_args)


class ProactivePruneMixin:
    """``ContextCompressor`` mixin: the deterministic, no-LLM tool-result prune and its commit."""

    # The host skips this prune for a session with no store row (batch runs): their originals live nowhere else.
    prune_needs_session_store = True

    def would_proactively_prune(self, current_tokens: int | None = None) -> bool:
        """Configured on AND above its trigger: the two state-free preconditions
        ``prune_tool_results_only`` checks first, published so the host can tell a withheld prune
        from a no-op. Not a prediction that a prune would commit (tail, runway and reclaim gate
        need the scan)."""
        return self.proactive_prune_tokens > 0 and (
            current_tokens is None or current_tokens >= self.proactive_prune_tokens
        )

    def prune_tool_results_only(
        self, messages: list[dict[str, Any]], current_tokens: int | None = None, *, cold_cache: bool = False,
        turn_start: int | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Deterministic, no-LLM tool-result prune: on an already-expired provider cache (``cold_cache``,
        on by default), else gated on ``proactive_prune_tokens`` (off by default).

        ``turn_start`` indexes the user row of the turn in progress: nothing from it on is shortened, and an
        index that names no user row skips the round. The protected tail never starts inside one assistant
        step's parallel results (its boundary moves back to the step); each older result is selected on its
        own. Every result that is shortened has its full original written to ``cache/pruned/`` first and its stub names the file; a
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
        session_db, session_id = getattr(self, "_session_db", None), getattr(self, "_session_id", "")
        if session_db and not (session_id and (self._store_interface() is not None
                                               or callable(getattr(session_db, "archive_and_compact", None)))):
            self._warn_reclamation_no_op("prune:store_cannot_persist", current_tokens)
            return messages, 0
        # The tail never starts inside one step's parallel results (a count-only tail split the step).
        # Only a boundary ON a tool row splits one; a group that ends right before it is already whole.
        boundary = len(messages) - self.protect_last_n
        if 0 < boundary < len(messages) and messages[boundary].get("role") == "tool":
            boundary = self._align_boundary_backward(messages, boundary)
        protect_tail = len(messages) - boundary
        pruned_msgs, pruned_count = self._prune_old_tool_results(
            messages, protect_tail_count=protect_tail, protect_tail_tokens=None, min_prune_chars=self.proactive_prune_min_result_chars,
        )
        kept = _keep_running_turn(messages, pruned_msgs, turn_start)
        if kept is None:
            self._warn_reclamation_no_op("prune:running_turn_unknown", current_tokens)
            return messages, 0
        pruned_msgs, restored = kept
        pruned_count -= restored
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
        # No information loss: every shortened result's original goes to disk first and its stub names the
        # file; a result whose write fails stays whole, so the gate is re-checked on what is left.
        from tools.results import archive_pruned_originals, discard_archives
        from agent.context_compressor_tail import with_pruned_row_skill_safety_rule
        pruned_msgs, archives, unarchived = archive_pruned_originals(messages, pruned_msgs, session_id)
        pruned_msgs = with_pruned_row_skill_safety_rule(messages, pruned_msgs)
        pruned_count -= unarchived
        after = sum(_estimate_msg_budget_tokens(m) for m in pruned_msgs)
        reclaimed = max(0, before - after)
        if not pruned_count or reclaimed < min_reclaim:
            discard_archives(archives)
            self._warn_reclamation_no_op("prune:archive_write_failed" if unarchived else "prune:reclaim_below_minimum", current_tokens, before=before)
            return messages, 0
        if cold_cache:  # Nothing to protect: keep the warm runway and credit the reclaim to the next warm gate.
            next_rearm_tokens, cold_credit = self._proactive_prune_rearm_tokens, self._proactive_prune_cold_credit + reclaimed
        else:  # Require a full trigger-sized regrowth before the next cache-breaking rewrite.
            next_rearm_tokens, cold_credit = after + max(reclaimed, self.proactive_prune_tokens, gate), 0
        if session_db and session_id:
            _cc_ = _cc()
            from persistence.core.errors import HeldRowRewritten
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
                    from agent.conversation_compression_archive import commit_compaction, coverage_for_commit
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
            # Shared post-commit stamp site with the in-place commit and micro-compaction sync.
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
        rewrite = getattr(session_db, "rewrite_pruned_rows", None)
        if (persistence is None and not callable(rewrite)) or len(messages) != len(pruned_msgs):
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
                assert callable(rewrite)
                return rewrite(session_id, changes, model_config_patch=model_config_patch)
            from agent.conversation_compression_archive import held_message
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
        cls, result: list[dict[str, Any]], idx: int, call_id_to_tool: dict[str, tuple[str, str]],
        min_prune_chars: int, protected_skills: Optional[set[str]] = None,
    ) -> bool:
        """Like ``_demote_tool_result_at`` but keeps a head/tail excerpt: the row is output the model has
        not read yet, so a one-line stub makes it answer blind or re-run the call (#137105). A row the
        excerpt cannot shrink (an image payload, a body barely past the excerpt size) takes the ordinary
        demotion instead: an unread round over the hard share must still give way."""
        cc = _cc()
        msg = result[idx]
        if is_unread_excerpt(msg):
            return False
        content = msg.get("content", "")
        tool_name, tool_args = call_id_to_tool.get(msg.get("tool_call_id", ""), ("unknown", ""))
        if (
            msg.get("role") == "tool" and cc._is_demotable_text(content, min_prune_chars)
            and not cc._is_protected_skill_row(tool_name, tool_args, protected_skills)
            and len(excerpt := unread_excerpt_stub(tool_name, tool_args, content)) < len(content)
        ):
            result[idx] = {**msg, "content": excerpt}
            mark_unread_excerpt(result[idx])
            return True
        return cls._demote_tool_result_at(result, idx, call_id_to_tool, min_prune_chars, protected_skills)

    def _pressure_demote_tail(
        self, result: list[dict[str, Any]], prune_boundary: int, protect_tail_tokens: int,
        call_id_to_tool: dict[str, tuple[str, str]], min_prune_chars: int, spared: range,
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

        def _protected_region_tokens() -> int:
            return sum(cc._estimate_msg_budget_tokens(result[i]) for i in range(start, len(result)))

        demoted = 0

        def _shrink_at(i: int) -> None:
            nonlocal demoted
            if i in spared:
                return
            # An unread row keeps a head/tail excerpt: a one-line stub for output the model never saw
            # invites the same blind answer or re-run this PR exists to stop (#137105, kvnloo on #156097).
            demote = self._demote_unread_at if i in pending_round else self._demote_tool_result_at
            demoted += demote(result, i, call_id_to_tool, min_prune_chars)

        if demote_end <= prune_boundary or _protected_region_tokens() <= soft_ceiling:
            return 0
        for i in range(start, demote_end):
            _shrink_at(i)
            if _protected_region_tokens() <= soft_ceiling:
                break
        # If the recent floor is still dominated by huge tool bodies, demote all but the newest.
        if _protected_region_tokens() > soft_ceiling:
            last_tool_idx = next((i for i in range(len(result) - 1, -1, -1) if result[i].get("role") == "tool"), None)
            for i in (i for i in range(start, len(result)) if i != last_tool_idx):
                _shrink_at(i)
            # Last resort, unless it is the spared pending round: the newest body may exceed the soft budget
            # alone (one 200KB read) and must still give way. An unread row keeps a head/tail excerpt so the
            # model can page it; any other row takes the plain one-line stub (#137105).
            if (
                last_tool_idx is not None and last_tool_idx not in spared and last_tool_idx >= prune_boundary
                and _protected_region_tokens() > soft_ceiling
            ):
                _shrink_at(last_tool_idx)
        if demoted and not self.quiet_mode:
            logger.info(
                "Pre-compression pressure demotion: reclaimed protected-tail tool output (%d change(s); "
                "protected region now ~%s tokens, soft ceiling %s)",
                demoted, f"{_protected_region_tokens():,}", f"{soft_ceiling:,}",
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
            getattr(self, "context_length", 0) or 0, getattr(self, "max_tokens", None))
        hard_share = int(input_window * cc.TAIL_MAX_CONTEXT_FRACTION)
        return pending if sum(cc._estimate_msg_budget_tokens(messages[i]) for i in pending) <= hard_share else range(0)
