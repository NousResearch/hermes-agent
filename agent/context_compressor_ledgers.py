"""LLM-free ledgers appended to lean compaction summaries: the anchor index and the commands run.

The anchor index keeps exact identifiers (SHAs, ids, error strings) the summary model could
paraphrase away. The commands ledger exists because the summary model also paraphrases shell
work ("ran the tests, some failed"): after compaction the agent cannot tell which exact command
it ran or how it ended, and re-runs it to find out. The ledger lists each terminal command
verbatim with the outcome its own result recorded, so the continuation reads the evidence.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

COMMANDS_HEADING = "## Commands Run (mechanically extracted, exact)"
_MAX_COMMANDS = 20
_MAX_COMMAND_CHARS = 200
_MAX_LAST_LINE_CHARS = 120
_BUDGET_CHARS = 5_000
_JSON_EXIT = re.compile(r'"exit_code"\s*:\s*(-?\d+)')
# An already-pruned result keeps only ``context_compressor_prune.terminal_stub``'s line.
_STUB_EXIT = re.compile(r"-> exit (-?\d+)")
_STUB_LAST = re.compile(r"\| last: (.+)$")
# A row this module wrote into the previous summary: ``- <command> -> <outcome>[ (ran xN)]``.
_ROW = re.compile(r"^- (`.*`(?: \(in [^)]*\))?) -> (.*?)(?: \(ran x(\d+)\))?$")


def _one_line(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _parse_args(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _outcome(args: dict, content: Any) -> str:
    """How the call ended, read only from its own result (``?`` when the result does not say)."""
    text = content if isinstance(content, str) else ""
    if text.lstrip().startswith("BLOCKED"):
        return "blocked, did not run"
    try:
        payload = json.loads(text) if text.lstrip().startswith("{") else {}
    except ValueError:
        payload = {}
    payload = payload if isinstance(payload, dict) else {}
    error = payload.get("error")
    if payload.get("status") in ("blocked", "pending_approval") or (isinstance(error, str) and error.startswith("BLOCKED")):
        return "blocked, did not run"
    if args.get("background") and payload.get("session_id"):
        return f"started in background (session {payload['session_id']})"
    match = _JSON_EXIT.search(text) or _STUB_EXIT.search(text)
    if not match:
        return "outcome not recorded"
    outcome = f"exit {match.group(1)}"
    if match.group(1) != "0":
        output = payload.get("output")
        lines = output.splitlines() if isinstance(output, str) else []
        last = next((line.strip() for line in reversed(lines) if line.strip()), "")
        if not last and (stub_last := _STUB_LAST.search(text)):
            last = stub_last.group(1)
        if last:
            outcome += f" | last: {_one_line(last, _MAX_LAST_LINE_CHARS)}"
    return outcome


def _section_span(text: str) -> tuple[int, int] | None:
    start = text.find(COMMANDS_HEADING)
    if start < 0:
        return None
    end = text.find("\n## ", start + len(COMMANDS_HEADING))
    return start, end if end >= 0 else len(text)


def _previous_rows(previous_summary: str) -> dict[str, tuple[str, int]]:
    """The ledger the previous compaction wrote, so commands compacted earlier stay listed."""
    span = _section_span(previous_summary or "")
    rows: dict[str, tuple[str, int]] = {}
    for raw in previous_summary[span[0]:span[1]].splitlines() if span else ():
        if match := _ROW.match(raw.strip()):
            rows[match.group(1)] = (match.group(2), int(match.group(3) or 1))
    return rows


def _region_rows(turns: list[dict[str, Any]], ledger: dict[str, tuple[str, int]]) -> None:
    calls: dict[str, dict] = {}
    for msg in turns:
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") if isinstance(tc, dict) else getattr(tc, "function", None)
            name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", None)
            if name != "terminal":
                continue
            raw = fn.get("arguments") if isinstance(fn, dict) else getattr(fn, "arguments", None)
            call_id = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
            calls[str(call_id or "")] = _parse_args(raw)
    # Insertion order of ``ledger`` tracks each command's LATEST run, so a rerun moves to the end.
    for msg in turns:
        if msg.get("role") != "tool" or (args := calls.get(str(msg.get("tool_call_id") or ""))) is None:
            continue
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            continue
        line = f"`{_one_line(command, _MAX_COMMAND_CHARS)}`"
        if isinstance(workdir := args.get("workdir"), str) and workdir.strip():
            line += f" (in {_one_line(workdir, 120)})"
        runs = ledger.pop(line, ("", 0))[1] + 1
        ledger[line] = (_outcome(args, msg.get("content")), runs)


def with_commands_section(
    summary: str, turns: list[dict[str, Any]], previous_summary: str, redact: Callable[[str], str],
) -> str:
    """``summary`` with its commands ledger rebuilt: the previous compaction's rows, then this region's.

    Whatever the summary model wrote under the heading is dropped first: it copies the previous
    section forward and paraphrases it, and the ledger must stay the mechanical record.
    """
    if span := _section_span(summary):
        summary = (summary[:span[0]].rstrip() + "\n\n" + summary[span[1]:].lstrip("\n")).strip()
    ledger = _previous_rows(previous_summary)
    _region_rows(turns, ledger)
    if not ledger:
        return summary
    rows: list[str] = []
    used = 0
    for line, (outcome, runs) in reversed(list(ledger.items())[-_MAX_COMMANDS:]):
        row = f"- {line} -> {outcome}" + (f" (ran x{runs})" if runs > 1 else "")
        if used + len(row) > _BUDGET_CHARS:
            break
        rows.append(row)
        used += len(row)
    return summary + redact(
        "\n\n" + COMMANDS_HEADING + "\n"
        + "\n".join(reversed(rows))
        + "\n(Each command as it was run, oldest first, with the outcome its last run recorded. "
        "Use these results as evidence; run a command again only when something it depends on has changed.)"
    )


# Anchor ledger: mechanically harvested exact identifiers, no LLM, so needle facts
# (SHAs, ids, error strings) cannot be paraphrased away; also a session_search map.
_LEAN_ANCHOR_HEADING = "## Anchor Index (mechanically extracted, exact)"
_LEAN_ANCHOR_BUDGET_CHARS = 7_000
_ANCHOR_PATTERNS: list[tuple[str, re.Pattern[str], int]] = [
    ("PRs/issues", re.compile(r"#\d{3,6}\b"), 120),
    ("commits", re.compile(r"\b[0-9a-f]{9,40}\b"), 40),
    ("branches", re.compile(r"\b(?:fix|feat|docs|refactor|chore|salvage|ent)/[A-Za-z0-9._/-]{3,60}"), 40),
    ("files", re.compile(r"\b[\w./-]+/[\w.-]+\.(?:py|ts|tsx|js|rs|md|yaml|yml|json|toml|sh)\b"), 80),
    ("errors", re.compile(r"\b(?:[A-Z][a-zA-Z]*Error|Exception|ENOSPC|EACCES|SIGKILL|Traceback)\b[^\n]{0,90}"), 40),
    ("handles", re.compile(r"@[A-Za-z0-9-]{3,30}\b"), 40),
    ("urls", re.compile(r"https?://[^\s)\"']{10,110}"), 30),
]
_ANCHOR_NOISE = frozenset({
    "@teknium", "@teknium1",  # session owner, in every transcript
})


def _build_anchor_index(turns: list[dict[str, Any]]) -> str:
    """Regex-harvest exact identifiers from the compacted region (LLM-free); per-category caps, most-frequent first."""
    from agent.context_compressor import _typed_user_text

    contents = (_typed_user_text(m["content"]) if m.get("role") == "user" and isinstance(m.get("content"), str) else m.get("content") for m in turns)
    text = "\n".join(c for c in contents if isinstance(c, str) and c)
    if not text:
        return ""
    sections: list[str] = []
    used = 0
    for label, pattern, cap in _ANCHOR_PATTERNS:
        counts: dict[str, int] = {}
        last_seen: dict[str, int] = {}
        for n, m in enumerate(pattern.finditer(text)):
            val = m.group(0).strip().rstrip(".,;:")
            if val.lower() in _ANCHOR_NOISE:
                continue
            counts[val] = counts.get(val, 0) + 1
            last_seen[val] = n
        if not counts:
            continue
        ranked = sorted(counts, key=lambda v: (-counts[v], -last_seen[v]))[:cap]
        line = f"{label}: " + ", ".join(f"{v}(x{counts[v]})" if counts[v] > 1 else v for v in ranked)
        if used + len(line) > _LEAN_ANCHOR_BUDGET_CHARS:
            break
        sections.append(line)
        used += len(line)
    if not sections:
        return ""
    return (
        "\n\n" + _LEAN_ANCHOR_HEADING + "\n"
        + "\n".join(sections)
        + "\n(Exact identifiers from the compacted region — use these verbatim, "
        "and as session_search query anchors to recover their full context.)"
    )
