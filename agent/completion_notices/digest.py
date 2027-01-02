"""The digest of a fan-out too large for its parent's context: what went wrong first, then one line per finished child.

Written by code from the result entries, never by a model. A report leaves the message only after its complete text is
in a file the message names; when one file cannot be written there is no digest and the delivery stays as it was."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from agent.completion_notices import rendering
from agent.completion_notices.rendering import _DONE, _frame_subagent_text, _process_accounting_lines
from agent.subagents.receipts import receipt_lines
from agent.subagents.results import spill_full_report, spilled_text

# An ordinary report runs to about this size (median 3,590 characters over 13,730 measured runs). While an even share
# of the parent's free context still holds one, per-report trimming serves the parent better than a digest.
READABLE_REPORT_CHARS = 4_000
ALWAYS_FITS_CHARS = 16_000  # a delivery this small is never worth condensing, however full the parent is
# (error text, child's own words) per level: the first level that fits the budget is used. Problems are never dropped.
_LEVELS = ((1_500, 240), (600, 120), (300, 0))
_GOAL_CHARS = 90
_STALE_PATHS = 20
# Ids, counts, times and paths with numbers in them, but not an HTTP status: 401 and 500 are different failures.
_VOLATILE = re.compile(r"(?<![\w-])(?![1-5]\d\d(?![\w-]))[\w-]*\d[\w-]*")
_DURATION = re.compile(r"\bin \d[\d.:msh ]*")
_WAITING = "waiting to resume by itself"
_CHECK_FAILED = "a check it ran failed and did not pass later"
# What the file of a report says in words or in the report itself; every other recorded field goes in as it is.
_SAID_ELSEWHERE = {"summary", "error", "checks", "task_index", "status", "summary_full_path", "summary_truncated"}


@dataclass
class Report:
    """One child as the digest reads it. ``number`` is its 1-based place in the call, ``scope`` names the call when
    one message joins several."""

    entry: dict[str, Any]
    number: int
    goal: str
    delegation_id: str = ""
    scope: str = ""
    path: str = ""
    complete_at: str = ""  # the whole output, when ``path`` could only take the part at hand

    @property
    def name(self) -> str:
        return f"Task {self.number}" + (f" of {self.scope}" if self.scope else "")

    @property
    def file(self) -> str:
        return self.path + (f" (start and end only; complete output: {self.complete_at})" if self.complete_at else "")

    @property
    def transcript(self) -> str:
        path = self.entry.get("live_transcript")
        return f" | transcript: {path}" if path else ""


@dataclass
class _Problem:
    """Children that went wrong in the same way, reported once."""

    label: str
    detail: str
    reports: list[Report] = field(default_factory=list)


def too_large(size: int, budget: Optional[int], children: int) -> bool:
    """True when *size* characters do not fit *budget* (None: unknown) and trimming every report to an even share
    would leave less than a readable one."""
    if budget is None or children < 2 or size <= ALWAYS_FITS_CHARS:
        return False
    return size > budget and budget // children < READABLE_REPORT_CHARS


# ── What went wrong ─────────────────────────────────────────────────────────
def _failed_checks(entry: dict[str, Any]) -> list[dict[str, Any]]:
    checks = entry.get("checks")
    failed = checks.get("failed") if isinstance(checks, dict) else None
    return [run for run in failed if isinstance(run, dict)] if isinstance(failed, list) else []


def _failed_check_detail(entry: dict[str, Any]) -> str:
    return "; ".join(f"`{run.get('command')}` in {run.get('cwd') or 'the folder it started in'} exited {run.get('exit_code')}"
                     + (f": {run['result']}" if run.get("result") else "") for run in _failed_checks(entry))


def _error(entry: dict[str, Any]) -> str:
    return str(entry.get("error") or "")


def _schema_detail(entry: dict[str, Any]) -> str:
    return "; ".join(" ".join(str(e).split()) for e in (entry.get("schema_errors") or [])[:10])


def _unfinished(*statuses: str) -> Callable[[dict[str, Any]], bool]:
    return lambda e: e.get("status") in statuses


# First match wins: (what the parent reads, test, detail). Everything here comes from facts the runtime recorded.
_PROBLEMS: tuple[tuple[str, Callable[[dict[str, Any]], bool], Callable[[dict[str, Any]], str]], ...] = (
    (_WAITING, _unfinished("waiting_to_resume"), _error),
    ("never started", lambda e: bool(e.get("not_started")), _error),
    ("stopped before it finished", _unfinished("interrupted", "cancelled"), _error),
    ("stopped making progress (timed out)", _unfinished("timeout", "stalled"), _error),
    ("outcome unknown", _unfinished("unknown"), _error),
    ("hit its step limit", rendering._is_truncated, _error),
    ("ended without an answer",
     lambda e: e.get("status") == "failed" and e.get("exit_reason") in ("completed", "incomplete"), _error),
    ("died", lambda e: e.get("status") not in _DONE, _error),
    ("ended before finishing", rendering._is_incomplete, _error),
    ("ended without an answer", lambda e: not str(e.get("summary") or "").strip(), _error),
    ("output does not match its schema", lambda e: e.get("schema_valid") is False, _schema_detail),
    (_CHECK_FAILED, lambda e: bool(_failed_checks(e)), _failed_check_detail),
)


def problem_of(entry: dict[str, Any]) -> Optional[tuple[str, str]]:
    """``(label, detail)`` for a child that did not cleanly finish, else None."""
    return next(((label, detail(entry)) for label, test, detail in _PROBLEMS if test(entry)), None)


def _same_error(text: str) -> str:
    """Error text with ids, counts and times taken out, so one outage reads as one error."""
    return _VOLATILE.sub("#", " ".join(text.lower().split()))[:400]


def _group_problems(reports: list[Report]) -> tuple[list[_Problem], list[Report]]:
    problems: dict[tuple[str, str], _Problem] = {}
    finished: list[Report] = []
    for report in reports:
        found = problem_of(report.entry)
        if found is None:
            finished.append(report)
            continue
        label, detail = found
        # Two test files that differ in a number are two failures; only the time a run took may differ.
        same = _DURATION.sub("", detail) if label == _CHECK_FAILED else _same_error(detail)
        problems.setdefault((label, same), _Problem(label, detail)).reports.append(report)
    return list(problems.values()), finished


# ── Text ────────────────────────────────────────────────────────────────────
def _one_line(text: Any, limit: int) -> str:
    line = " ".join(str(text or "").split())
    return line if len(line) <= limit else line[:limit].rstrip() + "…"


def _worktree_note(entry: dict[str, Any]) -> str:
    """Where an isolated child's work is when it is not in the parent's folder; "" when it left nothing behind."""
    tree = entry.get("worktree")
    if not isinstance(tree, dict):
        return ""
    if tree.get("pruned"):
        return f"work on branch {tree.get('branch')}, archived as {tree['archive']}" if tree.get("archive") else ""
    state = "; state unknown, inspect it" if tree.get("inspection_failed") else "; uncommitted changes" if tree.get("dirty") else ""
    return f"worktree {tree.get('path')}, branch {tree.get('branch')}{state}"


def _work_note(entry: dict[str, Any]) -> str:
    """Files, checks and own worktree of a child, in a few words; changed files without any check are flagged."""
    notes = [note for note in (*_check_notes(entry), _worktree_note(entry)) if note]
    return f" [{', '.join(notes)}]" if notes else ""


def _check_notes(entry: dict[str, Any]) -> list[str]:
    checks = entry.get("checks")
    if not isinstance(checks, dict):
        return []
    files = checks.get("files_changed_total") or len(checks.get("files_changed") or [])
    runs = [r for r in checks.get("runs") or [] if isinstance(r, dict)]
    passed = sum(r.get("passed") is True for r in runs)
    notes = [f"{files} file(s) changed"] if files else []
    if failed := len(_failed_checks(entry)):
        notes.append(f"{failed} check(s) failed, {passed} passed")
    elif runs:
        notes.append(f"{passed} of {len(runs)} check(s) passed")
    elif files:
        notes.append("⚠ no check recorded")
    # In a shared workspace every run is stale for one reason, which ``_notes`` says once for all of them.
    stale = 0 if checks.get("sibling_edits") else sum(r.get("passed") is True and r.get("current") is False for r in runs)
    return [*notes, *([f"{stale} passed check(s) STALE: files changed after"] if stale else [])]


def _resume_line(entry: dict[str, Any]) -> list[str]:
    auto = entry.get("auto_resume")
    if not isinstance(auto, dict):
        return []
    from agent.subagents.auto_resume import waiting_text
    return [f"    {waiting_text(auto)}; stop id: {entry.get('subagent_id')}"]


def _problem_lines(problem: _Problem, error_chars: int, said_chars: int) -> list[str]:
    reports, first = problem.reports, problem.reports[0].entry
    same = f", {len(reports)} times with the same error" if len(reports) > 1 and problem.detail else (
        f", {len(reports)} children" if len(reports) > 1 else "")
    lines = ["", f"✗ {problem.label}{same}"]
    if problem.detail:
        cut = len(problem.detail) > error_chars
        lines.append(f"  Error: {problem.detail[:error_chars]}"
                     + (f"… (complete in the {'file' if reports[0].path else 'transcript'} below)" if cut else ""))
    if problem.label == _WAITING:
        lines.append("  Do not dispatch these again: each result, or one failure if it gives up, arrives here. To cancel one, "
                     "call delegate_task(action='stop') with its stop id; the group or delegation id cancels all.")
    elif first.get("status") not in _DONE:
        lines += [f"  {line}" for line in rendering._auto_resume_lines(first) or rendering._failure_recovery_lines(first)]
    said = []
    for r in reports:
        lines.append(f"  - {r.name}: {_one_line(r.goal, _GOAL_CHARS)}{_work_note(r.entry)}"
                     + (f" | full: {r.file}" if r.path else "") + r.transcript)
        lines += _resume_line(r.entry)
        if problem.label != _CHECK_FAILED and (checks := _failed_check_detail(r.entry)):
            lines.append(f"    failed check: {_one_line(checks, error_chars)}")
        words = _one_line(_own_output(r.entry), said_chars * 2) if said_chars else ""
        if words:
            said.append(f"{r.name} last said: {words}")
    return lines + ([_frame_subagent_text("\n".join(said))] if said else [])


def _finished_lines(finished: list[Report], said_chars: int) -> list[str]:
    if not finished:
        return []
    rows = []
    for r in finished:
        seconds = r.entry.get("duration_seconds")
        said = f" — {_one_line(r.entry.get('summary'), said_chars)}" if said_chars else ""
        rows.append(f"✓ {r.name}" + (f" ({seconds}s)" if seconds is not None else "")
                    + f": {_one_line(r.goal, _GOAL_CHARS)}{_work_note(r.entry)}{said} | full report: {r.file}")
    return ["", f"FINISHED ({len(finished)}): the start of each report. Read the file before you rely on one.",
            _frame_subagent_text("\n".join(rows))]


def _notes(reports: list[Report]) -> list[str]:
    """Facts that must not hide in a file: late steers (once per text) and processes the children left behind."""
    by_text: dict[str, list[str]] = {}
    for r in reports:
        for line in (*rendering._missed_steer_lines(r.entry), *_process_accounting_lines(r.entry)):
            by_text.setdefault(line, []).append(r.name)
    lines = [f"- {', '.join(names)}: {text}" for text, names in by_text.items()]
    if stale := sorted({str(path) for r in reports for path in r.entry.get("stale_paths") or ()}):
        more = f" (+{len(stale) - _STALE_PATHS} more; each child's file lists its own)" if len(stale) > _STALE_PATHS else ""
        lines.append("- Subagents changed files you had read. Read them again before you edit them: "
                     + ", ".join(stale[:_STALE_PATHS]) + more)
    if any(isinstance(c := r.entry.get("checks"), dict) and c.get("sibling_edits") and c.get("runs") for r in reports):
        lines.append("- Several children worked in one workspace, so no check is known to hold for the files as all of "
                     "them left them. Run the checks once yourself.")
    return ["", "ALSO", *lines] if lines else []


def _render(reports: list[Report], error_chars: int, said_chars: int) -> str:
    problems, finished = _group_problems(reports)
    counts: dict[str, int] = {}
    for p in problems:
        counts[p.label] = counts.get(p.label, 0) + len(p.reports)
    unchecked = sum("no check recorded" in _work_note(r.entry) for r in finished)
    lines = ["--- RESULT ---",
             f"{len(reports)} subagents reported. Together their reports do not fit your remaining context, so this is a "
             "digest made by Hermes; every complete report is in the file named beside it (read_file).",
             f"Finished: {len(finished)}" + (f" ({unchecked} changed files without running a check)" if unchecked else ""),
             *(f"{label[0].upper()}{label[1:]}: {n}" for label, n in counts.items())]
    if problems:
        lines += ["", f"NEEDS ATTENTION ({sum(counts.values())})"]
        for problem in problems:
            lines += _problem_lines(problem, error_chars, said_chars)
    return "\n".join([*lines, *_finished_lines(finished, said_chars), *_notes(reports)])


def _own_output(entry: dict[str, Any]) -> Any:
    """What the child itself wrote; "" when its text only repeats the error Hermes recorded."""
    summary, error = entry.get("summary") or "", _error(entry)
    return "" if error and error in summary else summary


def _record(entry: dict[str, Any]) -> str:
    """The end of a report's file: the child's checks in words, then every other field the delivery would have carried."""
    lines = ["", "", "--- RECORDED BY HERMES ---", f"Status: {entry.get('status')}", *receipt_lines(entry)]
    if _failed_checks(entry):
        lines.append(f"Failed and did not pass later: {_failed_check_detail(entry)}")
    for key, value in entry.items():
        if key in _SAID_ELSEWHERE or value in (None, [], {}):
            continue
        items = value if isinstance(value, list) else [value]
        lines += [f"{key}: {json.dumps(item, ensure_ascii=False, default=str)}" for item in items]
    return "\n".join(lines) + "\n"


def _save(report: Report) -> bool:
    """Put the child's complete text and its record in a file and name it on *report*. False only when that failed: a
    child that left nothing beyond a short error needs no file, the digest shows all of it."""
    entry = report.entry
    full, error = entry.get("summary_full_path"), _error(entry) or _schema_detail(entry)
    if not full and not _own_output(entry) and len(error) <= _LEVELS[-1][0] and not (
            entry.get("checks") or entry.get("worktree") or entry.get("stale_paths")):
        return True
    output = (spilled_text(full) if full else None) or entry.get("summary") or ""
    if full and output is entry.get("summary"):  # it lies where only the parent's tools reach it
        report.complete_at = full
    if full and not output:
        return False
    head = f"Status: {entry.get('status')}\n{error}\n\n--- OUTPUT ---\n" if error else ""
    path = spill_full_report(output, entry.get("task_index", 0), head=head, tail=_record(entry),
                             structured="schema_valid" in entry, name=f"report-{report.delegation_id}-task-{report.number}")
    report.path = path or ""
    return path is not None


def digest_text(reports: list[Report], budget: int) -> Optional[str]:
    """The digest of *reports*, as detailed as *budget* characters allow, or None when a complete report could not be
    saved (the caller then delivers what it would have delivered without a digest)."""
    if not all([_save(report) for report in reports]):
        return None
    text = ""
    for error_chars, said_chars in _LEVELS:
        text = _render(reports, error_chars, said_chars)
        if len(text) <= budget:
            break
    return text


def _reports(results: list[dict[str, Any]], goals: list[str], delegation_id: str, scope: str = "") -> list[Report]:
    out = []
    for entry in sorted(results, key=lambda e: e.get("task_index", 0)):
        i = entry.get("task_index", 0)
        out.append(Report(entry, i + 1, goals[i] if 0 <= i < len(goals) else str(entry.get("goal") or ""),
                          delegation_id, scope))
    return out


# ── The three ways a fan-out reaches its parent ─────────────────────────────
def attach_digest(evt: dict[str, Any]) -> None:
    """A background unit's completion event: ``evt["digest"]`` replaces its per-task blocks when they do not fit."""
    results, budget = evt.get("results") or [], evt.get("context_budget_chars")
    if budget is None or len(results) < 2 or not too_large(
            len(rendering.format_process_notification(evt) or ""), budget, len(results)):
        return
    text = digest_text(_reports(results, evt.get("goals") or [], str(evt.get("delegation_id") or "")), budget)
    if text is not None:
        evt["digest"] = text


def uncondensed(entry: dict[str, Any]) -> dict[str, Any]:
    """*entry* without what is recorded for the digest alone: ``checks.failed`` (its rows are in ``checks.runs``) and
    the stale paths a summary already ends with."""
    if entry.get("summary") and entry.get("stale_paths"):
        entry = {k: v for k, v in entry.items() if k != "stale_paths"}
    if not _failed_checks(entry):
        return entry
    return {**entry, "checks": {k: v for k, v in entry["checks"].items() if k != "failed"}}


def joined_result(combined: dict[str, Any], goals: list[str], budget: Optional[int], call_id: str) -> dict[str, Any]:
    """A joined call's tool result, condensed when it does not fit. ``results`` keeps one short row per task for the
    surfaces that read statuses from it."""
    results = combined.get("results") or []
    whole = {**combined, "results": [uncondensed(r) for r in results]} if results else combined
    if budget is None or not too_large(len(json.dumps(whole, ensure_ascii=False)), budget, len(results)):
        return whole
    text = digest_text(_reports(results, goals, call_id), budget)
    if text is None:
        return whole
    rows = [{k: r[k] for k in ("task_index", "status", "duration_seconds", "subagent_id") if k in r} for r in results]
    kept = {k: v for k, v in combined.items() if k not in ("results", "process_notes", "live_transcripts")}
    return {"digest": text, **kept, "results": rows}


def _join_failure_notices(items: list[tuple[dict[str, Any], str]]) -> list[tuple[dict[str, Any], str]]:
    """A storm of early "one child failed" notices as one block, each distinct error once. Their complete results
    still arrive with the unit, so nothing is saved here."""
    notices = [(evt, text) for evt, text in items if evt.get("task_failure_notice")]
    if sum(len(text) for _evt, text in notices) <= ALWAYS_FITS_CHARS or any(
            evt.get("context_budget_chars") is None for evt, _text in notices):
        return items
    reports = [report for evt, _text in notices for report in _reports(
        evt["results"], evt.get("goals") or [], "", str(evt.get("delegation_id") or ""))]
    lines = [f"[ASYNC DELEGATION TASK FAILED — {len(reports)} tasks]",
             "Subagents you dispatched have failed while their siblings are still running. Each batch's results still "
             "arrive when its last sibling finishes; this is an early warning so you can re-dispatch or investigate now."]
    for problem in _group_problems(reports)[0]:
        lines += _problem_lines(problem, _LEVELS[1][0], 0)
    rest = [(evt, text) for evt, text in items if not evt.get("task_failure_notice")]
    return [(notices[0][0], "\n".join([*lines, *_notes(reports)])), *rest]


def joined_blocks(items: list[tuple[dict[str, Any], str]]) -> list[str]:
    """The blocks of ONE message that joins several finished units. Each fits alone; when the background-subagent ones
    do not fit together, one digest takes their place. Other notices keep their own block."""
    items = _join_failure_notices(items)
    units = [evt for evt, _text in items if evt.get("type") == "async_delegation" and evt.get("results")
             and not evt.get("task_failure_notice") and evt.get("context_budget_chars") is not None]
    texts = [text for _evt, text in items]
    if len(units) < 2:
        return texts
    size = sum(len(text) for evt, text in items if any(evt is unit for unit in units))
    budget = min(unit["context_budget_chars"] for unit in units)
    reports = [report for unit in units for report in _reports(
        unit["results"], unit.get("goals") or [], str(unit.get("delegation_id") or ""), str(unit.get("delegation_id") or ""))]
    if not too_large(size, budget, len(reports)) or (text := digest_text(reports, budget)) is None:
        return texts
    block = f"[ASYNC DELEGATION BATCH COMPLETE — {len(units)} background units]\n{text}"
    return [block, *(text for evt, text in items if not any(evt is unit for unit in units))]
