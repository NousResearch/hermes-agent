"""Check receipts: what a child actually ran and how it ended, read from its tool results, never from its summary.

A parent that only gets prose ("all tests pass") has to choose between trusting it and running the suite again; in a
32-run panel the re-run took 35% of every delegated task's wall time. The runtime already holds the facts (each
terminal call's command, exit code and output), so the result carries them and the parent can skip a check that
passed on the code as the child left it.

One rule decides ``passed``: exit 0 counts only for a command made of checks (optionally after ``cd`` steps) joined
by ``&&``. ``pytest | tail``, ``pytest || true``, ``pytest a; pytest b`` and anything else with more shell in it exit
0 whatever the suite did, so those runs are reported as unverified, never as passed. Whatever cannot be read or
proven is reported as unverified or stale.
"""
from __future__ import annotations

import json
import os
import re
from collections import deque
from typing import Any

from agent.subagents.redaction import redact_child_text
from agent.verification_evidence import _split_shell_segments, _strip_command_prefix

_EDIT_TOOLS = {"patch", "write_file"}
_OPAQUE_TOOLS = {"execute_code", "delegate_task"}  # can write files through calls this transcript never shows
_MAX_RUNS, _MAX_FILES, _MAX_PATH = 6, 12, 200
_RUNNERS = {"pytest", "py.test", "tox", "nox", "vitest", "jest", "mocha", "mypy", "pyright", "eslint", "ctest", "tsc"}
_SUBCOMMANDS = {  # runner -> the subcommands whose exit code is a verdict on the tree
    "cargo": {"test", "check", "clippy", "build"}, "go": {"test", "vet", "build"}, "ruff": {"check", "format"},
    "make": {"test", "check", "lint"}, "mvn": {"test", "verify"}, "gradle": {"test", "check"}, "gradlew": {"test", "check"},
    "dotnet": {"test", "build"}, "playwright": {"test"},
    **{pm: frozenset({"test", "lint", "typecheck", "check", "build"}) for pm in ("npm", "pnpm", "yarn", "bun")},
}
_LAUNCHERS = {"npx", "uvx", "bunx"}  # `npx vitest` runs vitest
_SHELLS = {"bash", "sh", "zsh"}  # `bash scripts/run_tests.sh` runs the script; `bash -c ...` is not read
_PACKAGE_MANAGERS = ("npm", "pnpm", "yarn", "bun")
_UV_RUN_FLAGS = {"--frozen", "--locked", "--no-sync", "--no-project", "--isolated", "--offline", "--active", "-q", "--quiet",
                 "--all-extras", "--dev", "--no-dev", "--"}
_INFO_ONLY = {"--version", "--help", "-h", "--collect-only", "--co", "--list", "--fixtures", "--markers", "--setup-only",
              "--setup-plan", "--listTests", "--print-config", "--showConfig", "--notest", "--no-run", "-l"}
# Exit 0 with one of these says nothing about the tree: the runner was told to ignore failures, skip, or rewrite files.
_UNPROVING = {"--exit-zero", "-i", "--ignore-errors", "--if-present", "--fix", "--unsafe-fixes", "--passWithNoTests",
              "--suppress-no-test-exit-code", "--watch", "--install-types"}
_OPTS_ENV = re.compile(r"(?:^|\s)\w*OPTS\w*=")  # PYTEST_ADDOPTS=--co and friends change what the runner does
_PYTHON = re.compile(r"^python[\d.]*$")
_VERDICT = re.compile(r"\d+ (passed|failed|errors?|skipped|deselected)\b|^OK\b|^Ran \d+ tests?|FAILED|All checks passed"
                      r"|Found \d+ errors?|test result:|\d+ problems?\b", re.MULTILINE)
# Downgrade only: a verdict line that reports failures overrides a clean exit status, never the other way round.
_BAD = re.compile(r"\b[1-9]\d* (failed|errors?|failing)\b|\bFAIL(ED)?\b|\b[Ee]rror\b|\bERROR\b|would be reformatted"
                  r"|Traceback \(most recent call last\)")
NOTE = ("Recorded by Hermes from the subagent's own tool results (not from its summary). A check marked passed and "
        "current already ran on the files as the subagent left them: rely on it instead of running it again. Run a "
        "check yourself only when it is missing, failed, unverified or stale, or after you or another subagent change files.")


def _json(content: Any) -> dict[str, Any] | None:
    """The result's leading JSON object, or None. Guard notes are appended after it, compaction replaces it with a
    stub, and multimodal results arrive as a list of parts: none of those may read as an empty, successful result."""
    if isinstance(content, list):
        content = next((p.get("text") for p in content if isinstance(p, dict) and isinstance(p.get("text"), str)), "")
    if isinstance(content, dict):
        return content
    if not isinstance(content, str):
        return None
    try:
        value, _end = json.JSONDecoder().raw_decode(content.lstrip())
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _is_check(tokens: list[str]) -> bool:
    """True when the segment's command (not an argument to grep, pip or cat) is a test, lint, type or build run."""
    tokens = _strip_command_prefix(tokens)
    if tokens[:2] == ["uv", "run"]:
        tokens = tokens[2:]
        while tokens and tokens[0] in _UV_RUN_FLAGS:
            tokens = tokens[1:]
        if tokens[:1] and tokens[0].startswith("-"):
            return False  # an option that takes a value (`--with pytest`): what follows is not known to be the command
    while tokens and (os.path.basename(tokens[0]) in _LAUNCHERS or (tokens[0] in _PACKAGE_MANAGERS and tokens[1:2] == ["exec"])):
        tokens = tokens[2 if tokens[1:2] == ["exec"] else 1:]
    if len(tokens) > 1 and tokens[0] in _SHELLS and not tokens[1].startswith("-"):
        tokens = tokens[1:]
    if not tokens or _INFO_ONLY.intersection(tokens):
        return False
    head, rest = os.path.basename(tokens[0]), tokens[1:]
    if _PYTHON.match(head):  # `python [-flags] -m pytest`: the module must be the first thing python is asked to run
        first = next((i for i, t in enumerate(rest) if not t.startswith("-") or t in ("-m", "-c")), len(rest))
        return rest[first:first + 2] in (["-m", "pytest"], ["-m", "unittest"])
    if head in _RUNNERS or head == "run_tests.sh" or tokens[0].endswith("scripts/check"):
        return True
    if head == "ruff" and "format" in rest and "--check" not in rest and "--diff" not in rest:
        return False  # rewrites files: an edit, not a verdict
    words = [t for t in rest if not t.startswith("-")]
    if head in _PACKAGE_MANAGERS and words[:1] == ["run"]:
        words = words[1:]
    return bool(words) and words[0].split(":")[0] in _SUBCOMMANDS.get(head, ())  # `npm run test:unit`


_FD_DUP = re.compile(r"\b2>&1\b|(?<=\s)2>&1(?=\s|$)")
_SHELL_SYNTAX = re.compile(r"[\n\r#;|<>`&]|\$\(")  # after `&&` and `2>&1` are taken out


def _own_status(raw: str, exit_code: int) -> tuple[bool, bool | None, str]:
    """``(is_check, passed, cd_target)`` for the command AS SENT. ``passed`` is None when the exit code is not
    provably the check's own.

    Exit 0 proves a pass for one shape only: checks, optionally after ``cd`` steps, joined by nothing but ``&&``.
    Any other shell syntax (a pipe, ``;``, a newline, ``||``, a comment, a redirect, a trap, a trailing command) can
    put some other command's status in the exit code, so it is never read more cleverly than that. A non-zero exit
    is a failure in every shape.
    """
    raw = raw.strip()
    segments = _split_shell_segments(raw)
    checks = [i for i, s in enumerate(segments) if _is_check(s.tokens)]
    if not checks:
        return False, None, ""
    where = next((s.tokens[1] for s in reversed(segments[:checks[0]]) if s.tokens[0] == "cd" and len(s.tokens) == 2), "")
    if exit_code != 0:
        return True, False, where
    plain = (not _SHELL_SYNTAX.search(_FD_DUP.sub("", raw).replace("&&", "")) and not _OPTS_ENV.search(raw)
             and all((i in checks and not _UNPROVING.intersection(s.tokens)) or s.tokens[0] == "cd"
                     for i, s in enumerate(segments)))
    return True, (True if plain else None), where


def _verdict_line(output: str) -> str:
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    hit = next((ln for ln in reversed(lines) if _VERDICT.search(ln)), lines[-1] if lines else "")
    return redact_child_text(hit.strip("= "), force=False)[:140]


_SETUP = re.compile(r"^(?:cd\s+\S+\s*(?:&&|;)\s*|[A-Za-z_][A-Za-z0-9_]*=[^\s'\x22]*\s+)+")  # the directory is shown separately


def _short(text: str, limit: int = 180) -> str:
    text = redact_child_text(text, force=False)  # before the cut: a token split in half is no longer recognisable
    return text if len(text) <= limit else text[:limit // 2 - 20] + " … " + text[-(limit // 2 + 15):]


def _run(raw: str, args: dict[str, Any], result: dict[str, Any] | None) -> dict[str, Any] | None:
    """One terminal call as a receipt row, or None when it was not a check or has no exit code yet."""
    exit_code = result.get("exit_code") if result is not None else None
    if result is not None and type(exit_code) is not int:
        return None
    is_check, passed, cd_target = _own_status(raw, exit_code or 0)
    command = " ".join(raw.split())
    if not is_check:
        return None
    if result is None:  # compacted or spilled: whatever it said is gone, so it proves nothing
        passed, line = None, "(result no longer readable)"
    else:
        line = _verdict_line(str(result.get("output") or ""))
        if passed is not False and _BAD.search(line):
            passed = False
    where = str(args.get("workdir") or cd_target)
    return {"command": _short(_SETUP.sub("", command) or command), "exit_code": exit_code, "passed": passed, "result": line,
            **({"cwd": _short(where, _MAX_PATH)} if where else {})}


_CD_STEPS = re.compile(r"^(?:cd\s+\S+\s*(?:&&|;)\s*)+")
_VIEW = re.compile(r"\s*2>&1|\s*\|\s*(?:tail|head)(?:\s+-\S+(?:\s+\d+)?)*\s*$")  # shows less of a run, is not another run
_SEARCHES = {"grep", "egrep", "fgrep", "rg", "ag"}
_PASS_WORD = re.compile(r"pass|success|\bok\b", re.IGNORECASE)
_WARNINGS_ONLY = re.compile(r"\b0 errors?\b.*\bwarnings?\b")
_GOOD = re.compile(r"\b[1-9]\d* passed\b|^OK\b|^ok\b|All checks passed|no issues found|\b0 errors?\b|test result: ok")
_NOTHING_RAN = re.compile(r"no tests? (?:ran|run|found|collected)|collected 0 items", re.IGNORECASE)
# A failure stated anywhere in an output. Narrower than ``_BAD``, which reads one verdict line: a passing suite prints
# test names, and "throws Error when empty" is one.
_REPORTS_FAILURE = re.compile(
    r"\b[1-9]\d* (?:\w+ )?(?:failed|failing|failures?|errors?)\b|\b(?:failures|errors)=[1-9]|# fail [1-9]|\bFAIL(?:ED|URE)?\b"
    r"|^\s*(?:E   |ERROR\b|error(?:\[\w+\])?:|not ok\b|make(?:\[\d+\])?: \*\*\*|npm (?:ERR!|error)|panic:)"
    r"|\berror TS\d+|: error:|would be reformatted|Traceback \(most recent call last\)", re.MULTILINE)
_CD_FAILED = re.compile(r"(?:^|\s)cd: ", re.MULTILINE)
_EXPANDED = re.compile(r"^~|[$`*?]|^-$")  # a folder only the shell can name


def _harmless_exit(raw: str, row: dict[str, Any], output: str) -> bool:
    """A non-zero exit that is no failed check: a linter that found only warnings, or a search without a hit next to
    the check. Looking for passes and finding none is not harmless."""
    if row["exit_code"] != 1 or _BAD.search(row["result"]) or _REPORTS_FAILURE.search(output):
        return False
    searches = [s.tokens for s in _split_shell_segments(raw) if s.tokens and os.path.basename(s.tokens[0]) in _SEARCHES]
    return bool(_WARNINGS_ONLY.search(row["result"])
                or searches and not any(_PASS_WORD.search(" ".join(tokens)) for tokens in searches))


class _FailedChecks:
    """The checks that ended badly and did not pass later, per command and folder. ``runs`` cannot say this: it keeps
    the newest rows, and a failure from before the last edit leaves it when any other check runs afterwards."""

    def __init__(self) -> None:
        self.shell = ""  # the folder the child's shell is in, as far as its results tell
        self.start = ""
        self.open: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {}

    def see(self, raw: str, args: dict[str, Any], result: dict[str, Any] | None, row: dict[str, Any] | None) -> None:
        workdir, output = str(args.get("workdir") or ""), str((result or {}).get("output") or "")
        reported = str((result or {}).get("cwd") or "")  # where the command ended, sent only when that is another folder
        segments = _split_shell_segments(raw.strip())
        target, steps = "", 0
        for segment in segments:
            if segment.tokens[0] != "cd" or len(segment.tokens) != 2:
                break
            target, steps = os.path.join(target, segment.tokens[1]), steps + 1
        moved_on = any(s.tokens[0] in ("cd", "pushd", "popd") for s in segments[steps:])
        base = os.path.normpath(os.path.join(self.shell, workdir)) if workdir else self.shell
        only_cd = bool(steps) and steps == len(segments) and (result or {}).get("exit_code") not in (0, None)
        stayed = not reported and not moved_on and (
            only_cd or bool(_CD_FAILED.search(output)) or bool(_EXPANDED.search(target)))
        if not target or stayed:
            folder = base
        elif reported and not moved_on:
            folder = reported
        else:
            folder = os.path.normpath(os.path.join(base, target)) if not _EXPANDED.search(target) else target
        if not workdir:  # a one-off workdir does not move the shell
            if os.path.isabs(target) and not reported and not stayed and not self.shell:
                self.start = folder  # the terminal reports a folder only when it changed: the child began here
            self.shell = reported or (self.shell if moved_on else folder)
        if row is not None:
            self._settle(" ".join(raw.split()), folder, result, row, output)

    def _settle(self, command: str, folder: str, result: dict[str, Any] | None, row: dict[str, Any], output: str) -> None:
        command = _CD_STEPS.sub("", command) or command
        key = (_VIEW.sub("", command), folder)
        if row["passed"] is False:
            if not _harmless_exit(command, row, output):
                self.open.pop(key, None)
                self.open[key] = (command, {"command": _short(command), "exit_code": row["exit_code"], "result": row["result"]})
            elif key in self.open and self.open[key][0] == command:
                del self.open[key]
            return
        earlier = self._same(key)
        if earlier is None or (not row["passed"] and (
                result is None or _REPORTS_FAILURE.search(output) or _NOTHING_RAN.search(output))):
            return
        # A view like ``| tail`` or a second command hides the exit status: then the output has to say it passed, or,
        # for the very same text, no longer say that it failed.
        if row["passed"] or _GOOD.search(row["result"]) or self.open[earlier][0] == command:
            del self.open[earlier]

    def _same(self, key: tuple[str, str]) -> tuple[str, str] | None:
        """*key* as it was opened: the folder the child began in has no name until a later command tells it."""
        command, folder = key
        names = {folder, ""} if folder == self.start else {folder}
        names |= {self.start} if not folder else set()
        return next((k for k in self.open if k[0] == command and k[1] in names), None)

    def rows(self) -> list[dict[str, Any]]:
        return [{**row, "cwd": _short(folder or self.start, _MAX_PATH)} if folder or self.start else row
                for (_command, folder), (_raw, row) in self.open.items()]


_UNANSWERED: Any = object()


def _paired(messages: list[Any]) -> list[dict[str, Any]]:
    """Each tool call with its result, in the order the results arrived: ``{"at", "name", "args", "result"}``.

    Calls wait in order under their durable uid and under their provider id (an id repeated inside one response
    shares both, and its results arrive in call order). A result row answers the oldest open call under its uid; a
    uid this transcript has never seen, or no uid, falls back to the provider id. A row whose uid is known but has
    no open call left is a replay and answers nothing. Results follow their own assistant row, so a new assistant
    row closes every call still open: a call left without a result keeps ``_UNANSWERED`` and can never take a later
    turn's result for a reused id.
    """
    from agent.message_metadata import TOOL_CALL_UID
    from session_rules.turns import TOOL_CALL_UIDS, ordered_tool_call_uids

    waiting: dict[tuple[str, str], deque[dict[str, Any]]] = {}
    seen_uids: set[str] = set()
    records: list[dict[str, Any]] = []

    def oldest_open(kind: str, key: Any) -> dict[str, Any] | None:
        queue = waiting.get((kind, key)) if isinstance(key, str) and key else None
        while queue and queue[0]["result"] is not _UNANSWERED:
            queue.popleft()
        return queue[0] if queue else None

    for index, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "assistant":
            waiting.clear()
            calls = [c for c in msg.get("tool_calls") or [] if isinstance(c, dict)]
            for call, uid in zip(calls, ordered_tool_call_uids(calls, msg.get(TOOL_CALL_UIDS))):
                if isinstance(uid, str) and uid:
                    seen_uids.add(uid)
                fn = call.get("function") if isinstance(call.get("function"), dict) else {}
                record = {"at": index, "name": str(fn.get("name") or ""), "args": _json(fn.get("arguments")) or {}, "result": _UNANSWERED}
                records.append(record)
                for kind, key in (("uid", uid), ("id", call.get("id"))):
                    if isinstance(key, str) and key:
                        waiting.setdefault((kind, key), deque()).append(record)
        elif msg.get("role") == "tool":
            uid = msg.get(TOOL_CALL_UID)
            record = oldest_open("uid", uid) if isinstance(uid, str) and uid in seen_uids else oldest_open("id", msg.get("tool_call_id"))
            if record is not None:
                record.update(at=index, result=_json(msg.get("content")))
    return sorted(records, key=lambda r: r["at"])


def _edited(record: dict[str, Any]) -> tuple[bool, list[str]]:
    """``(may_have_changed_files, paths)``. An edit with no result, or one that can no longer be read, may have landed."""
    result = record["result"]
    if result is _UNANSWERED or result is None:
        return True, []
    if result.get("error") or not result.get("success", True) or result.get("no_change"):
        return False, []
    paths = result.get("files_modified") or [record["args"].get("path")]
    return True, [p for p in paths if isinstance(p, str) and p] if isinstance(paths, list) else []


def build_receipts(messages: Any, since: int = 0) -> dict[str, Any] | None:
    """``{"runs": [...], "files_changed": [...], "note": ...}`` or None when the child ran no check and changed no file.
    ``failed`` lists every check that ended badly and did not pass later (``_FailedChecks``), also ones ``runs`` dropped.

    A run is ``current`` when no patch/write_file came after it: the tree it judged is the tree the child returned.
    execute_code and delegate_task count as edits too, since what they wrote is not in this transcript.
    Background and still-running commands have no exit code and are left out rather than guessed. A result that can
    no longer be read counts against trust: an unreadable or unanswered edit makes earlier runs stale, an unreadable
    check replaces that command's earlier verdict with "unverified".
    ``since`` is where this run's own messages start (``action='continue'`` replays the earlier run's history first):
    a check from before it judged files that the parent or a sibling may have changed in between.
    """
    if not isinstance(messages, list):
        return None
    runs: dict[str, tuple[int, dict[str, Any]]] = {}
    files: list[str] = []
    failed = _FailedChecks()
    last_edit = -1
    for record in _paired(messages):
        name, args, result = record["name"], record["args"], record["result"]
        if name in _OPAQUE_TOOLS:
            last_edit = record["at"]
        elif name in _EDIT_TOOLS:
            changed, paths = _edited(record)
            last_edit = record["at"] if changed else last_edit
            files += [path for path in paths if path not in files]
        elif name == "terminal" and result is not _UNANSWERED and not args.get("background"):
            raw = str(args.get("command") or "")
            row = _run(raw, args, result)
            failed.see(raw, args, result, row)
            if row:
                key = f"{args.get('workdir') or ''}\0{' '.join(raw.split())}"
                runs.pop(key, None)  # keep the latest run of a repeated command, in order
                runs[key] = (record["at"], row)
    if not runs and not files:
        return None
    every = [{**row, "current": at > last_edit and at >= since} for at, row in runs.values()]
    # Runs from before the last edit judged a tree that no longer exists: only the newest one is kept, and only when
    # nothing ran afterwards, so the parent sees that the final tree is unchecked.
    kept = [run for run in every if run["current"]][-_MAX_RUNS:] or every[-1:]
    out: dict[str, Any] = {"runs": kept, "files_changed": [f[-_MAX_PATH:] for f in files[:_MAX_FILES]]}
    if len(files) > 1 and all(os.path.isabs(f) for f in files):
        root = os.path.commonpath(files)
        if root not in ("", os.sep):
            out.update(root=root[-_MAX_PATH:], files_changed=[os.path.relpath(f, root)[-_MAX_PATH:] for f in files[:_MAX_FILES]])
    if len(files) > _MAX_FILES:
        out["files_changed_total"] = len(files)
    if kept:
        out["note"] = NOTE
    if still_failed := failed.rows():
        out["failed"] = still_failed
    return out


def mark_shared_workspace(results: Any) -> None:
    """Subagents reported together share the parent's workspace unless each got its own worktree. With two or
    more in one workspace, no check is known to have judged the files as all of them left them, so none stays
    current. Deliberately not "did a sibling edit?": a transcript cannot answer that (compaction, execute_code,
    a child that timed out). Never raises."""
    shared = [e for e in results if isinstance(e, dict) and not e.get("worktree")] if isinstance(results, list) else []
    if len(shared) < 2:
        return
    for entry in shared:
        checks = entry.get("checks")
        if not isinstance(checks, dict):
            continue
        checks["sibling_edits"] = True
        for run in checks.get("runs") if isinstance(checks.get("runs"), list) else []:
            if isinstance(run, dict):
                run["current"] = False


def receipt_lines(entry: dict[str, Any]) -> list[str]:
    """Notice lines for one child's receipts (the async path renders text; the joined path returns the dict)."""
    receipts = entry.get("checks")
    if not isinstance(receipts, dict):
        return []
    lines: list[str] = []
    runs = [r for r in receipts.get("runs") or [] if isinstance(r, dict)]
    if runs:
        lines.append("Checks it ran — " + NOTE)
        for run in runs:
            verdict = {True: "passed", False: "FAILED"}.get(run.get("passed"), "UNVERIFIED (its own exit status was not captured)")
            stale = "other subagents worked in the same workspace" if receipts.get("sibling_edits") else "files changed after it"
            state = verdict + (", current" if run.get("current") else f", STALE ({stale})")
            where = f" (in {run['cwd']})" if run.get("cwd") else ""
            lines.append(f"  [{state}] exit {run.get('exit_code')}: `{run.get('command')}`{where}" + (f" -> {run['result']}" if run.get("result") else ""))
    files = receipts.get("files_changed") or []
    if files:
        total = receipts.get("files_changed_total") or len(files)
        where = f" under {receipts['root']}" if receipts.get("root") else ""
        lines.append(f"Files it changed ({total}){where}: " + ", ".join(files) + (" …" if total > len(files) else ""))
    return lines