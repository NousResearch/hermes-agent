"""Small, language-neutral activity summaries for admitted Kanban runs.

Only time buckets, counters and bounded project basenames leave this module.
Never forward command lines, directories, file contents, diffs or session IDs.
"""

import json
import re
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import replace
from itertools import groupby

from persistence import STORE_FAILURES, SessionId
from persistence.conversation.messages import MessageRepository, TranscriptRead, TranscriptRow, TranscriptView
from persistence_assembly import open_persistence_reader, profile_scope, store_location

_LIMIT = 100
_WINDOW = TranscriptRead(view=TranscriptView.DISPLAY, latest=True, limit=_LIMIT, tool_preview_chars=32_768)
_PREVIEW = replace(_WINDOW, limit=16)
_TEST_COUNTS = {
    key: re.compile(rf"(?im)^[ \t]*(?:[#ℹ][ \t]*)?{key} +(\d{{1,8}})\b|\b(\d{{1,8}}) {key}ed\b")
    for key in ("pass", "fail")
}
_BUILT = re.compile(r"(?im)^[ \t]*(?:✓ )?built in \d|^build[ _-]exit:\s*0\b|^build successful\b")
_BUILD_FAILED = re.compile(r"(?im)^build[ _-]exit:\s*[1-9]|^build failed\b")
_ACTIVITY = {
    "read_file": "read", "search_files": "searched", "web_search": "searched",
    "web_extract": "researched", "browser_navigate": "researched", "browser_snapshot": "inspected",
    "vision_analyze": "inspected", "kanban_list": "reviewed",
    "skill_view": "reviewed",
}


# Results may carry absolute paths in several formats. Keep only common project
# artifacts, and reject credential-looking names even when the extension matches.
_ARTIFACT = re.compile(
    r"(?i)(?:Makefile|Dockerfile|[\w][\w.-]{0,62}\.(?:[cm]?[jt]sx?|vue|svelte|html?|css|scss|less|"
    r"pyi?|go|rs|rb|php|swift|m|mm|java|kt|cs|c|h|cpp|hpp|sh|sql|graphql|mdx?|rst|txt|toml|jsonc?|ya?ml|xml|"
    r"svg|png|jpe?g|webp|gif|glb|gltf))"
)
_PRIVATE = re.compile(r"(?i)secret|token|password|credential|private[-_]?key|api[-_]?key|auth\.json|\.env\b|[0-9a-f]{24}")
_PRIVATE_DIR = re.compile(r"(?i)(?:^|/)(?:\.\.|\.ssh|\.aws|\.gnupg|\.kube|\.config|secrets?|credentials?)/")
_FAILED_TEST = re.compile(r"(?im)^[ \t]*(?:FAIL|FAILED)[ \t]+([^\s:]+)")


def dashboard_preferences(config: dict) -> dict:
    dashboard = config.get("dashboard")
    kanban = dashboard.get("kanban") if isinstance(dashboard, dict) else None
    return kanban if isinstance(kanban, dict) else {}


def _basename(value: object) -> str | None:
    if not isinstance(value, str) or len(value) > 4096 or any(c in value for c in ("\n", "\r", "\0", "://")):
        return None
    path = value.replace("\\", "/")
    name = path.rsplit("/", 1)[-1]
    return name if _ARTIFACT.fullmatch(name) and not _PRIVATE.search(name) and not _PRIVATE_DIR.search(path) else None


def _object(value: object) -> dict:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return {}
    return value if isinstance(value, dict) else {}


def _checks(output: str, error: bool) -> Counter:
    # Result evidence only. A command containing "test" or "build" proves nothing.
    counts = Counter()
    for key, pattern in _TEST_COUNTS.items():
        matches = pattern.findall(output)
        if matches and (n := int("".join(matches[-1]))):
            counts[key + "ed"] = n
    if _BUILD_FAILED.search(output):
        counts["buildFailed"] = 1
    elif not error and _BUILT.search(output):
        counts["built"] = 1
    if error and not (counts["failed"] or counts["buildFailed"]):
        counts["errors"] = 1
    return counts


_GIT_STAT = re.compile(
    r"(?m)^ *(\d{1,7}) files? changed(?:, (\d{1,9}) insertions?\(\+\))?(?:, (\d{1,9}) deletions?\(-\))? *$"
)
_COMMIT = re.compile(r"(?m)^\[[^\]\n]+ [0-9a-f]{7,64}\] ")
_TS_ERROR = re.compile(r"(?m)^([^\n()]+\.[cm]?[jt]sx?)\((\d{1,7}),\d+\): error (TS\d{3,5}):")
_SEARCH_HIT = re.compile(r"(?m)^([^\s:]{1,512}):\d{1,9}:")


def _git(output: str, command: str) -> dict[str, int]:
    stats = _GIT_STAT.findall(output)
    if not stats:
        return {}
    if not re.search(r"\bgit (?:-C \S+ )?(?:diff|show|commit)\b", command):
        return {}
    files, added, removed = stats[-1]
    result = {"diffFiles": int(files), "added": int(added or 0), "removed": int(removed or 0)}
    if _COMMIT.search(output) and re.search(r"\bcommit\b", command):
        result["committed"] = 1
    return result


def _terminal(data: dict, output: str, call: dict, error: bool) -> dict[str, int]:
    command = _object(call.get("arguments")).get("command")
    command = command if isinstance(command, str) else ""
    code = data.get("exit_code")
    failed = error or code not in (0, "0", None)
    # Search output is source text, even when a snippet looks like a test report.
    if re.match(r"^\s*(?:rg|grep|git grep)\s", command):
        if code in (1, "1") and not error and not output.strip() and not re.search(r"[;&|\n]", command):
            return {"matches": 0}
        return {"errors": 1} if failed else {"searched": 1}
    # A test runner may pipe its report through grep. Ignore source hits,
    # but keep test and build summaries in the rest of the output.
    hits = re.search(r"[;&|\n][ \t]*(?:rg|grep|git grep)\s", command) and _SEARCH_HIT.search(output)
    if hits:
        output = "\n".join(line for line in output.splitlines() if not _SEARCH_HIT.match(line))
    checks = _checks(output, failed)
    if not failed:
        checks.update(_git(output, command))
    return {"searched": 1} if hits and not checks else checks


def _browser(name: str, result: object) -> dict[str, int]:
    # Only the result heading is evidence. Page snapshots and echoed JS can
    # contain arbitrary text, including fabricated error counts.
    if not isinstance(result, str) or not result.startswith("### Result\n"):
        return {}
    first = result.removeprefix("### Result\n").strip().partition("\n")[0]
    if name == "browser_console_messages":
        match = re.fullmatch(r"Total messages: \d+ \(Errors: (\d{1,8}), Warnings: (\d{1,8})\)", first)
        if match:
            errors, warnings = map(int, match.groups())
            return {"consoleErrors": errors, "consoleWarnings": warnings}
    if name == "browser_take_screenshot" and re.search(r"\[Screenshot of [^\]]+\]\(", first):
        return {"screenshots": 1}
    if name == "browser_find":
        if first.startswith("No matches found for "):
            return {"elements": 0}
        if match := re.match(r"Found (\d{1,8}) match(?:es)?\b", first):
            return {"elements": int(match[1])}
    return {}


def _team(name: str, data: dict) -> dict[str, int]:
    if name == "kanban_show":
        parents = data.get("unsatisfied_parents")
        return {"openParents": len(parents)} if isinstance(parents, list) and parents else {"reviewed": 1}
    if name == "delegate_task":
        if data.get("status") == "dispatched":
            count = data.get("count")
            return {"delegated": count} if type(count) is int and 0 < count < 10_000 else {}
        results = data.get("results")
        if isinstance(results, list):
            statuses = {"completed": "subtasksDone", "failed": "subtasksFailed", "error": "subtasksFailed"}
            return Counter(statuses[status] for item in results if isinstance(item, dict)
                           and isinstance(status := item.get("status"), str) and status in statuses)
    if data.get("ok") is True:
        if name == "kanban_complete":
            return {"cardDone": 1}
        if name == "kanban_comment":
            return {"commented": 1}
        if name == "kanban_block" and data.get("status") == "blocked":
            return {"blocked": 1}
    return {}


def _result(name: str, data: dict, output: str, call: dict) -> dict[str, int]:
    error = bool(data.get("error")) or any(data.get(k) is False for k in ("success", "verified", "ok"))
    if name in ("terminal", "process_manage"):
        return _terminal(data, output, call, error)
    if error or data.get("not_found") or output.startswith("### Error"):
        return {"errors": 1}
    if name.startswith("mcp__playwright__"):
        return _browser(name.removeprefix("mcp__playwright__"), data.get("result"))
    if name in ("kanban_show", "kanban_complete", "kanban_comment", "kanban_block", "delegate_task"):
        return _team(name, data)
    if name == "web_search" and isinstance(web := _object(data.get("data")).get("web"), list):
        return {"sources": len(web)}
    if name in ("write_file", "patch"):
        if data.get("no_change") or not (data.get("success") is True or data.get("verified") is True):
            return {}
        return {"changed": 1, "lintFailed": 1} if _object(data.get("lint")).get("status") == "error" else {"changed": 1}
    if name == "todo_list" and isinstance(summary := data.get("summary"), dict):
        done, total = summary.get("completed"), summary.get("total")
        if type(done) is int and type(total) is int and 0 <= done <= total <= 100_000 and total:
            return {"completed": done, "total": total}
    if name == "search_files" and type(hits := data.get("total_count")) is int and 0 <= hits < 100_000_000:
        return {"matches": hits, "atLeast": 1} if data.get("total_count_is_lower_bound") else {"matches": hits}
    return {_ACTIVITY[name]: 1} if name in _ACTIVITY else {}


def _names(values: object) -> list[str]:
    return [name for item in values if (name := _basename(item))] if isinstance(values, list) else []


def _artifacts(facts: dict, data: dict, call: dict, output: str) -> dict[str, list[str]]:
    if "failed" in facts:
        return {"failed": _names(_FAILED_TEST.findall(output))}
    if "searched" in facts:
        # Only a path:line: hit carries a filename. Snippets and command lines stay private.
        return {"matches": _names(_SEARCH_HIT.findall(output))}
    if "matches" in facts:
        if isinstance(data.get("matches"), list):
            return {"matches": _names([item.get("path") for item in data["matches"] if isinstance(item, dict)])}
        # In a dense result only the unindented headers are paths, never the snippets.
        if isinstance(dense := data.get("matches_text"), str):
            return {"matches": _names([line for line in dense.splitlines() if not line.startswith(" ")])}
    if "errors" in facts and (match := _TS_ERROR.search(output)) and (file := _basename(match[1])):
        return {"failed": [f"{file}:{match[2]} ({match[3]})"]}
    if not ("read" in facts or "changed" in facts or "errors" in facts):
        return {}
    args = _object(call.get("arguments"))
    path = data.get("resolved_path") or args.get("path") or args.get("file_path")
    if "changed" not in facts:
        return {"read" if "read" in facts else "failed": _names([path])}
    # Hermes also lists created/deleted paths in files_modified. Show each
    # basename only once, under the more informative action.
    created = _names(data.get("files_created"))
    deleted = _names(data.get("files_deleted"))
    modified = _names(data.get("files_modified") or [path])
    return {"created": created, "deleted": deleted,
            "changed": [item for item in modified if item not in created and item not in deleted]}


def _calls(row: TranscriptRow):
    if row.role == "assistant" and not row.compressed_summary and isinstance(row.tool_calls, (list, tuple)):
        for call in row.tool_calls:
            if isinstance(call, dict) and isinstance(call.get("id"), str):
                yield call["id"], _object(call.get("function"))


def _results(rows: Iterable[TranscriptRow], show_files: bool):
    calls = {}
    for row in rows:
        if row.role == "assistant":
            calls.update(_calls(row))
        # Ignore incomplete evidence and dates outside the JavaScript Date range.
        if row.role != "tool" or row.compressed_summary or row.content_truncated or not 0 < row.timestamp <= 8_640_000_000_000:
            continue
        call = calls.pop(row.tool_call_id, {})
        name = row.tool_name or call.get("name")
        if not isinstance(name, str):
            continue
        content = row.content
        if isinstance(content, str) and content.startswith("<untrusted_tool_result"):
            content = content.partition("\n\n")[2].partition("</untrusted_tool_result>")[0]
        data = _object(content)
        text = data.get("output", content if not data else "")
        output = text[-16_384:] if isinstance(text, str) else ""
        facts = _result(name, data, output, call)
        if facts:
            yield int(row.timestamp // 60) * 60, facts, _artifacts(facts, data, call, output) if show_files else {}


def summarize_minutes(rows: Iterable[TranscriptRow], *, show_files: bool = False) -> list[dict]:
    """Newest minute first. Assign work to its result time, even across a minute boundary."""
    minutes: dict[int, Counter] = defaultdict(Counter)
    files = defaultdict(dict)
    for at, facts, paths in _results(rows, show_files):
        # Repeated observations of one state are snapshots, not increments.
        for key, value in facts.items():
            if key in ("completed", "total", "consoleErrors", "consoleWarnings", "diffFiles", "added", "removed", "elements", "openParents"):
                minutes[at][key] = value
            else:
                minutes[at][key] += value
        for action, names in paths.items():
            if names:
                files[at][action] = list(dict.fromkeys(files[at].get(action, []) + names))[:5]
    return [{"at": at, "facts": minutes[at], **({"files": files[at]} if at in files else {})}
            for at in sorted(minutes, reverse=True)]


def _latest_minute(messages: MessageRepository, sid: SessionId) -> list[dict]:
    # Most cards have a complete minute in the first page. Backfill only
    # when the result or the beginning of its minute may be on the next page.
    page = messages.read_transcript_page(sid, _PREVIEW)
    latest = summarize_minutes(page.rows)[:1]
    if not page.next_cursor:
        return latest
    if latest and page.rows[0].timestamp < latest[0]["at"]:
        # A long tool call can begin on the previous page, even in an earlier minute.
        calls = {key for row in page.rows for key, _ in _calls(row)}
        if all(not r.tool_call_id or r.tool_call_id in calls for r in page.rows if r.timestamp >= latest[0]["at"]):
            return latest
    older = messages.read_transcript(sid, replace(_WINDOW, limit=_LIMIT - len(page.rows), before_cursor=page.next_cursor))
    return summarize_minutes(older + page.rows)[:1]


def _read_profile(profile: str, rows: Iterable[sqlite3.Row], board: str, result: dict,
                  *, detail: bool, show_files: bool) -> None:
    if not profile or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", profile):
        return
    scope = profile_scope(profile)
    if scope.name != profile:
        return
    # The receipt is a binding to check, never a path for the dashboard to open.
    location = str((store_location(scope) or scope.profile_dir).resolve())
    with open_persistence_reader(scope.profile_dir, patience_s=0.1, record_init_error=False) as store:
        for row in rows:
            marker = _object(row["payload"])
            request = "kanban:" + json.dumps([board, row["task_id"], row["id"]], separators=(",", ":"))
            sid = marker.get("session_id")
            if marker.get("db") != location or marker.get("request_id") != request or not isinstance(sid, str) or not sid:
                continue
            # A board can be shared across profiles. Verify its pointer against
            # the owner's independent admission before reading any messages.
            if not store.admissions.match(session_id=sid, request_id=request):
                continue
            session_id = SessionId(sid)
            session = store.sessions.get(session_id)
            if session and session.source == "kanban":
                if detail:
                    transcript = store.messages.read_transcript(session_id, _WINDOW)
                    result[row["id"]] = summarize_minutes(transcript, show_files=show_files)
                else:
                    result[row["id"]] = _latest_minute(store.messages, session_id)


def worker_minutes(conn: sqlite3.Connection, board: str, runs: list[int], *,
                   detail: bool = False, show_files: bool = False) -> dict[int, list[dict]]:
    """One board query and one read-only handle per worker profile, independent of board refresh."""
    placeholders = ",".join("?" for _ in runs)
    rows = conn.execute(f"""
        SELECT r.id, r.task_id, r.profile, e.payload
        FROM task_runs r JOIN tasks t ON t.id = r.task_id
        JOIN task_events e ON e.id = (
            SELECT MAX(id) FROM task_events
            WHERE task_id = r.task_id AND run_id = r.id AND kind = 'owner_admitted'
        )
        WHERE r.id IN ({placeholders}) AND (
            (t.status = 'running' AND t.current_run_id = r.id) OR
            (? AND t.status != 'running' AND r.id = (
                SELECT id FROM task_runs WHERE task_id = t.id ORDER BY started_at DESC, id DESC LIMIT 1
            ))
        ) ORDER BY r.profile
    """, [*runs, detail]).fetchall()
    result = {}
    for profile, group in groupby(rows, key=lambda row: row["profile"]):
        try:
            _read_profile(profile, group, board, result, detail=detail, show_files=show_files)
        except (OSError, ValueError, *STORE_FAILURES):
            # A missing, locked or offline profile must not take other workers down.
            continue
    return result
