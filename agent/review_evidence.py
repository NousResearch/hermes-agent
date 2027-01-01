"""Cheap signs, read from the transcript alone, that a finished turn holds something worth learning.

A count of tool calls fires on long smooth work and misses the short chat where the user had to ask for a redo.
These signs read what was done, never what was said, so they work in every language and cost no model call."""

from __future__ import annotations

import json
import posixpath
import re
from collections.abc import Iterable, Mapping
from pathlib import PurePosixPath
from typing import Any, NamedTuple

from agent.redact_command_segments import _command_segments

_FILE_WRITERS = frozenset({"write_file", "patch"})
_RESULT_DECODER = json.JSONDecoder()
# What the Codex app-server calls the same things (agent/transports/codex_event_projector.py).
_CODEX_NAMES = {"exec_command": "terminal", "apply_patch": "patch"}
_CODEX_HERMES_TOOLS = "mcp.hermes-tools."
_CODEX_FAILED = ("apply_patch status=failed", "[error] ")
# The patch body OpenAI models send names its files in headers (tools/builtin/files/v4a.py).
_PATCH_HEADER = re.compile(r"^\*\*\*\s*(Update|Add|Delete)\s+File:\s*(.+)$", re.MULTILINE)
_CODE_ARGS = {"terminal": "command", "execute_code": "code"}
_RECOVERY_FAILURES = 2  # one failed call is routine; two before a success means the way had to be found
_NOT_WORK = frozenset({"skill_view", "skill_manage", "skills_list", "memory"})

# A line of shell or code that can write a file. Broad on purpose: only a file written again in a later turn counts.
_WRITES = re.compile(r"""(?<![<>=-])>{1,2}(?![=&>]|\s*/dev/null|\s*-?\d+(?:\.\d+)?(?![\w./-]))|['"][wa]b?['"]|(?<!stdout)(?<!stderr)\.write|write_|dump\(|\btee\b|\bsed\s+(?:-\w+\s+)*(?:-\w*i|--in-place)|\bcp\b|\bmv\b|\bto_(?:csv|excel|feather|html|json|latex|markdown|parquet|pickle|sql|string|xml|yaml)\(""")
_TOKEN = re.compile(r"""'[\w~./:\\ -]+'|"[\w~./:\\ -]+"|(?:[A-Za-z]:)?(?:\\ |[\w~./\\-])+""")
_CD = re.compile(r"^cd(?:\s|$)")
_COMPOUND = re.compile(r"[|;&\n]")
_SHELL_DIR = re.compile(r"""(?<![\\'])("\$\{?\w+\}?"|\$\{?\w+\}?)(?=/)""")
_FILE_NAME = re.compile(r"[\w-][\w. -]*\.[A-Za-z]\w{0,5}")
_CODE_CHARS = 20_000  # per call: enough for any hand-written script, bounded for generated ones

# How Hermes opens each step of a /goal run (hermes_cli/goals/manager.py): a user row nobody typed.
_GOAL_STEP = "[Continuing toward your standing goal"
# How a refused request quotes the user's own words (tools/cronjob_consent.py).
_DENIED_BECAUSE = "Reason given by the user"
# More than this is not worth a separate question: the review reads it anyway.
_QUESTION_MESSAGES, _QUESTION_CHARS = 20, 1500


def user_wrote(message: Mapping[str, Any]) -> bool:
    """A real user message that a person sent, not a step of a ``/goal`` run."""
    from agent.compaction.row_kinds import _message_text, is_real_user_message

    return is_real_user_message(message) and _GOAL_STEP not in _message_text(message)[:200]  # may follow a timestamp


def user_lines(messages: list[dict[str, Any]]) -> str:
    """What the person wrote in this chat, one ``- `` entry per message, for the question before a review. Empty when
    that would not be all they said: a "no" about half of it would lose the other half, so the review runs instead."""
    from agent.compaction.row_kinds import _message_text, is_summary_carrier
    from session_rules.timestamps import strip_leading_timestamp_prefixes
    from session_rules.turns import extract_user_instruction_from_skill_message

    rows = [message for message in messages if user_wrote(message)]
    if len(rows) > _QUESTION_MESSAGES or any(
        is_summary_carrier(message)
        or any(name == "clarify" for _, name, _ in _calls(message))  # the user's answer is in the tool's result
        or (message.get("role") == "tool" and _DENIED_BECAUSE in str(message.get("content")))
        for message in messages
    ):
        return ""
    if any(isinstance(row.get("content"), list) and any(part.get("type") not in {"text", "input_text"} for part in row["content"]
                                                        if isinstance(part, dict)) for row in rows):
        return ""  # an image or a file
    # A /skill command carries the whole skill: only the words the user added to it count.
    texts = [extract_user_instruction_from_skill_message(strip_leading_timestamp_prefixes(_message_text(row))) for row in rows]
    if any(text and len(text) > _QUESTION_CHARS for text in texts):
        return ""
    return "\n".join(f"- {text}" for text in texts if text)


def _calls(message: Mapping[str, Any]) -> Iterable[tuple[str, str, Any]]:
    if message.get("role") != "assistant":
        return
    for call in message.get("tool_calls") or ():
        fn = call.get("function") or {}
        name = str(fn.get("name") or "").removeprefix(_CODEX_HERMES_TOOLS)
        yield str(call.get("id") or ""), _CODEX_NAMES.get(name, name), fn.get("arguments")


def _path(raw: str) -> str:
    # Tools can run on another host. Fold separators and "." but keep ".." across possible symlinks.
    path = raw.strip().replace("\\", "/")
    if path[1:3] == ":/":
        path = path[0].upper() + path[1:]
    return str(PurePosixPath(path)) if "./" in path or "//" in path else path


def _result_fields(content: Any) -> dict[str, Any]:
    if not isinstance(content, str) or not content.lstrip().startswith("{"):
        return {}
    try:
        result, _ = _RESULT_DECODER.raw_decode(content.lstrip())  # a note can follow the JSON
    except (ValueError, RecursionError):
        return {}
    return result


class _Write(NamedTuple):
    path: str
    raw: str
    reported: bool = False
    excluded: str = ""


def _file_writes(args: dict[str, Any], result: Any) -> Iterable[_Write]:
    """Prefer the file tool's reported destination and keep the spelling in the call."""
    changes = args.get("changes")  # Codex: one call, several files
    if isinstance(changes, list):
        paths = [change.get("path") for change in changes if isinstance(change, dict)]
    else:
        paths = [args["path"]] if args.get("path") else []
    # patch_tool reports deletes in header order and appends move endpoints after the other paths.
    if patch := args.get("patch"):
        paths.extend(None if action == "Delete" else path for action, path in _PATCH_HEADER.findall(str(patch)))
    fields = _result_fields(result)
    reported = fields.get("files_modified")
    if not isinstance(reported, list) or not reported:
        reported = [fields.get("resolved_path")]
    for i, path in enumerate(paths):
        if isinstance(path, str) and path.strip():
            raw = _path(path)
            target = reported[i] if i < len(reported) else None
            if isinstance(target, str) and target.strip():
                destination = _path(target)
                yield _Write(destination, raw, _rooted(destination))
            else:
                yield _Write(raw.removeprefix("~/"), raw)


def _rooted(path: str) -> bool:
    return path.startswith("/") or path[1:3] == ":/"


def _join(cwd: str, path: str) -> str:
    # Neither the agent's home directory nor its cwd is necessarily the tool's.
    if path.startswith("~/"):
        return path[2:]
    if not cwd or cwd == "." or _rooted(path):
        return path
    joined = posixpath.join(cwd, path).removeprefix("~/")
    return posixpath.normpath(joined) if path in (".", "..") or path.startswith("../") else joined


def _terminal_starts(messages: list[dict[str, Any]]) -> dict[int, str]:
    """Track the session directory in order. An explicit workdir lasts only for its own call."""
    starts: dict[int, str] = {}
    pending: dict[str, Any] = {}
    cwd = ""
    for i, message in enumerate(messages):
        if message.get("tool_calls"):
            for key, name, arguments in _calls(message):
                if cwd and name in _CODE_ARGS:
                    starts[i] = cwd
                if name == "terminal" and key:
                    pending[key] = arguments
        elif pending and message.get("role") == "tool":
            arguments = pending.pop(str(message.get("tool_call_id")), None)
            content = message.get("content")
            if not arguments or not isinstance(content, str) or '"cwd"' not in content:
                continue
            end = _result_fields(content).get("cwd")
            args = _result_fields(arguments)
            if isinstance(end, str) and end.strip() and not (args.get("workdir") or args.get("cwd")):
                cwd = _path(end)
    return starts


def _shell_parts(source: str, cwd: str, result: Any) -> Iterable[tuple[str, str, str]]:
    if not _COMPOUND.search(source):
        yield source, cwd, ""
        return

    # The splitter normally discards here-document bodies. Python executes those lines.
    if "<<" in source and "python" in source:
        parts = [part for line in source.splitlines() for part in _command_segments(line, lines=True)]
    else:
        parts = _command_segments(source, lines=True)
    changes = {i: part[2:].strip() for i, part in enumerate(parts) if _CD.match(part)}
    last_cd = max(changes, default=-1)
    # A reported change gives the final directory. Before the first cd we may know
    # only that the shell started somewhere else (tools/terminal_tool_result.py).
    reported = _result_fields(result).get("cwd") if changes else None
    final = _path(reported) if isinstance(reported, str) else ""
    excluded = final if not cwd else ""
    for i, part in enumerate(parts):
        if i not in changes:
            yield part, cwd, excluded
            continue
        excluded = ""
        if i == last_cd and final:
            cwd = final
        elif "(" in source or "||" in source:
            cwd = ""  # A subshell or a skipped cd need not affect the next write.
        else:
            target = changes[i].removeprefix("-- ").strip()
            if _TOKEN.fullmatch(target) and target != "-":
                folder = _path(target.strip("'\"").replace("\\ ", " "))
                cwd = _join(cwd, folder)
            else:
                cwd = ""


def _code_writes(name: str, args: dict[str, Any], start: str, result: Any) -> Iterable[_Write]:
    source = str(args.get(_CODE_ARGS[name]) or "")[:_CODE_CHARS]
    start = _path(str(args.get("workdir") or args.get("cwd") or start))
    # A script often sets a path before the write. A shell command can be followed by an unrelated read.
    parts = _shell_parts(source, start, result) if name == "terminal" else [(source, start, "")]
    for part, cwd, excluded in parts:
        if name == "terminal" and "$" in part:
            # Keep the path below an unknown variable, just as we do for an unknown home.
            part = _SHELL_DIR.sub(lambda m: "." if m[1].strip('"') in ("$PWD", "${PWD}") else "~", part)
        if not (write := _WRITES.search(part)):
            continue
        # In "cat a.md > b.md" the input is not a second write.
        offset = write.end() if name == "terminal" and write[0].startswith(">") else 0
        for match in _TOKEN.finditer(part, offset):
            token = _path(match.group().strip("'\"").replace("\\ ", " "))
            if part.startswith("(", match.end()) or not _FILE_NAME.fullmatch(token.rsplit("/", 1)[-1]):
                continue  # f.write(...) is not a file
            # "echo > x.md && cd api" excludes api/x.md. "echo > api/x.md && cd api" does not.
            skip = posixpath.join(excluded, token) if excluded and "/" not in token else ""
            yield _Write(_join(cwd, token), token, excluded=skip)


def _omits_filename(text: Any, filename: str) -> bool:
    # JSON can spell even an ordinary letter as a Unicode escape.
    return isinstance(text, str) and filename not in text and r"\u" not in text


def _writes(messages: list[dict[str, Any]], indices: range, starts: dict[int, str] | None,
            filename: str = "") -> Iterable[_Write]:
    """Yield writes newest first. A relative destination has no known root."""
    results: dict[str, Any] = {}
    for i in reversed(indices):
        message = messages[i]
        if message.get("role") == "tool" and (key := message.get("tool_call_id")):
            results[str(key)] = message.get("content")
            continue
        if not message.get("tool_calls"):
            continue
        for call_id, name, arguments in _calls(message):
            result = results.pop(call_id, "")
            if name in _FILE_WRITERS:
                if filename and _omits_filename(arguments, filename) and _omits_filename(result, filename):
                    continue
            elif starts is None or name not in _CODE_ARGS:
                continue
            try:
                args = json.loads(arguments)
            except (TypeError, ValueError, RecursionError):
                continue
            if not isinstance(args, dict):
                continue
            if name in _FILE_WRITERS:
                yield from _file_writes(args, result)
            elif starts is not None:
                yield from _code_writes(name, args, starts.get(i, ""), result)


def _matches_spelling(write: _Write, other: _Write) -> bool:
    """Can this spelling refer to the other destination? Match whole path components only."""
    if not _rooted(other.path) or other.path == write.excluded:
        return False
    if not _rooted(write.path):
        suffix = "/" + write.path
        return (
            write.path == other.raw
            or other.path.endswith(suffix)
            or (_rooted(other.raw) and other.raw.endswith(suffix))
        )
    if _rooted(write.raw):
        return write.raw == other.path
    # A relative link can name a different file from the one the tool reports.
    suffix = "/" + write.raw
    return write.reported and not write.path.endswith(suffix) and other.path.endswith(suffix)


def _redo(messages: list[dict[str, Any]], start: int, *, code: bool) -> bool:
    # Only index the last turn. A spelling can match an unresolved path (e.g. a shell write),
    # but two different destinations with the same relative spelling are independent.
    starts = _terminal_starts(messages) if code else None
    latest = list(_writes(messages, range(start, len(messages)), starts))
    if not latest or not user_wrote(messages[start]):  # A /goal step updating its file is progress, not a correction.
        return False
    paths = {w.path for w in latest}
    # A suffix can only pair a relative path with a rooted one. Two reported destinations
    # are definitive even if one file's name is the other's link.
    rooted = [w for w in latest if _rooted(w.path)]
    inferred = [w for w in latest if not w.reported]
    partial = [w for w in latest if not _rooted(w.path) or (w.reported and w.raw != w.path)]
    # A shared filename can rule out old calls before decoding them.
    spellings = paths | {w.raw for w in latest}
    names = {p.rpartition("/")[2] for p in spellings}
    filename = names.pop() if len(names) == 1 else ""
    if not filename.isprintable() or '"' in filename:
        filename = ""
    writes = _writes(messages, range(start), starts, filename)
    for earlier in writes:
        if earlier.path in paths:
            return True
        candidates = inferred if earlier.reported else partial if _rooted(earlier.path) else rooted
        for new in candidates:
            if _matches_spelling(earlier, new) or _matches_spelling(new, earlier):
                return True
    return False


def learnable_evidence(messages: list[dict[str, Any]], *, code_writes: bool = True) -> tuple[str, ...]:
    """The signs the LAST user turn of ``messages`` shows: ``redo`` (it wrote a file an earlier turn also
    wrote, so the first version was not what the user wanted), ``recovery`` (a tool failed repeatedly, then
    worked), ``skill_trouble`` (a call failed after a skill was loaded in this turn). ``code_writes`` also counts
    files written by shell or script: right for a short chat, too common to mean anything in a long one."""
    from agent.compaction.row_kinds import is_real_user_message
    from agent.display import _detect_tool_failure

    start = next((i for i in range(len(messages) - 1, -1, -1) if is_real_user_message(messages[i])), None)
    if start is None:
        return ()
    turn = messages[start:]
    found: set[str] = set()
    if _redo(messages, start, code=code_writes):
        found.add("redo")
    names: dict[str, str] = {}
    failures: dict[str, int] = {}
    skill_loaded = False
    for message in turn:
        for call_id, name, _ in _calls(message):
            names[call_id] = name
            skill_loaded = skill_loaded or name == "skill_view"
        name = names.get(str(message.get("tool_call_id") or ""), "") if message.get("role") == "tool" else ""
        if not name or name in _NOT_WORK:
            continue
        content = message.get("content")
        if _detect_tool_failure(name, content)[0] or (isinstance(content, str) and content.startswith(_CODEX_FAILED)):
            failures[name] = failures.get(name, 0) + 1
            if skill_loaded:
                found.add("skill_trouble")
        elif failures.get(name, 0) >= _RECOVERY_FAILURES:
            found.add("recovery")
    return tuple(sorted(found))
