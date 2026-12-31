"""Cheap signs, read from the transcript alone, that a finished turn holds something worth learning.

A count of tool calls fires on long smooth work and misses the short chat where the user had to ask for a redo.
These signs read what was done, never what was said, so they work in every language and cost no model call."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from itertools import islice
from pathlib import PurePosixPath
from typing import Any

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
    return str(PurePosixPath(path)) if "./" in path or "//" in path else path


def _reported_paths(content: Any) -> list[str]:
    if not isinstance(content, str) or not content.lstrip().startswith("{"):
        return []
    try:
        result, _ = _RESULT_DECODER.raw_decode(content.lstrip())  # a note can follow the JSON
    except ValueError:
        return []
    paths = result.get("files_modified") or [result.get("resolved_path")]
    return paths if isinstance(paths, list) else []


def _file_writes(args: dict[str, Any], result: Any) -> Iterable[tuple[str, str]]:
    """Pairs of destination and spelling in the call. Prefer file tools' reported paths when available."""
    changes = args.get("changes")  # Codex: one call, several files
    if isinstance(changes, list):
        paths = [change.get("path") for change in changes if isinstance(change, dict)]
    else:
        paths = [args["path"]] if args.get("path") else []
    # patch_tool reports deletes in header order and appends move endpoints after the other paths.
    if patch := args.get("patch"):
        paths.extend(None if action == "Delete" else path for action, path in _PATCH_HEADER.findall(str(patch)))
    reported = _reported_paths(result)
    for i, path in enumerate(paths):
        if isinstance(path, str) and path.strip():
            raw = _path(path)
            target = reported[i] if i < len(reported) else None
            destination = _path(target) if isinstance(target, str) and target.strip() else raw
            yield destination, raw


def _code_paths(name: str, args: dict[str, Any]) -> Iterable[str]:
    source = str(args.get(_CODE_ARGS[name]) or "")[:_CODE_CHARS]
    cwd = PurePosixPath(_path(str(args.get("workdir") or args.get("cwd") or "")))
    # Shell names what it writes on the line that writes; a script often sets the path first.
    for part in source.splitlines() if name == "terminal" else (source,):
        if not _WRITES.search(part):
            continue
        for match in _TOKEN.finditer(part):
            token = _path(match.group().strip("'\"").replace("\\ ", " "))
            if part.startswith("(", match.end()) or not _FILE_NAME.fullmatch(token.rsplit("/", 1)[-1]):
                continue  # f.write(...) is not a file
            yield token if token.startswith("~") or re.match(r"^[A-Za-z]:/", token) else str(cwd / token)


def _omits_filename(text: Any, filename: str) -> bool:
    # JSON can spell even an ordinary letter as a Unicode escape.
    return isinstance(text, str) and filename not in text and r"\u" not in text


def _writes(newest_first: Iterable[Mapping[str, Any]], *, code: bool, filename: str = "") -> Iterable[tuple[str, str]]:
    """Walking backwards puts a tool's result before its call and finds recent edits first."""
    results: dict[str, Any] = {}
    for message in newest_first:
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
            elif not (code and name in _CODE_ARGS):
                continue
            try:
                args = json.loads(arguments)
            except (TypeError, ValueError):
                continue
            if not isinstance(args, dict):
                continue
            if name in _FILE_WRITERS:
                yield from _file_writes(args, result)
            else:
                for path in _code_paths(name, args):
                    yield path, path


def _redo(messages: list[dict[str, Any]], turn: list[dict[str, Any]], *, code: bool) -> bool:
    # Only index the last turn. A spelling can match an unresolved path (e.g. a shell write),
    # but two different destinations with the same relative spelling are independent.
    paths, aliases = set(), set()
    for path, raw in _writes(reversed(turn), code=code):
        paths.add(path)
        if raw != path:
            aliases.add(raw)
    if not paths or not user_wrote(turn[0]):  # A /goal step updating its file is progress, not a correction.
        return False
    # A shared filename can rule out old calls before decoding them. Only full paths confirm a match.
    names = {p.rpartition("/")[2] for p in paths | aliases}
    filename = names.pop() if len(names) == 1 else ""
    if not filename.isprintable() or '"' in filename:
        filename = ""
    earlier = islice(reversed(messages), len(turn), None)
    writes = _writes(earlier, code=code, filename=filename)
    return any(path in paths or raw in paths or path in aliases for path, raw in writes)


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
    if _redo(messages, turn, code=code_writes):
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
