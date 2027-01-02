"""Cheap signs, read from the transcript alone, that a finished turn holds something worth learning.

A count of tool calls fires on long smooth work and misses the short chat where the user had to ask for a redo.
These signs read what was done, never what was said, so they work in every language and cost no model call."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from typing import Any

_FILE_WRITERS = frozenset({"write_file", "patch"})
# What the Codex app-server calls the same things (agent/transports/codex_event_projector.py).
_CODEX_NAMES = {"exec_command": "terminal", "apply_patch": "patch"}
_CODEX_HERMES_TOOLS = "mcp.hermes-tools."
_CODEX_FAILED = ("apply_patch status=failed", "[error] ")
# The patch body OpenAI models send names its files in headers (tools/builtin/files/v4a.py).
_PATCH_HEADER = re.compile(r"^\*\*\*\s*(?:Update|Add)\s+File:\s*(.+)$", re.MULTILINE)
_CODE_ARGS = {"terminal": "command", "execute_code": "code"}
_RECOVERY_FAILURES = 2  # one failed call is routine; two before a success means the way had to be found
_NOT_WORK = frozenset({"skill_view", "skill_manage", "skills_list", "memory"})

# A line of shell or code that can write a file. Broad on purpose: only a file written again in a later turn counts.
_WRITES = re.compile(r"""(?<![<>=-])>{1,2}(?![=&>]|\s*/dev/null|\s*-?\d+(?:\.\d+)?(?![\w./-]))|['"][wa]b?['"]|(?<!stdout)(?<!stderr)\.write|write_|dump\(|\btee\b|\bsed\s+(?:-\w+\s+)*(?:-\w*i|--in-place)|\bcp\b|\bmv\b|\bto_(?:csv|excel|feather|html|json|latex|markdown|parquet|pickle|sql|string|xml|yaml)\(""")
_TOKEN = re.compile(r"[\w~./-]+")
_FILE_NAME = re.compile(r"[\w-][\w.-]*\.[A-Za-z]\w{0,5}")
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


def review_user_text(message: Mapping[str, Any], *, digest: bool = False) -> str:
    """Project the person's instruction before a reviewer bounds or flattens a user-role row."""
    from agent.compaction.attempt import _request_text_as_typed
    from agent.compaction.row_kinds import request_behind_summary
    from session_rules.timestamps import strip_leading_timestamp_prefixes
    from session_rules.turns import extract_user_instruction_from_skill_message, user_row_provenance

    row = request_behind_summary(message) or message
    if not user_wrote(row):
        return ""
    # A worker report can share a row with a human correction. Only the latter is a user decision.
    text = user_row_provenance(row, for_task=True).human_text
    request = strip_leading_timestamp_prefixes(_request_text_as_typed(text))
    if digest:
        from agent.compaction.attempt import _authored_request_text
        from session_rules.turns import _AUTO_LOAD_PREFIX, describe_skill_invocation

        request = _authored_request_text(request)
        if request.startswith(_AUTO_LOAD_PREFIX):
            request = _authored_request_text(_after_channel_skills(request))
            if request.startswith(_AUTO_LOAD_PREFIX):  # literal text, not an invocation
                return request
        return describe_skill_invocation(request, separator=" ") or request
    return extract_user_instruction_from_skill_message(request) or ""


def _after_channel_skills(text: str) -> str:
    """A gateway can prepend a channel's skills *after* expanding an explicit slash command."""
    from agent.skill_commands import skills_loaded_by_scaffold
    from session_rules import turns

    if not turns._AUTO_LOAD_HEADER_RE.match(text):
        return text
    registered = turns._registered_auto_load_tail(text)
    if registered is not None:
        return registered.strip()
    # After a restart the last footer can belong to the *inner* command. Only split at
    # a complete invocation directly following the outer payload, not an example in its body.
    before, marker, after = text.partition("\n\n" + turns._SKILL_INVOCATION_PREFIX)
    if marker and turns._SKILL_DIR_NOTE_END in before and not turns.extract_user_instruction_from_skill_message(before):
        command = turns._SKILL_INVOCATION_PREFIX + after
        if skills_loaded_by_scaffold(command):
            return command
    return turns.extract_user_instruction_from_skill_message(text) or ""


def user_lines(messages: list[dict[str, Any]]) -> str:
    """What the person wrote in this chat, one ``- `` entry per message, for the question before a review. Empty when
    that would not be all they said: a "no" about half of it would lose the other half, so the review runs instead."""
    from agent.compaction.row_kinds import is_summary_carrier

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
    texts = [review_user_text(row) for row in rows]
    if any(text and len(text) > _QUESTION_CHARS for text in texts):
        return ""
    return "\n".join(f"- {text}" for text in texts if text)


def _calls(message: Mapping[str, Any]) -> Iterable[tuple[str, str, dict[str, Any]]]:
    if message.get("role") != "assistant":
        return
    for call in message.get("tool_calls") or ():
        fn = call.get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except (TypeError, ValueError):
            args = {}
        name = str(fn.get("name") or "").removeprefix(_CODEX_HERMES_TOOLS)
        yield str(call.get("id") or ""), _CODEX_NAMES.get(name, name), args if isinstance(args, dict) else {}


def _written_files(messages: Iterable[Mapping[str, Any]], *, code: bool) -> set[str]:
    """Base names of the files these messages wrote with a file tool and, with ``code``, may have written by shell or script."""
    files: set[str] = set()
    for message in messages:
        for _, name, args in _calls(message):
            if name in _FILE_WRITERS:
                changes = args.get("changes")  # Codex: one call, several files
                paths = [change.get("path") for change in (changes if isinstance(changes, list) else (args,)) if isinstance(change, dict)]
                paths += _PATCH_HEADER.findall(str(args.get("patch") or ""))
                files.update(str(path or "").strip().replace("\\", "/").rsplit("/", 1)[-1] for path in paths)
            elif code and name in _CODE_ARGS:
                source = str(args.get(_CODE_ARGS[name]) or "")[:_CODE_CHARS]
                # Shell names what it writes on the line that writes; a script often sets the path first.
                for part in source.splitlines() if name == "terminal" else (source,):
                    if _WRITES.search(part):
                        tails = (token.rsplit("/", 1)[-1] for token in _TOKEN.findall(part))
                        files.update(tail for tail in tails if _FILE_NAME.fullmatch(tail))
    return files - {""}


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
    written = _written_files(turn, code=code_writes)
    # A /goal step that updates its file again is progress, not a correction.
    if written and user_wrote(messages[start]) and written & _written_files(messages[:start], code=code_writes):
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
