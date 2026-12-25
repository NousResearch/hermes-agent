"""Which tool calls of a multi-agent room turn need a person to approve that exact call, once.

In a room the request often comes from another agent, so it authorizes nothing by itself. Outside a
room every answer here is "no". :mod:`approval.tool_policy` does the asking.
"""

from __future__ import annotations

import fnmatch
import re
from typing import Any

from approval import context as approval_context
from approval.detection.patterns import _normalize_command_for_detection

_ROOM = "bot_room"
# setup_mcp is the replay shim that runs manage_connections under its old name.
_ALWAYS = frozenset({"kanban_create", "kanban_unblock", "delegate_task", "manage_connections", "setup_mcp"})
# Tools whose text argument can run the CLI (process_manage: stdin typed into a running shell).
_TEXT_ARGS = {"terminal": "command", "execute_code": "code", "process_manage": "data"}
_CLI_NAMES = frozenset({"hermes", "hermes.exe", "hermes_cli", "hermes_cli.main"})
# CLI subcommands that only read. Anything else under ``kanban`` / ``cron`` asks.
_CLI_READS = {
    "kanban": frozenset({"list", "ls", "show", "diagnostics", "diag", "tail", "watch", "stats", "runs",
                         "context", "log", "attachments", "assignees", "notify-list"}),
    "cron": frozenset({"list", "status", "runs", "history", "doctor", "incidents"}),
}


def _is_room_turn() -> bool:
    from gateway.hosted_room_execution_policy import current_room_execution_policy
    from gateway.session_context import get_session_env

    # A peer room turn runs on the api_server platform and only binds the signed policy.
    return current_room_execution_policy() is not None or _ROOM in (
        get_session_env("HERMES_SESSION_SOURCE"), get_session_env("HERMES_SESSION_PLATFORM"))


def _room_allows(tool_name: str) -> bool:
    """``approvals.room_allow`` names this MCP tool. A malformed list exempts nothing."""
    approvals = approval_context._get_approval_config()
    globs = approvals.get("room_allow") if isinstance(approvals, dict) else None
    if not isinstance(globs, list) or not all(isinstance(glob, str) for glob in globs):
        return False
    return any(fnmatch.fnmatchcase(tool_name.lower(), glob.strip().lower()) for glob in globs)


def _subcommand_writes(group: str, words: list[str]) -> bool:
    positionals, skip = [], False
    for word in words:
        if skip:
            skip = False
        elif word.startswith("-"):
            skip = word == "--board"
        else:
            positionals.append(word)
    sub, rest = (positionals[0], positionals[1:]) if positionals else (None, [])
    if group == "connectors":
        return sub == "call"
    if sub is None:
        return False
    if (group, sub) == ("kanban", "boards"):
        return bool(rest) and rest[0] not in ("list", "ls", "show", "current")
    if (group, sub) == ("cron", "incidents") and "ack" in rest:
        return True
    return sub not in _CLI_READS[group]


def _cli_call_writes(words: list[str]) -> bool:
    """*words* follow the CLI's name: skip its global flags to the command group and judge that."""
    after_flag = False
    for at, word in enumerate(words):
        if word.startswith("-"):
            after_flag = "=" not in word
        elif word in (*_CLI_READS, "connectors"):
            return _subcommand_writes(word, words[at + 1:])
        elif after_flag:  # the value of a global flag (``-p name``)
            after_flag = False
        else:
            break
    return False


def _runs_gated_cli(text: str) -> bool:
    # ponytail: textual detection. It sees the CLI spelled out (shell or argv list), not a direct API
    # call, a script file, an alias or a name built at runtime; containment needs an isolated backend.
    text = re.sub(r",\s*", " ", _normalize_command_for_detection(text))
    for segment in re.split(r"[;&|\n]", text):
        words = re.sub(r"[()\[\]{}<>$]", " ", re.sub(r"[\"'`]", "", segment)).lower().split()
        if any(word.rsplit("/", 1)[-1] in _CLI_NAMES and _cli_call_writes(words[at + 1:])
               for at, word in enumerate(words)):
            return True
    return False


def room_approval_required(tool_name: str, args: Any) -> bool:
    """True when this call must be approved by a person before it runs in the current turn."""
    if not _is_room_turn():
        return False
    values = args if isinstance(args, dict) else {}
    if tool_name in _ALWAYS or tool_name.startswith("connectors__"):
        return True
    if tool_name == "cronjob_manage":
        return values.get("action") != "list"
    if tool_name.startswith("mcp__"):
        return not _room_allows(tool_name)
    text = values.get(_TEXT_ARGS.get(tool_name, ""))
    return isinstance(text, str) and _runs_gated_cli(text)
