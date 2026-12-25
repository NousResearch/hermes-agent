"""Which tool calls of a multi-agent room turn need a person to approve that exact call, once.

In a room the request often comes from another agent, so it authorizes nothing by itself. Outside a
room every answer here is "no". :mod:`approval.tool_policy` does the asking.
"""

from __future__ import annotations

import fnmatch
import re
from typing import Any

from approval import context as approval_context
from approval.detection.patterns import (
    _COMMAND_WRAPPER_WORDS, _SHELL_COMMAND_TRANSITIONS, _normalize_command_for_detection, detect_dangerous_command)

_ROOM = "bot_room"
# setup_mcp is the replay shim that runs manage_connections under its old name.
_ALWAYS = frozenset({"delegate_task", "manage_connections", "setup_mcp"})
_KANBAN_READS = frozenset({"kanban_show", "kanban_list", "kanban_attachments"})
# Tools whose text argument can run the CLI (process_manage: stdin typed into a running shell).
_TEXT_ARGS = {"terminal": "command", "execute_code": "code", "process_manage": "data"}
_CLI_NAMES = frozenset({"hermes", "hermes.exe", "hermes_cli", "hermes_cli.main"})
# CLI subcommands that only read. Anything else under these groups asks: it changes the board, the schedule
# or (``config``, ``approvals``, ``setup``, ``import``) what a room may do without asking.
_CLI_READS = {
    "kanban": frozenset({"list", "ls", "show", "diagnostics", "diag", "tail", "watch", "stats", "runs",
                         "context", "log", "attachments", "assignees", "notify-list"}),
    "cron": frozenset({"list", "status", "runs", "history", "doctor", "incidents"}),
    "config": frozenset({"show", "get", "path", "env-path", "check"}),
    "approvals": frozenset({"test", "suggest"}),  # ``suggest --apply`` writes, see _subcommand_writes
    "setup": frozenset(),
    "import": frozenset(),
}
# Naming the MCP exemption list asks, except to read it back.
_ROOM_ALLOW_READ = re.compile(r"\bconfig[ \t]+get[ \t]+[\w.]+")
# Writes the shell-shaped dangerous patterns miss: in-place editors, code writing a file, and making a link
# (a later write through it changes the file under another name). ``cp``'s scan stops at the next ``cp``: linear.
_CONFIG_WRITE = re.compile(
    r"""\b(?:sed|perl|ruby|yq)\b[^;|&\n]*\s(?:-\w*i\b|--in-?place)|\b(?:truncate|patch)\b"""
    r"""|\.(?:write\w*|rename|copy\w*|move)\s*\(|\bos\.replace\s*\(|\bdump\s*\("""
    r"""|\bopen\s*\((?:[^\n]*(?:,|mode\s*=))?\s*["'][wax][+bt]{0,2}["']"""
    r"""|\bln\b|\bos\.(?:sym)?link\s*\(|\.(?:symlink|hardlink)_to\s*\("""
    r"""|\bcp\b(?:(?!\bcp\b)[^;|&\n])*\s(?:-(?:(?![ls])[a-zA-Z])*[ls]|--(?:symbolic-)?link\b)""")
_PATCH_TARGET = re.compile(r"^\*\*\*\s*(?:Update|Add|Delete|Move)\s+File:\s*(.+)$", re.MULTILINE)
# Ways to start another agent session, which would run outside this room with no one asking.
_AGENT_SCRIPTS = frozenset({"hermes-agent", "hermes-acp"})  # the other console scripts
_AGENT_COMMANDS = frozenset({"chat", "acp"})
_AGENT_SUBCOMMANDS = {"peer": (["dm"], ["run"]), "webhook": (["test"],)}
# Top-level flags that start a chat on their own (words are lower-cased before matching).
_CHAT_FLAGS = ("-z", "--oneshot", "-r", "--resume", "-c", "--continue", "--tui", "--cli")
_INFO_FLAGS = frozenset({"--version", "-v", "--help", "-h"})
# Words that may precede a command without being it: a bare ``hermes`` after one is still a chat.
_WRAPPERS = frozenset(_COMMAND_WRAPPER_WORDS | _SHELL_COMMAND_TRANSITIONS | {"bash", "sh", "zsh", "dash", "fish", "ksh", "uv", "xargs"})
_WRAPPER_ARG = re.compile(r"python[\d.]*|sys\.executable|\d+(\.\d+)?[smhd]?")  # an interpreter name, or ``timeout 5m``
_WRAPPER_VALUE_FLAGS = frozenset({"-u", "-g", "--user", "--group", "--unset"})  # ``sudo -u bob``
# Code that starts a process (``os.system("hermes")``): what it is handed is a command of its own, ending
# with that argument so the keywords after it are not read as the CLI's words.
_PROCESS_CALL = re.compile(r"""(?<!\w)(?:
    (?:exec[lv]p?e?|(?:posix_)?spawn(?:[lv]p?e?|p)?)\s*\(\s*(?:(?:\w+\.)?P_\w+\s+)?  # mode
    (?:(?:"[^"\n]*"|'[^'\n]*'|[\w.]+)(?=\s*["'\[]))?  # the file, dropped only when a literal argv follows
  | (?:system|popen|run|call|check_call|check_output|getoutput|getstatusoutput|create_subprocess_(?:exec|shell))
    \s*\((?:\s*args\s*=)?
  )\s*(?:[rfbu]{1,2}(?=["']))?(?P<command>\[[^\[\]\n]*\]|(?:(?:"[^"\n]*"|'[^'\n]*')[ \t]*)*)""", re.IGNORECASE | re.VERBOSE)
_QUERIES = frozenset({("command", "-v"), ("sudo", "-l")})  # these look a command up, they do not run it
_TEST_BRACKET = re.compile(r"(?<!\S)\[\[?(?=\s+(?:!\s+)?-\w)")  # ``[ -x hermes ]`` is the ``test`` command
# A redirection and its target: ``hermes 2>&1`` and ``hermes <<EOF`` are still a bare ``hermes``.
_REDIRECTION = re.compile(r"""(?:\d+|&)?(?:<<<|<<-?|>>|>&|<&|<>|>\||[<>])\s*(?:"[^"\n]*"|'[^'\n]*'|[^\s;&|<>()"']+)?""")


def is_room_turn() -> bool:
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
            skip = word in ("--board", "-p", "--profile")
        else:
            positionals.append(word)
    sub, rest = (positionals[0], positionals[1:]) if positionals else (None, [])
    if group == "connectors":
        return sub == "call"
    if group in ("setup", "import"):  # these write with no subcommand
        return not any(word in _INFO_FLAGS for word in words)
    if (group, sub) == ("approvals", "suggest"):
        return any(word.startswith("--a") for word in words)  # ``--apply``, or argparse's prefix of it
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


def _cli_starts_agent(words: list[str], leads: bool) -> bool:
    """*words* follow the CLI's name. *leads*: the name is the command run, so no subcommand means chat."""
    from hermes_cli._parser import top_level_value_flag_sets

    value_flags = top_level_value_flag_sets()[0] | {"-p", "--profile"}
    skip = False
    for at, word in enumerate(words):
        if skip:
            skip = False
        elif word in _INFO_FLAGS:
            return False
        # argparse takes a long flag's prefix (``--resu``) and clustered short flags (``-wz``).
        elif (word.startswith("--") and len(word) > 2 and any(f.startswith(word.split("=", 1)[0]) for f in _CHAT_FLAGS)
              or re.sub(r"^-w+(?=[a-z])", "-", word)[:2] in _CHAT_FLAGS):
            return True
        elif word.startswith("-"):
            skip = word in value_flags
        else:
            return word in _AGENT_COMMANDS or words[at + 1:at + 2][:1] in _AGENT_SUBCOMMANDS.get(word, ())
    return leads


def _runs_gated_cli(text: str) -> bool:
    # ponytail: textual detection. It sees the CLI spelled out (shell or argv list), not a direct API
    # call, a script file, an alias or a name built at runtime; containment needs an isolated backend.
    text = re.sub(r",\s*", " ", _normalize_command_for_detection(text))
    # Both readings: stripping redirections only ever adds a match (a quoted ``>`` cannot hide one).
    readings = (text, _REDIRECTION.sub(" ", text))
    # Likewise a process call: read on its own only adds a match, so ``"hermes config " + "set x"`` still asks.
    return any(_spells_gated_cli(t) or _spells_gated_cli(_PROCESS_CALL.sub("\n\\g<command>\n", t)) for t in readings)


def _spells_gated_cli(text: str) -> bool:
    for segment in re.split(r"[;&|\n]", _TEST_BRACKET.sub("test", text)):
        words = re.sub(r"[()\[\]{}<>$]", " ", re.sub(r"[\"'`]", "", segment)).lower().split()
        leads, previous = True, ""
        for at, word in enumerate(words):
            name = word.rsplit("/", 1)[-1]
            if name in _CLI_NAMES and (_cli_call_writes(words[at + 1:]) or _cli_starts_agent(words[at + 1:], leads)):
                return True
            # Only a leading info flag: words lost their quotes, so one further on may be the query.
            if name in _AGENT_SCRIPTS and leads and words[at + 1:at + 2] not in (["--help"], ["-h"], ["--version"]):
                return True
            leads = leads and (previous, word) not in _QUERIES and bool(
                name in _WRAPPERS or "=" in word or word.startswith("-") or _WRAPPER_ARG.fullmatch(name)
                or previous in _WRAPPER_VALUE_FLAGS or (previous, word) == ("uv", "run"))
            previous = word
    return False


def _changes_approval_policy(text: str) -> bool:
    """The text names ``approvals.room_allow``, or writes a ``config.yaml``."""
    normalized = _normalize_command_for_detection(text)
    if "room_allow" in _ROOM_ALLOW_READ.sub(" ", normalized.lower()):
        return True
    both = f"{text}\n{normalized}"
    # ponytail: textual, like _runs_gated_cli. Any dangerous command that names config.yaml asks.
    return "config.yaml" in both.lower() and bool(_CONFIG_WRITE.search(both) or detect_dangerous_command(text)[0])


def _leads_to_config(path: str, task_id: str | None) -> bool:
    """*path* is, or is a link to, a file named ``config.yaml``, resolved as the file tools resolve it."""
    if re.split(r"[/\\]", path.strip())[-1].lower() == "config.yaml":
        return True
    from gateway.session_context import get_session_env
    from terminal_backends import workspace_paths

    try:
        # A delegated child's cwd is recorded under its task id, not its session id.
        task_id = task_id or get_session_env("HERMES_SESSION_ID") or "default"
        return workspace_paths._resolve_path_for_task(path, task_id).name.lower() == "config.yaml"
    except Exception:  # health: allow BLE001 -- any failure leaves the target unknown, and an unknown target asks
        return True


def _file_tool_targets_config(values: dict, task_id: str | None) -> bool:
    """A ``write_file`` / ``patch`` target is a ``config.yaml``: the tools themselves refuse only this
    profile's, so a sibling profile's or the root's would otherwise be written without asking."""
    paths = [str(values.get("path") or "")]
    for header in _PATCH_TARGET.findall(str(values.get("patch") or "")):
        paths += header.split("->")
    # Both spellings: ``write_file`` takes the path as given (a name may end in a space), patch headers are trimmed.
    return any(_leads_to_config(name, task_id) for path in paths for name in {path, path.strip()} if name.strip())


def room_approval_required(tool_name: str, args: Any, *, task_id: str | None = None) -> bool:
    """True when this call must be approved by a person before it runs in the current turn."""
    if not is_room_turn():
        return False
    values = args if isinstance(args, dict) else {}
    if tool_name in _ALWAYS or tool_name.startswith("connectors__"):
        return True
    if tool_name.startswith("kanban_"):
        return tool_name not in _KANBAN_READS
    if tool_name in ("write_file", "patch"):
        return _file_tool_targets_config(values, task_id)
    if tool_name == "cronjob_manage":
        return values.get("action") != "list"
    if tool_name.startswith("mcp__"):
        return not _room_allows(tool_name)
    text = values.get(_TEXT_ARGS.get(tool_name, ""))
    return isinstance(text, str) and (_runs_gated_cli(text) or _changes_approval_policy(text))
