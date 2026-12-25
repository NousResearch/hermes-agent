"""Whether a shell command starts, relaunches or updates a Hermes server.

Nothing is parsed here. ``cron.lifecycle_guard`` splits the shell text and finds the program each
segment runs; ``_hermes_holder_subcommand`` and ``looks_like_gateway_command_line`` identify Hermes.
"""

import logging
import shlex

from approval.detection.shell_heredoc import strip_inert_heredoc_bodies
from cron.lifecycle_guard import (
    _INTERPRETER_IMAGE_RE, _MAX_REFERENCED_SCRIPT_DEPTH, _PID_SCAN_STRING_RUNNERS, _PID_SCAN_SYNTAX_PREFIXES,
    _executable_name, _executed_command_index, _iter_command_segments, _iter_shell_command_payloads,
    _string_runner_payload, lifecycle_scan_root_within_budget,
)
from gateway.status import cli_launcher_names, looks_like_gateway_command_line
from hermes_cli.profiles import _find_our_wrapper
from hermes_cli.update_cmd_windows import _hermes_holder_subcommand

logger = logging.getLogger(__name__)

_SERVER_SUBCOMMANDS = frozenset({"gateway", "update", "serve", "dashboard", "webapp", "proxy"})
# They run a quoted operand as a command (`tmux new -s hermes 'hermes gateway run'`, our own hint).
_MULTIPLEXERS = frozenset({"tmux", "screen"})


def starts_hermes_server(command: str) -> bool:
    """True when *command* itself runs a Hermes server command, by any name Hermes gives it. Text
    that only mentions one (``rg 'hermes gateway'``) does not count, and scripts are not opened.
    Never raises: a command this cannot read is an ordinary command."""
    try:
        return lifecycle_scan_root_within_budget(command) and _runs_server(command, 0)
    except Exception:  # health: allow BLE001 -- only a CPU priority depends on it; it must never stop a command
        logger.debug("could not classify a command", exc_info=True)
        return False


def _runs_server(command: str, depth: int) -> bool:
    if depth > _MAX_REFERENCED_SCRIPT_DEPTH:
        return False
    command = strip_inert_heredoc_bodies(command)
    payloads = list(_iter_shell_command_payloads(command))
    for segment in _iter_command_segments(command):
        while segment and segment[0] in _PID_SCAN_SYNTAX_PREFIXES:
            segment = segment[1:]
        index = _executed_command_index(segment)
        if index is None:
            continue
        name, args = _executable_name(segment[index]).lower(), segment[index + 1:]
        if _argv_is_server(name, segment[index:]):
            return True
        if name in _PID_SCAN_STRING_RUNNERS:
            payloads.append(_string_runner_payload(name, args) or "")
        elif name in _MULTIPLEXERS:
            payloads += [arg for arg in args if " " in arg]
    return any(_runs_server(payload, depth + 1) for payload in payloads)


def _argv_is_server(name: str, argv: list[str]) -> bool:
    if name in cli_launcher_names() or _find_our_wrapper(name) is not None:
        argv = ["hermes", *argv[1:]]  # a profile alias is `exec hermes -p <profile> "$@"`
    elif name == "cli.py" or (_INTERPRETER_IMAGE_RE.match(name) and [_executable_name(a) for a in argv[1:2]] == ["cli.py"]):
        return "--gateway" in argv
    elif not _INTERPRETER_IMAGE_RE.match(name):
        return looks_like_gateway_command_line(shlex.quote(argv[0]))  # `hermes-gateway`, `gateway/run.py`
    line = shlex.join(argv)
    return _hermes_holder_subcommand(line) in _SERVER_SUBCOMMANDS or looks_like_gateway_command_line(line)
