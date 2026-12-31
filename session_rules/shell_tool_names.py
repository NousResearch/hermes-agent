"""Tool names that execute a shell command: Hermes' own ``terminal`` tool and Codex's projected
``exec_command``. Standard library only: the CLI copy selector, the Codex event projector and the
gateway history projection all read this one set."""

from __future__ import annotations

TERMINAL_TOOL_NAME = "terminal"
CODEX_EXEC_COMMAND_TOOL_NAME = "exec_command"
SHELL_TOOL_NAMES = frozenset({TERMINAL_TOOL_NAME, CODEX_EXEC_COMMAND_TOOL_NAME})


def is_shell_tool(name: object) -> bool:
    return isinstance(name, str) and name in SHELL_TOOL_NAMES
