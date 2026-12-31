"""What ``/copy code`` and ``/copy cmd`` copy: the fenced code blocks of the latest assistant
response that has any, or the shell commands the latest command-running turn executed.

Scope grammar follows Muse Code's ``/copy`` scope picker (full response / one code block / one
command); here it is typed as an argument so it works the same in the classic CLI and the TUI.
"""

from __future__ import annotations

import json
from typing import Any

from agent.compaction.ui.display import project_compaction_message_for_display
from hermes_cli.code_fences import parse_code_fences
from session_rules.shell_tool_names import is_shell_tool
from session_rules.tool_outcomes import is_refused_tool_result


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text", "")) for p in content
                         if isinstance(p, dict) and p.get("type") == "text")
    return ""


def latest_code_blocks(history: list[dict]) -> list[dict]:
    """Closed fences of the newest assistant message that has at least one (unclosed = still
    streaming or malformed, never copied). A compaction summary is not the assistant's own text."""
    for msg in reversed(history):
        if msg.get("role") != "assistant":
            continue
        own = project_compaction_message_for_display(msg) or {}
        fences = [f for f in parse_code_fences(_text(own.get("content"))) if f["closed"]]
        if fences:
            return fences
    return []


def _shell_command(tool_call: dict) -> str:
    fn = tool_call.get("function") or {}
    if not is_shell_tool(fn.get("name")):
        return ""
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return ""
    command = args.get("command") if isinstance(args, dict) else None
    return command.strip() if isinstance(command, str) else ""


def _call_ids(*ids: Any) -> set[str]:
    """Ids as stored on tool rows: a composite ``call|item`` id is kept as its call half."""
    return {i.split("|", 1)[0].strip() for i in ids if isinstance(i, str) and i}


def latest_commands(history: list[dict]) -> list[str]:
    """Shell commands of the newest turn (user message → next user message) that ran any, in
    execution order. A call the user denied, a guard blocked or nothing answered yet did not run."""
    turn: list[str] = []
    ran: set[str] = set()  # calls answered by the tool rows after the assistant row being read
    for msg in reversed(history):
        role = msg.get("role")
        if role == "user":
            if turn:
                return turn[::-1]
            continue
        if role == "tool" and not is_refused_tool_result(msg):
            ran |= _call_ids(msg.get("tool_call_id"))
        elif role == "assistant" and msg.get("tool_calls"):
            for call in reversed(msg["tool_calls"]):
                if isinstance(call, dict) and _call_ids(call.get("call_id"), call.get("id")) & ran \
                        and (cmd := _shell_command(call)):
                    turn.append(cmd)
            ran = set()  # some providers reuse ids in a later response
    return turn[::-1]
