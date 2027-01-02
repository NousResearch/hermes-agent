"""The "User's computer" system-prompt block for an agent built with the user's device.

Rendered from the descriptor's fingerprinted fields only (never ``mode``), so the bytes are stable
for the device and a stored prompt can be checked against the current device by rendering again
(:func:`stored_prompt_matches_device`, the resume decision in ``agent.conversation_loop``).
"""
from __future__ import annotations

import re
from typing import Any, Mapping

from agent.tool_snapshot import agent_tool_names
from tools.user_device.descriptor import (
    DEVICE_TOOL_NAMES, agent_host_summary, agent_user_device, device_summary, device_tool_names)
from hermes_cli.machine_facts import hardware_summary
from tools.user_device.machines import agent_machines, machine_target

USER_DEVICE_HEADER = "## User's computer"
CONNECTED_MACHINES_HEADER = "## Connected machines"

# What a section says ABOUT a machine, beside which machine it is: measured hardware and the user's note.
_ABOUT = (
    re.compile(r"^(- User's computer: [^,;]*).*?(?=; hostname )", re.MULTILINE),
    re.compile(r"^(- Your machine: [^,]*).*$", re.MULTILINE),
    re.compile(r"^(.* separate from your default machine \([^,)]*).*$", re.MULTILINE),
    re.compile(r"^(- `[^`]*` \(.*?\): \S+ \(SSH\)).*(?:\n  User's note: .*)?$", re.MULTILINE),
)


def user_device_block(device: Mapping[str, Any]) -> str:
    tools = ", ".join(device_tool_names(device))
    windows = device.get("os") == "windows"
    path_note = (" (POSIX shell; on Windows paths look like /c/Users/<user>, and PowerShell runs via "
                 "`powershell.exe -NoProfile -Command ...`)" if windows else " (POSIX shell)")
    shell_line = f"- Shell for device=\"user\": {device.get('shell')}{path_note}"
    if not device.get("shell_available"):
        shell_line = ("- Shell for device=\"user\": none. Commands and file tools cannot run on this computer until "
                      "Git for Windows (which provides Git Bash) is installed; tell the user if they ask for it."
                      if windows else "- Shell for device=\"user\": none was found, so commands cannot run there.")
    return "\n".join([
        USER_DEVICE_HEADER,
        "The user is chatting from the Hermes Desktop app on their own computer, which is connected and lets you "
        f"act on it. Tools with a `device` parameter ({tools}) act on your "
        "machine by default; pass device=\"user\" to act on the user's computer:",
        f"- User's computer: {device_summary(device)}; hostname {device.get('hostname')}; "
        f"user {device.get('username')}; home {device.get('home')}",
        f"- Your machine: {agent_host_summary()}",
        shell_line,
        f"- Starting directory: {device.get('cwd')}",
        "Use device=\"user\" when the user asks about or wants something done on their own computer, files or "
        "apps, or when the task needs their local machine. Files, processes and installed programs on the two "
        "machines are separate. Actions on the user's computer may wait for the user to approve them.",
    ])


def _machine_lines(machine: Mapping[str, Any]) -> list[str]:
    facts = machine.get("facts") or {}
    details = [hardware_summary(facts), *(f"{name} {facts[key]}" for name, key in
                                          (("hostname", "hostname"), ("user", "username"), ("home", "home")) if key in facts)]
    known = "; ".join(detail for detail in details if detail)
    line = f"- `{machine['id']}` ({machine.get('label') or machine['id']}): {machine_target(machine)} (SSH)"
    note = machine.get("description")
    return [f"{line}; {known}" if known else line, *([f"  User's note: {note}"] if note else [])]


def connected_machines_block(agent: Any) -> str | None:
    machines = agent_machines(agent)
    if not machines:
        return None
    available = set(agent_tool_names(agent))
    tools = ", ".join(name for name in DEVICE_TOOL_NAMES if name in available)
    if not tools:
        return None
    lines = [
        CONNECTED_MACHINES_HEADER,
        f"You can also run tools with a `device` parameter ({tools}) on these saved SSH machines by passing "
        "`device=\"<id>\"`. Each machine keeps its own files, shell state and working directory, separate from "
        f"your default machine ({agent_host_summary()}):",
    ]
    for machine in machines:
        lines.extend(_machine_lines(machine))
    return "\n".join(lines)


def agent_user_device_block(agent: Any) -> str:
    """Describe the user's device and the SSH machines this agent can use."""
    device = agent_user_device(agent)
    blocks = []
    if device:
        blocks.append(user_device_block(device))
    if machines := connected_machines_block(agent):
        blocks.append(machines)
    return "\n\n".join(blocks)


def _prompt_section(prompt: str, header: str) -> str | None:
    """Extract the last paragraph starting with *header* (at line start) up to the next blank line.
    Searching from the end avoids matching a quoted heading inside workspace AGENTS.md before the
    real generated block."""
    idx = prompt.rfind(f"\n{header}\n")
    if idx != -1:
        start = idx + 1
    elif prompt.startswith(f"{header}\n"):
        start = 0
    else:
        return None
    end = prompt.find("\n\n", start)
    return prompt[start:] if end == -1 else prompt[start:end]


def _identity(section: str | None) -> str | None:
    for about in _ABOUT:
        section = about.sub(r"\1", section) if section else section
    return section


def stored_prompt_matches_device(agent: Any, prompt: str) -> bool:
    """A stored prompt is reusable only when it describes the user device and enabled SSH machines
    this agent was built for (or none, when absent). New hardware facts or an edited note are for new
    chats: they never rebuild this one's cached prompt."""
    device = agent_user_device(agent)
    u_block = user_device_block(device) if device else None
    m_block = connected_machines_block(agent)
    user_ok = _identity(_prompt_section(prompt, USER_DEVICE_HEADER)) == _identity(u_block)
    machines_ok = _identity(_prompt_section(prompt, CONNECTED_MACHINES_HEADER)) == _identity(m_block)
    return user_ok and machines_ok
