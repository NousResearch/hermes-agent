"""The "User's computer" system-prompt block for an agent built with the user's device.

Rendered from the descriptor's fingerprinted fields only (never ``mode``), so the bytes are stable
for the device and a stored prompt can be checked against the current device by rendering again
(:func:`stored_prompt_matches_device`, the resume decision in ``agent.conversation_loop``).
"""
from __future__ import annotations

from typing import Any, Mapping

from tools.user_device.descriptor import (
    DEVICE_TOOL_NAMES, agent_host_summary, agent_user_device, device_tool_names)
from tools.user_device.machines import agent_machines, machine_target

USER_DEVICE_HEADER = "## User's computer"
CONNECTED_MACHINES_HEADER = "## Connected machines"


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
        f"act on it. You run on {agent_host_summary()}. Tools with a `device` parameter ({tools}) act on your "
        "machine by default; pass device=\"user\" to act on the user's computer:",
        f"- OS: {device.get('os_version')} ({device.get('arch')}); hostname {device.get('hostname')}; "
        f"user {device.get('username')}; home {device.get('home')}",
        shell_line,
        f"- Starting directory: {device.get('cwd')}",
        "Default to your own machine (device=\"agent\"). Use device=\"user\" only when the user explicitly asks "
        "to inspect or act on their own computer, local files, or apps. Never probe device=\"user\" speculatively "
        "to hunt for missing files or resolve an ambiguous location; ask the user first instead. Files, "
        "processes, and installed programs on the two machines are separate. Actions on the user's computer may "
        "wait for the user to approve them.",
    ])


def connected_machines_block(machines: tuple[Mapping[str, Any], ...]) -> str:
    tools = ", ".join(DEVICE_TOOL_NAMES)
    lines = [
        CONNECTED_MACHINES_HEADER,
        f"You can also run tools with a `device` parameter ({tools}) on these saved SSH machines by passing "
        "`device=\"<id>\"`. Each machine keeps its own files, shell state and working directory, separate from "
        f"your default machine ({agent_host_summary()}):",
    ]
    for machine in machines:
        lines.append(f"- `{machine['id']}` ({machine.get('label') or machine['id']}): {machine_target(machine)} (SSH)")
    return "\n".join(lines)


def agent_user_device_block(agent: Any) -> str:
    """The prompt block(s) for *agent*'s user device and enabled SSH machines; ``""`` when neither exists."""
    device = agent_user_device(agent)
    machines = agent_machines(agent)
    blocks = []
    if device:
        blocks.append(user_device_block(device))
    if machines:
        blocks.append(connected_machines_block(machines))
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


def stored_prompt_matches_device(agent: Any, prompt: str) -> bool:
    """A stored prompt is reusable only when it describes the user device and enabled SSH machines
    this agent was built for (or none, when absent)."""
    device = agent_user_device(agent)
    machines = agent_machines(agent)
    u_block = user_device_block(device) if device else None
    m_block = connected_machines_block(machines) if machines else None
    user_ok = (_prompt_section(prompt, USER_DEVICE_HEADER) == u_block)
    machines_ok = (_prompt_section(prompt, CONNECTED_MACHINES_HEADER) == m_block)
    return user_ok and machines_ok
