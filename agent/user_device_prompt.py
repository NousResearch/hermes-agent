"""The "User's computer" system-prompt block for an agent built with the user's device.

Rendered from the descriptor's fingerprinted fields only (never ``mode``), so the bytes are stable
for the device and a stored prompt can be checked against the current device by rendering again
(:func:`stored_prompt_matches_device`, the resume decision in ``agent.conversation_loop``).
"""
from __future__ import annotations

from typing import Any, Mapping

from tools.user_device.descriptor import agent_host_summary, agent_user_device, device_tool_names

USER_DEVICE_HEADER = "## User's computer"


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
        "Use device=\"user\" when the user asks about or wants something done on their own computer, files or "
        "apps, or when the task needs their local machine. Files, processes and installed programs on the two "
        "machines are separate. Actions on the user's computer may wait for the user to approve them.",
    ])


def agent_user_device_block(agent: Any) -> str:
    """The block for *agent*'s device; ``""`` when it was built without one."""
    device = agent_user_device(agent)
    return user_device_block(device) if device else ""


def stored_prompt_matches_device(agent: Any, prompt: str) -> bool:
    """A stored prompt is reusable only when it describes the device this agent was built for
    (or none, for an agent without one): the user toggled the setting, or another computer attached."""
    block = agent_user_device_block(agent)
    return block in prompt if block else USER_DEVICE_HEADER not in prompt
