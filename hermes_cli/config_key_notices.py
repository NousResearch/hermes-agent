"""Notices ``hermes config get`` / ``set`` print about the key itself."""

from __future__ import annotations

import os
import sys
from typing import Optional

from hermes_cli.colors import Colors, color


def unknown_subkey_refusal(key: str, suggestion: Optional[str]) -> str:
    """The refusal for a known key given under the wrong prefix (``gateway.discord.foo``)."""
    lines = [color(f"✗ '{key}' is not a recognized config key — nothing was written.", Colors.RED)]
    if suggestion:
        lines.append(color(f"  Did you mean: {suggestion}", Colors.YELLOW))
    lines.append(color(
        "  (Custom top-level keys are supported; use --force to write this path anyway.)", Colors.DIM))
    return "\n".join(lines)


# The settings the Desktop app draws as a live control in a reply: ``CONTROL_KEYS`` in
# apps/desktop/src/app/settings/chat-setting-policy.ts. That list decides what is drawn; a key only listed here shows as a link.
CHAT_CONTROL_KEYS = frozenset({
    "auxiliary.compression.timeout",
    "checkpoints.max_snapshots",
    "compression.codex_gpt55_autoraise",
    "compression.enabled",
    "compression.protect_last_n",
    "compression.target_ratio",
    "compression.threshold",
    "delegation.child_timeout_seconds",
    "delegation.max_concurrent_children",
    "delegation.reasoning_effort",
    "desktop.repo_scan_enabled",
    "display.show_reasoning",
    "file_read_max_chars",
    "memory.memory_char_limit",
    "memory.memory_enabled",
    "memory.user_char_limit",
    "memory.user_profile_enabled",
    "stt.echo_transcripts",
    "stt.gemini.mode",
    "terminal.timeout",
    "timezone",
    "tool_output.max_bytes",
    "tool_output.max_line_length",
    "tool_output.max_lines",
    "tts.neutts.device",
    "tts.xai.bit_rate",
    "tts.xai.optimize_streaming_latency",
    "tts.xai.sample_rate",
    "tts.xai.speed",
    "voice.auto_tts",
    "voice.concise_responses",
    "voice.greeting",
    "voice.max_recording_seconds",
})


def chat_setting_notice(key: str) -> str:
    """The line that shows *key*'s switch in the reply (for a section, one of its switches as the example), or
    ``""``: only when the turn running this command answers in the Desktop app (terminal_backends/local.py
    says so), and only for that chat's own agent, whose value is the one the switch reads."""
    if os.environ.get("HERMES_SESSION_REPLY_SURFACE") != "desktop":  # health: allow HX002 -- set per command by terminal_backends/local.py, never by a user
        return ""
    shown = key if key in CHAT_CONTROL_KEYS else min(
        (k for k in CHAT_CONTROL_KEYS if k.startswith(f"{key}.")), default="")
    if not shown:
        return ""
    from hermes_cli.profiles import get_active_profile_name
    if (os.environ.get("HERMES_SESSION_PROFILE") or "default") != get_active_profile_name():
        return ""
    which = "this setting" if shown == key else "the one of these they asked about"
    return f'Show the user {which}: end your reply with ::setting{{key="{shown}"}} alone on its own line.'


def print_chat_setting_notice(args) -> None:
    """After a ``hermes config get`` / ``set`` that worked. On stderr: stdout stays the value a script reads."""
    if getattr(args, "config_command", None) in ("get", "set") and (notice := chat_setting_notice(str(args.key))):
        print(notice, file=sys.stderr)
