"""Full-text view for the classic CLI dangerous-command approval panel.

The panel has a fixed row budget so the approve/deny choices always render, so a long command
or description cannot fit in it. Choosing "Show full command" prints both in full to the
scrollback above the app, where the terminal can scroll them, and the panel's truncation
markers point there.
"""

from __future__ import annotations

import re

from agent.i18n import t

# C0/C1 controls (newline and tab kept) are shown as \\xNN: the scrollback parses ANSI, so a raw
# escape in the command could recolour, hide or overwrite the very text the user is reviewing.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def _visible(text: str) -> str:
    return _CONTROL_CHARS.sub(lambda match: f"\\x{ord(match.group()):02x}", text)


def print_full_approval_text(command: str, description: str) -> None:
    """Print the complete command and description above the app for review."""
    from cli import _BOLD, _RST, _cprint

    parts = [f"\n{_BOLD}{t('cli.tui.approval_title')}{_RST}", _visible(command)]
    if description:
        parts.extend(["", _visible(description)])
    _cprint("\n".join(parts))


def command_overflow_marker(state: dict) -> str:
    """Marker for a command cut to the panel's row budget."""
    if state.get("show_full"):
        return t("cli.tui.approval_command_truncated")
    if "view" in state.get("choices", ()):
        return t("cli.tui.approval_choose_full", label=t("cli.tui.approval_view"))
    return t("cli.tui.detail_truncated")


def description_overflow_marker(state: dict) -> str:
    """Marker for a description cut to the panel's row budget."""
    if state.get("show_full"):
        return t("cli.tui.approval_description_printed_above")
    if "view" in state.get("choices", ()):
        return t("cli.tui.approval_choose_full", label=t("cli.tui.approval_view"))
    return t("cli.tui.approval_description_truncated")
