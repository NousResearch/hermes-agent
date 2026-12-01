"""Full-text view for the classic CLI dangerous-command approval panel.

The panel has a fixed row budget so the approve/deny choices always render, so a long command
or description cannot fit in it. Choosing "Show full command" prints both in full to the
scrollback above the app, where the terminal can scroll them, and the panel's truncation
markers point there.
"""

from __future__ import annotations

import unicodedata

from agent.i18n import t

# Invisible and combining characters (Unicode Cc/Cf/Mn/Me and U+FFFC; newline and tab kept) are
# shown as escapes: the scrollback parses ANSI, and an escape sequence, bidi override or stacked
# mark in the command could recolour, reorder or hide the very text the user is reviewing.
_INVISIBLE_CATEGORIES = frozenset({"Cc", "Cf", "Mn", "Me"})


def _escape_char(char: str) -> str:
    if char in "\n\t" or (char != "\ufffc" and unicodedata.category(char) not in _INVISIBLE_CATEGORIES):
        return char
    code = ord(char)
    return f"\\x{code:02x}" if code < 0x100 else f"\\u{code:04x}"


def _visible(text: str) -> str:
    return "".join(_escape_char(char) for char in text)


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
