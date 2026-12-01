"""Full-text view for the classic CLI dangerous-command approval panel.

The panel has a fixed row budget so the approve/deny choices always render, so a long command
or description cannot fit in it. Choosing "Show full command" prints both in full to the
scrollback above the app, where the terminal can scroll them, and the panel's truncation
markers point there.
"""

from __future__ import annotations

from agent.i18n import t
from agent.redact_approval_display import sanitize_command_for_display


def print_full_approval_text(command: str, description: str) -> None:
    """Print the complete command and description above the app for review."""
    from cli import _BOLD, _RST, _cprint

    # The same display sanitizer as every approval surface: the scrollback parses ANSI, so a raw
    # escape, bidi override or invisible character could recolour, reorder or hide the text.
    parts = [f"\n{_BOLD}{t('cli.tui.approval_title')}{_RST}", sanitize_command_for_display(command)]
    if description:
        parts.extend(["", sanitize_command_for_display(description)])
    _cprint("\n".join(parts))


def fit_rows(lines: list, budget: int, marker: str, wrap, width: int, *, keep_one: bool) -> list:
    """Cut wrapped *lines* to *budget* rows ending with the wrapped *marker*, whose real row count
    is reserved. ``keep_one`` (the command) always keeps a content row even past the budget; a
    marker with no room beside that row is omitted rather than pushing the choices off the panel.
    Without ``keep_one`` (the description) text that cannot carry its marker is dropped whole, so a
    cut is never shown as if it were complete."""
    if len(lines) <= budget:
        return lines
    marker_rows = wrap(marker, width)
    keep = budget - len(marker_rows)
    if keep < int(keep_one):
        return lines[:max(1, budget)] if keep_one else []
    return lines[:keep] + marker_rows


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
