"""Copy for a slash command the CLI cannot run: says nothing was sent and why, or suggests a near-miss."""

from __future__ import annotations

import difflib
from collections.abc import Iterable

from agent.i18n import t


def unknown_command_lines(typed: str, known: Iterable[str]) -> tuple[str, str]:
    """(lead line, pointer line) for a slash token with no handler.

    ``known`` holds names WITH the leading slash (``hermes_cli.commands.COMMANDS`` keys plus skill
    commands). A close match (typo) becomes ``Did you mean /model?``; prefix expansion already ran
    before this, so only fuzzy matches are considered here.
    """
    from agent.skill_commands import revoked_command_notice
    base = typed.split()[0] if typed.split() else typed
    if notice := revoked_command_notice(base):
        return notice, t("cli.command.type_help")
    close = difflib.get_close_matches(base, list(known), n=1, cutoff=0.6)
    hint = " " + t("cli.command.did_you_mean_one", suggestion=close[0]) if close else ""
    return (t("cli.command.unknown_nothing_sent", command=base, hint=hint), t("cli.command.type_help"))


def messaging_only_line(name: str) -> str:
    """A registry command whose only handler is the messaging gateway's (``gateway_only``): it is a
    real command, so name where it runs instead of fuzzy-suggesting a different one (``/pause`` was
    answered "Did you mean /paste?") or prefix-expanding into one (``/platform`` ran ``/platforms``)."""
    return t("cli.command.messaging_only", command=f"/{name}")
