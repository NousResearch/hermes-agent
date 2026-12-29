"""The question ``skills.guard_dangerous_official: ask`` puts between the scan report and the install prompt."""

import sys
from collections.abc import Callable

from rich.console import Console


def _can_ask(skip_confirm: bool) -> bool:
    """A person sees the findings and can answer: a piped ``yes`` or a redirected report is neither."""
    try:
        return bool(not skip_confirm and sys.stdin and sys.stdout and sys.stdin.isatty() and sys.stdout.isatty())
    except ValueError:  # a closed stream
        return False


def settle_ask(c: Console, allowed: bool | None, name: str, skip_confirm: bool,
               confirm: Callable[..., bool]) -> bool | None:
    """Turn the scan policy's "ask" (None) into an answer: True accepted, None declined, False when nobody
    can answer here. A settled policy passes through."""
    if allowed is not None:
        return allowed
    if not _can_ask(skip_confirm):
        return False
    return True if confirm(c, f"\n[bold red]The security scan calls '{name}' dangerous.[/] Accept the findings listed above?",
                           cancel="[dim]Installation cancelled.[/]\n") else None


def official_refusal(findings: str, identifier: str) -> str:
    """Why an official skill was not installed. The reason and the way past it are the last line: the connect card
    and the TUI show only that one. It names the full command, as ``skills update --force`` keeps the scan's verdict."""
    return (f"the security scan found {findings} in '{identifier}' (listed above). To read the skill without "
            f"installing, run `hermes skills inspect {identifier}`.\n"
            f"Stopped by skills.guard_dangerous_official. To install anyway, run `hermes skills install {identifier} --force`.")
