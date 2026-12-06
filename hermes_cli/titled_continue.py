"""``chat -c <title> --create-if-missing``: the session a missing title creates (#86794, #185).

``hermes_cli.main._resolve_continue_arg`` calls :func:`create_for_continue` once no session matches.
The gateway is the single writer of the new row, with the title recorded under user provenance so
auto-titling never overwrites it (``gateway_session_store.create_titled_session``).
"""
from __future__ import annotations

import logging
import sys
from typing import Optional

logger = logging.getLogger(__name__)


def refuse_tui_policy_flags(args) -> None:
    """``--tui -c <name> --create-if-missing`` creates the session with no policy and then resumes it, and
    a resume keeps the frozen policy: a typed policy flag would be silently lost, so exit 2."""
    from hermes_cli.launch_flags import typed_launch
    # ``-v`` only sets the TUI's tool-progress display, which holds on a resumed session too.
    typed = sorted(set(typed_launch(args)) - {"verbose"})
    if typed:
        flags = ", ".join("--" + name.replace("_", "-") for name in typed)
        print(f"Error: --create-if-missing with --tui cannot apply {flags} to the session it creates: drop "
              "them, or use the classic CLI (without --tui).", file=sys.stderr)
        sys.exit(2)


def create_titled_for_tui(title: str) -> Optional[str]:
    """Create a fresh titled session for the TUI. Programmatic callers (plugins, scripts) rely on
    ``--create-if-missing`` being deterministic: a failure is logged (``errors.log``: DB lock, I/O
    error, import error are otherwise invisible) and answered with None."""
    try:
        from hermes_cli.gateway_session_store import create_titled_session
        titled = create_titled_session(title)
        return titled.session_id if titled else None
    except Exception:
        logger.exception("Failed to create titled session %r", title)
        return None


def create_titled_for_cli(args, title: str) -> str:
    """Create the session through the owner with the typed policy flags. A title another caller created
    since the lookup is a resume, so a divergent flag is refused here (exit 2); any other failure exits 1."""
    from hermes_cli.gateway_chat import exit_on_resume_refusal
    from hermes_cli.gateway_client import GatewayClientError
    from hermes_cli.gateway_session_store import create_titled_session
    from hermes_cli.launch_flags import creation_launch, typed_launch
    try:
        return create_titled_session(title, typed_launch(args), creation=creation_launch(args)).session_id
    except GatewayClientError as exc:
        exit_on_resume_refusal(exc)
        print(f"No session found matching '{title}' and a new titled session could not be created: {exc}",
              file=sys.stderr)
        sys.exit(1)


def create_for_continue(args, title: str, *, use_tui: bool) -> Optional[str]:
    """The new session's id (the TUI answers None on failure; the classic CLI exits). The TUI resumes the
    id it created as a resume, which keeps the frozen policy, so a typed policy flag is refused for it."""
    if use_tui:
        refuse_tui_policy_flags(args)
        return create_titled_for_tui(title)
    return create_titled_for_cli(args, title)
