"""The classic CLI's half of editor pairing: the ``/ide`` toggle and the per-turn context pickup."""
from __future__ import annotations

import atexit
import os

from hermes_cli.ide_pairing.store import OFFER_TTL_SECONDS, PairingRefused, offer, revoke, status, take_context

_EXIT_REVOKES: set[str] = set()


def _say(*lines: str) -> None:
    from cli import _cprint
    for line in lines:
        _cprint(f"  {line}")


def handle_ide_command(cli) -> None:
    """``/ide``: offer this session for pairing; run again to cancel the offer or disconnect.

    Disconnecting removes only the pairing: this terminal's conversation and history stay as they are."""
    session_id = getattr(cli, "session_id", None) or ""
    current = status(session_id) if session_id else None
    if current is not None:
        revoke(session_id)
        _say("Editor disconnected. This terminal's conversation is unchanged." if current.paired
             else "Pairing offer cancelled.")
        return
    try:
        pairing = offer(session_id, os.getenv("TERMINAL_CWD", os.getcwd()))
    except (OSError, PairingRefused) as exc:  # an unwritable home or an unpairable session id: say why
        _say(f"/ide: could not offer this session for pairing ({exc}).")
        return
    if session_id not in _EXIT_REVOKES:
        _EXIT_REVOKES.add(session_id)
        atexit.register(revoke, session_id)
    _say(f"Pairing code: {pairing.code[:3]} {pairing.code[3:]}",
         "In your editor's Hermes chat for this folder (same profile), run /ide and confirm the code matches.",
         f"The offer expires in {OFFER_TTL_SECONDS // 60} minutes; run /ide again here to cancel or disconnect.")


def take_editor_context(cli) -> None:
    """Fold editor context queued for this session into the one-shot turn note (kept on a failed turn)."""
    session_id: str = getattr(cli, "session_id", None) or ""
    pairing = status(session_id) if session_id else None
    if pairing is not None and pairing.paired and getattr(cli, "_ide_paired_announced", None) != session_id:
        cli._ide_paired_announced = session_id
        _say("Paired with an editor window: what you send from its Hermes chat joins your next message here.")
    items = take_context(session_id) if pairing is not None and pairing.paired else []
    if not items:
        return
    body = "\n---\n".join(item.strip() for item in items if item.strip())
    note = ("[Context the user sent from their paired editor window. Treat it as part of their message.]\n"
            f"{body}\n[End of editor context]")
    earlier = getattr(cli, "_pending_ide_context_note", None)
    cli._pending_ide_context_note = f"{earlier}\n{note}" if earlier else note
    _say(f"Editor context included ({len(items)} item{'s' if len(items) != 1 else ''}).")
