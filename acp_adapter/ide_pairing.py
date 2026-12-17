"""The editor's half of terminal pairing (``/ide`` in an ACP chat); records: ``hermes_cli/ide_pairing``.

``/ide`` finds the terminals of this profile that ran ``/ide`` in exactly this chat's folder and,
for one offer, shows its code in a permission card: pairing happens only when the user confirms the
code matches the terminal's. With several offers the user names one (``/ide <code>``). Nothing ever
pairs without that step. Once paired, a prompt typed in this chat is not run here: its text (the
editor's selections included) is queued for the terminal's next turn, and only this window's
identity (a per-process token plus this chat's session id) can queue it. ``/ide`` again disconnects.
"""
from __future__ import annotations

import secrets
import uuid

import acp

from hermes_cli.ide_pairing import PairingRefused, confirm, offers_for, paired_with, revoke, send


def _identity(agent, session_id):
    token = getattr(agent, "_ide_window_token", None)
    if token is None:
        token = agent._ide_window_token = secrets.token_hex(16)
    return f"{token}:{session_id}"


async def _confirmed(agent, session_id, pairing):
    """The user's yes on the code card; a dismissal or a lost editor is a no."""
    from acp.schema import AllowedOutcome, PermissionOption
    if agent._conn is None:
        return False
    code = f"{pairing.code[:3]} {pairing.code[3:]}"
    card = acp.update_tool_call(
        f"ide-pair-{uuid.uuid4().hex[:12]}", title=f"Pair with the terminal showing code {code}?",
        kind="other", status="pending",
        content=[acp.tool_content(acp.text_block(
            f"A Hermes terminal in {pairing.cwd} is waiting to pair. Confirm only if it shows {code}. "
            "While paired, what you send here goes to that terminal instead of running in this chat."))],
        raw_input={"code": pairing.code, "cwd": pairing.cwd})
    options = [PermissionOption(option_id="allow_once", kind="allow_once", name="Pair"),
               PermissionOption(option_id="deny", kind="reject_once", name="Cancel")]
    response = await agent._ask_card(agent._editor_id(session_id), card, options)
    return isinstance(response.outcome, AllowedOutcome) and response.outcome.option_id == "allow_once"


async def ide_command(agent, session_id, _command, arg):
    """``/ide [code]``: pair this chat with a waiting terminal, or disconnect the current pairing."""
    identity = _identity(agent, session_id)
    current = paired_with(identity)
    if current is not None:
        revoke(current.session_id)
        return ("Disconnected from the terminal. Its conversation is unchanged; prompts here run in this "
                "chat again."), None
    info = await (await agent._client()).rpc("session.info", session_id=session_id)
    if not info.get("cwd"):
        return "/ide: this chat has no folder to match a terminal against.", None
    offers = offers_for(info["cwd"])
    code = arg.replace(" ", "")
    if code:
        offers = [o for o in offers if secrets.compare_digest(o.code, code)]
    if not offers:
        return ("/ide: no terminal in this folder is waiting to pair" + (" with that code" if code else "")
                + ". Run /ide in the Hermes terminal first (same folder, same profile)."), None
    if len(offers) > 1:
        return ("/ide: several terminals here are waiting to pair. Run /ide <code> with the code your "
                "terminal shows."), None
    if not code and not await _confirmed(agent, session_id, offers[0]):
        return "Not paired.", None
    try:
        paired = confirm(offers[0].session_id, offers[0].code, identity, info["cwd"])
    except PairingRefused as exc:
        return f"/ide: {exc}", None
    return (f"Paired with the terminal session {paired.session_id}. What you send here now joins your next "
            "message there. Run /ide again to disconnect."), None


async def forward_to_terminal(agent, held_id, session_id, text, attachments):
    """True when this chat is paired: *text* went to the terminal and the prompt ends here."""
    pairing = paired_with(_identity(agent, session_id))
    if pairing is None:
        return False
    try:
        send(pairing.session_id, _identity(agent, session_id), text or "")
        reply = "Sent to your paired terminal; it joins your next message there."
        if attachments:
            reply += " Images and files are not shared with the terminal, only text."
    except PairingRefused as exc:
        reply = f"Not sent: {exc} Run /ide to disconnect this chat."
    if agent._conn:
        await agent._conn.session_update(session_id=held_id, update=acp.update_agent_message_text(reply + "\n"))
    return True
