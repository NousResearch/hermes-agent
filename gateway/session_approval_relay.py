"""Where an approval prompt goes when a local producer turn raises it and nobody attached can answer.

A producer admission into a local chat (a peer's ``peer run`` / ``peer dm`` into the Bot Chat, another
bot's DM, a plugin injection, a heartbeat) publishes its approval prompt to the chat's viewers only.
With no viewer holding ``session:approve`` attached, ``LocalSessionAdapter`` acknowledges it silently
and the turn would wait out ``approvals.timeout`` for an answer that cannot come. So the prompt goes as
a button card to the OWNING profile's own Telegram home (never another profile's bot), keyed on this
chat's request so a tap answers exactly it under the usual approver rules
(``gateway.approval_actor``). Without a deliverable card the notifier raises and the gate fails closed
at once (``notify_failed``): the clarify rule (``LocalSessionAdapter._unanswerable_clarify``) for
approvals. A viewer's own turn keeps waiting for its author, as clarify does.
"""
from __future__ import annotations

import logging

from gateway import config as gateway_config
from gateway.config import Platform
from gateway.delivery import resolve_delivery_transport
from gateway.platforms.base_exec_approval import ea_default_reason_text
from gateway.run_turn_progress import local_viewer_turn
from gateway.run_turn_runner import TurnRunner
from gateway.session_authorities import served_profile_name
from gateway.session_ingress import admission_author
from gateway.session_local import unattended_producer_turn
from gateway.session_persistence import authority_persistence
from gateway.turn_context import TurnContext

logger = logging.getLogger(__name__)


def relay_unwatched_approval(turn, approval_data: dict) -> None:
    """Show *turn*'s prompt where someone can answer it, or raise so the gate fails closed now.
    A no-op unless the turn is a local producer admission with no ``session:approve`` viewer."""
    authority, session_id, _generation = turn._approval_owner
    if not local_viewer_turn(turn) or not unattended_producer_turn(authority, session_id, "session:approve"):
        return
    if not _card_to_profile_home(turn, authority, session_id, approval_data):
        raise RuntimeError("Approval notification unavailable: no viewer is attached to this chat and this "
                           "profile has no Telegram home channel that showed an approval card")


def _profile_telegram_home(runner, authority):
    """``(adapter, home)`` of the Telegram bot and home channel the authority's OWN profile serves,
    else None. A secondary profile never borrows the primary's bot (``_handoff_resolve_scope`` rule);
    a relay-fronted Telegram is left out (this off-turn card path is unproven there), so it fails closed."""
    name = served_profile_name(authority.profile_id)
    if name == (getattr(runner, "_primary_profile_name", None) or "default"):
        config, adapters = runner.config, runner._primary_adapters()
    else:
        adapters = runner._profile_adapters_map().get(name)
        if not adapters:
            return None
        # The turn runs under its owning profile's scope (``session_ingress._execution_scope``).
        config = gateway_config.load_gateway_config()
    transport = resolve_delivery_transport(Platform.TELEGRAM, config, adapters)
    home = config.get_home_channel(Platform.TELEGRAM)
    if transport is None or transport.is_relay or home is None or not home.chat_id:
        return None
    return transport.adapter, home


def _labelled(authority, session_id, approval_data: dict) -> dict:
    """The prompt with its origin in front of the reason (the chat's title and the turn's author),
    so the card is not mistaken for a request of the home chat's own conversation."""
    record = authority_persistence(authority).sessions.get(session_id)
    author = admission_author.get() or {}
    origin = " · ".join(str(part) for part in (getattr(record, "title", None) or session_id,
                                               author.get("name") or author.get("id")) if part)
    return {**approval_data, "description": f"{origin}: {approval_data.get('description') or ea_default_reason_text()}"}


def _card_to_profile_home(turn, authority, session_id, approval_data: dict) -> bool:
    """Render the prompt as a button card in the owning profile's Telegram home, keyed on this
    chat's session key and request id. False when there is no such home or the card did not go out."""
    target = _profile_telegram_home(turn._runner, authority)
    if target is None:
        return False
    adapter, home = target
    ctx = turn._ctx
    # The ``approval_transport`` presenter shape: an off-turn origin, so the card, its delivery
    # receipt and its timeout notice follow the home chat while the request stays this chat's.
    origin = TurnContext(
        session_key=ctx.session_key, session_id=ctx.session_id, _loop_for_step=ctx._loop_for_step,
        _status_chat_id=str(home.chat_id),
        _status_thread_metadata={"thread_id": home.thread_id} if home.thread_id else {},
        _status_adapter_pinned=adapter, _run_still_current=lambda: True)
    presenter = TurnRunner.__new__(TurnRunner)
    presenter._runner, presenter._ctx = turn._runner, origin
    try:
        presenter._render_approval_sync(_labelled(authority, session_id, approval_data),
                                        background=True, cards_only=True)
    except Exception as exc:  # health: allow BLE001 -- any undelivered card fails the prompt closed
        logger.warning("Approval card to the profile's Telegram home was not delivered (request_id=%s, %s)",
                       approval_data.get("request_id"), type(exc).__name__)
        return False
    return True
