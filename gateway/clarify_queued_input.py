"""A message sent just before the agent asks a question (#177636).

It was admitted as the next turn, but that turn cannot start while this one waits for an answer: the
user is asked for what they already sent. So before a question goes out, the asker's own waiting text
moves into the running turn (``transfer_to_running``: the row is consumed, so it never runs again).
The question is not shown and not answered: the message was written before it, so the agent reads both
and decides whether to ask again. Approval prompts never come here.
"""
import asyncio
import logging

from gateway.session_contract import SessionRef
from gateway.session_queue_hold import holds_head, queue_order
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)

OWN_TURN = "own_turn"  # ``native_text_v1`` key of a turn a slash command asked for (``/queue``, ``/plan``)
NOTICE = ("The question was not shown: the user had already sent another message, which follows. "
          "Ask again only if it leaves the question open.")
_TAKE_TIMEOUT_S = 15  # no message is moved after this
_SETTLE_TIMEOUT_S = 45  # adds a transfer begun just before it, whose write waits up to 20 s for the store


def take_waiting_messages(turn) -> bool:
    """Agent thread, before a question is asked: True when waiting text moved into *turn*."""
    if turn._approval_owner is None:
        return False  # no durable queue behind this turn
    source, runner = turn._ctx.source, turn._runner
    mode = runner._effective_busy_input_mode(source)
    if mode == "queue" or (mode != "steer" and runner._effective_busy_text_mode(source) == "queue"):
        return False  # this user chose that a message waits for its own turn
    moved: list[str] = []
    moving = turn._schedule(_take(runner, *turn._approval_owner, moved), "Reading waiting messages failed to schedule")
    try:
        if moving is not None:
            moving.result(timeout=_SETTLE_TIMEOUT_S)
    except Exception:  # health: allow BLE001 -- the message it stopped at keeps its place in the queue
        logger.warning("Could not move every message waiting behind a question", exc_info=True)
    return bool(moved)  # what already joined the turn is read only once the question is out of the way


async def _take(runner, authority, session_id, generation, moved: list[str]) -> None:
    """Move the asker's waiting messages, in order, naming in *moved* each one the agent now holds."""
    from gateway.session_envelope import check_native_route, restore_native
    from gateway.session_queued_controls import transfer_to_running
    ref, live = SessionRef(authority.profile_id, session_id), authority.sessions.get(session_id)
    if live is None:
        return
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _TAKE_TIMEOUT_S
    rows = sorted(await asyncio.to_thread(authority._pending_rows, ref), key=queue_order)
    asker = next((row for row in rows if row["status"] == "started" and row["generation"] == generation), None)
    adapter = runner._adapter_for_source(live.source)
    for row in rows if asker is not None else ():
        if row["status"] != "queued":
            continue
        if loop.time() >= deadline or holds_head(live, row) or not _plain_followup(adapter, asker, row):
            break  # nothing overtakes a message that keeps its own turn
        try:
            async with asyncio.timeout_at(deadline):  # the check only: a transfer is never cut half way
                await check_native_route(runner, row["payload"], authority.physical_target(ref), live.source, adapter)
            text = runner._steer_text_with_origin(row["payload"]["text"], restore_native(row["payload"], runner))
            await transfer_to_running(authority, ref, row["admission_id"], text, generation=generation)
        except AuthorityRefusal as exc:
            logger.info("A waiting message keeps its own turn: %s", exc.reason)
            break
        finally:
            held_by, transfers = authority.steer_transfers.get(session_id, (None, {}))
            if held_by == generation and transfers.get(row["admission_id"]):
                moved.append(row["admission_id"])


def _plain_followup(adapter, asker, row) -> bool:
    """Text from the person this turn answers, to the same audience, that loses nothing by joining it."""
    from gateway.session_private_reply import asked_privately
    native, asking = row["payload"].get("native_text_v1"), asker["payload"].get("native_text_v1")
    if not native or not asking or "automation" in asking or row["principal_id"] != asker["principal_id"]:
        return False
    if not _sender(asking) or _sender(native) != _sender(asking):
        return False  # one principal is a whole group where Telegram observes it
    if row.get("intent") != "queue" or not row["payload"]["text"].strip() or row["payload"]["text"].startswith("/"):
        return False
    if any(key in native for key in (OWN_TURN, "automation", "media", "message_type", "moa_turn_v1", "webhook_delivery")):
        return False
    if native["event"].get("reply_to_text") or native["event"].get("channel_context"):
        return False  # a steer carries the words only, not what they quote
    return asked_privately(adapter, asker["payload"]) == asked_privately(adapter, row["payload"])


def _sender(native) -> str:
    """``MessageEvent.sender_id()`` of a stored message."""
    user_id = native["event"].get("user_id")
    return str((native["source"].get("user_id") if user_id is None else user_id) or "")
