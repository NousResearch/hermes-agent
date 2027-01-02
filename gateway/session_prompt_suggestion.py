"""Next-prompt suggestions for the viewers of an authority session (``agent/prompt_suggestion.py``).

When the FIFO drain finds nothing left to claim after a turn, :func:`offer_after_idle` spends that
turn's capture on one prediction request off the event loop, and the answer is published to the
session's viewers as ``prompt.suggestion`` ``{text, turn_id}``. ``turn_id`` is the finished turn's
``message.start`` identity, so a composer can tell which turn the suggestion follows.

The anchor is ``SessionEvents.settled_turn``: the settled turn's ``(generation, TurnSegments)``,
recorded by its settlement and voided by the next claim. Publication is one ``event_stream.lock``
hold that checks the anchor is still current: ``_stamp_claim`` voids it under that lock while it
publishes the next turn's ``message.start``, so a suggestion is either on the wire before that frame
(and every viewer drops it there) or never published. A prediction that finishes after a newer turn
started, even one that has settled since, is discarded.
"""

from __future__ import annotations

import logging
import threading

from agent.prompt_suggestion import note_published, predict, take_capture

logger = logging.getLogger(__name__)


def retire_or_offer_at_idle(authority, ref, live) -> None:
    """The drain's idle exit: what its other chats wait for, then retire the session when it is due, else
    offer its last turn's next-prompt suggestion off-loop."""
    from gateway.session_chat_messages import chat_idle
    from gateway.session_retirement import retire_at_idle
    chat_idle(authority, ref)
    if not retire_at_idle(authority, ref, live):
        offer_after_idle(authority, ref, live)


def offer_after_idle(authority, ref, live) -> None:
    """Start the idle session's prediction for its last turn, if that turn left a capture. Never
    blocks the drain and never raises into it."""
    try:
        agent = authority.agent(ref)
    except Exception:  # health: allow BLE001 -- no resident agent here (managed worker, evicted): nothing to offer
        logger.debug("prompt suggestion: no agent for %s", ref.session_id, exc_info=True)
        return
    try:
        capture = take_capture(agent) if agent is not None else None
        if capture is None:
            return
        anchor = live.event_stream.settled_turn  # None once a newer claim stamped
        if anchor is None or not live.event_stream.fanout.has_transports():
            return

        def run():
            try:
                text = capture.context.copy().run(predict, capture)
                if text:
                    publish_suggestion(authority, ref.session_id, live, anchor, text, capture)
            except Exception:  # health: allow BLE001 -- best effort on a daemon thread
                logger.warning("prompt suggestion for %s failed", ref.session_id, exc_info=True)

        threading.Thread(  # health: allow HX012 -- the request runs in the turn's captured context
            target=run, name=f"prompt-suggestion-{ref.session_id[:12]}", daemon=True).start()
    except Exception:  # health: allow BLE001 -- a suggestion is optional; the drain must go on
        logger.warning("prompt suggestion for %s not started", ref.session_id, exc_info=True)


def publish_suggestion(authority, session_id, live, anchor, text, capture=None) -> bool:
    """Publish ``text`` for the turn ``anchor`` names, only while the session is still idle on that
    turn: it is still the last settled turn (the next claim voids ``settled_turn``, so nothing has
    been claimed since) and the session was not retired. A published one is recorded on the
    agent under the same lock, before any next turn can start, to score it against that turn."""
    with live.event_stream.lock:
        if authority.sessions.get(session_id) is not live or live.event_stream.settled_turn is not anchor:
            return False
        published = bool(live.event_stream.publish(
            session_id, {"text": text, "turn_id": anchor[1].turn_id}, event_type="prompt.suggestion"))
        if published and capture is not None:
            note_published(capture, text)
        return published
