"""An answer asked for privately stays with its asker, whichever process gives it.

An adapter whose ``reply_is_private(event)`` hook answers True holds the private lane of that message in its own
process (Slack: a slash command's response_url). The row says so from its admission on, never the lane itself, so a
later owner does not take it for an ordinary chat message and answer in the channel. It asks the adapter for another
lane to the same person (``private_reply_lane(event)``: a raw message for ``claim_admission_turn``, or None). Without
one the row does not run and nothing is sent: an unanswered command can be repeated, a public answer not taken back.
"""
import logging

from gateway.platforms.base_delivery_ledger import reply_is_private

logger = logging.getLogger(__name__)
_MARK = 'private_reply'


def mark_private(adapter, event, envelope):
    """Written for a private reply, and as False for an input without a message id: only that keeps it apart from a
    row an earlier version wrote. An ordinary message's redelivery keeps its fingerprint."""
    if not callable(getattr(adapter, 'reply_is_private', None)):
        return
    private = reply_is_private(adapter, event)
    if private or not event.message_id:
        envelope[_MARK] = private


def _asked_privately(adapter, payload):
    envelope = payload.get('native_text_v1')
    if envelope is None or not callable(getattr(adapter, 'reply_is_private', None)):
        return False
    if _MARK in envelope:
        return envelope[_MARK]
    # A row of an earlier version: of a person's inputs, only a slash command comes without a message id.
    event = envelope['event']
    return 'automation' not in envelope and not (event.get('message_id') or event.get('inherit_channel_pin'))


def bind_later_lane(adapter, payload, event):
    """Before *event*'s row is answered by a process that did not receive it: put the asker's lane on the event.
    False when the reply is private and the adapter has no lane left for it."""
    if not _asked_privately(adapter, payload):
        return True
    find = getattr(adapter, 'private_reply_lane', None)
    event._admission_raw = find(event) if callable(find) else None
    if event._admission_raw is None:
        logger.warning('A private command on %s: this process has no private way of its own to the asker',
                       getattr(adapter, 'name', type(adapter).__name__))
    return event._admission_raw is not None
