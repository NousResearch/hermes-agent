"""An answer asked for privately stays with its asker, whichever process gives it.

An adapter whose ``reply_is_private(event)`` hook answers True holds the private lane of that message in its own
process (Slack: a slash command's response_url). The row says so from its admission on, never the lane itself, so a
later owner does not take it for an ordinary chat message and answer in the channel. It asks the adapter for another
lane to the same person (``private_reply_lane(event)``: a raw message for ``claim_admission_turn``, or None). Without
one the row does not run and nothing is sent: an unanswered command can be repeated, a public answer not taken back.

What the turn leaves for later belongs to its answer: a background process that ends or prints a watched line, a
subagent's result, a hook that wakes the chat. The work names the asker when it starts (``private_asker``, stored as
``private_to`` beside its route), and the row or notice it makes later carries the same mark. Work that has a schedule
or a board of its own (/goal, /loop, /heartbeat, cron jobs, Kanban cards) is not such a result and posts where it
always did. Nothing is kept on the session: the next message is judged by itself.
"""
import logging

from gateway.platforms.base_delivery_ledger import reply_is_private
from persistence.core.errors import AuthorityRefusal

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


def private_asker():
    """The user id the running turn answers privately, '' for any other turn or outside one."""
    from gateway.session_context import _SESSION_TURN_EVENT
    event = _SESSION_TURN_EVENT.get()
    if event is None:
        return ''
    from gateway.run import _gateway_runner_ref
    runner = _gateway_runner_ref()
    if not reply_is_private(runner and runner._delivery_adapter_for(event.source), event):
        return ''
    return str(event.source.user_id or 'unknown')  # nobody has this id: such a result finds no lane, never the chat


def resumed_private_turn(route, asker):
    """The turn event an automatic subagent resume binds: the work stays *asker*'s across the resume."""
    if not asker:
        return None
    from gateway.config import Platform
    from gateway.platforms.event import MessageEvent
    from gateway.session import SessionSource
    source = SessionSource(platform=Platform(route['platform']), chat_id=route['chat_id'], user_id=asker)
    return MessageEvent(text='', source=source, _reply_private=True)


def result_asker(payload):
    """Whom a queued result is for, '' when it is for the chat: results of two audiences never share a turn."""
    envelope = payload.get('native_text_v1') or {}
    return str(envelope['source'].get('user_id') or '') if envelope.get(_MARK) else ''


def mark_private_result(envelope, asker):
    """*envelope* answers work that *asker*'s private turn started. It runs on the asker's own source."""
    if asker:
        if str(envelope['source'].get('user_id') or '') != asker:
            raise AuthorityRefusal('not_found')
        envelope[_MARK] = True


async def send_result_notice(adapter, source, asker, chat_id, text, *, metadata=None):
    """Send a notice that has no turn of its own: to *asker* only when it is about their private turn's work."""
    if not asker:
        await adapter.send(chat_id, text, metadata=metadata)
        return
    from gateway.platforms.event import MessageEvent
    from gateway.session_identity import replace_source
    event = MessageEvent(text='', source=replace_source(source, user_id=asker), internal=True)
    find = getattr(adapter, 'private_reply_lane', None)
    raw = find(event) if callable(find) else None
    if raw is None:
        logger.warning('A notice for one person only was not sent: no private way to them')
        return
    with adapter.claim_admission_turn(event, raw):
        await adapter.send(chat_id, text, metadata=metadata)


def asked_privately(adapter, payload):
    """Whether *payload*'s answer is for its asker only."""
    envelope = payload.get('native_text_v1')
    if envelope is None or not callable(getattr(adapter, 'reply_is_private', None)):
        return False
    if _MARK in envelope:
        return envelope[_MARK]
    # A row of an earlier version: of a person's inputs, only a slash command comes without a message id. Its
    # adapter decides by the text, as at arrival; without a verdict it is private.
    event = envelope['event']
    if 'automation' in envelope or event.get('message_id') or event.get('inherit_channel_pin'):
        return False
    judge = getattr(adapter, 'queued_text_is_private', None)
    return 'moa_turn_v1' in envelope or not callable(judge) or judge(payload['text'])


def bind_later_lane(adapter, payload, event):
    """Before *event*'s row is answered by a process that did not receive it: put the asker's lane on the event.
    False when the reply is private and the adapter has no lane left for it."""
    if not asked_privately(adapter, payload):
        return True
    find = getattr(adapter, 'private_reply_lane', None)
    event._admission_raw = find(event) if callable(find) else None
    if event._admission_raw is None:
        logger.warning('A private command on %s: this process has no private way of its own to the asker',
                       getattr(adapter, 'name', type(adapter).__name__))
    return event._admission_raw is not None
