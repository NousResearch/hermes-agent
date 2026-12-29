"""Desktop's message reactions (``message.react``) on the owner's transcript.

The sidecar handler looked the session up in its own table, which never holds an authority
session, and the ``message.*`` namespace never falls back to it, so every reaction was rolled back
as "Could not react". The write is the same ``SessionDB.set_message_reaction`` (Tapback semantics,
rows of the session's visible resume lineage only), on the conversation's current physical session.

``display.message_reaction_triggers`` (default off) also routes the person's reaction on the agent's
message into the chat as an ordinary turn, as ``slack.reaction_triggers`` does. Every client reacts
through this one handler, so Desktop, the web app and mobile behave the same.
"""
from contextlib import nullcontext
from functools import partial
import logging
import uuid

from gateway.session_busy_controls import authorize
from gateway.session_queue_hold import carry, in_flight
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)

_EXCERPT_LIMIT = 2000  # a reaction needs the gist of its message, as on Slack
_FIELDS = frozenset({'session_id', 'profile', 'row_id', 'newest_role', 'emoji', 'author'})


def _parse(params):
    row_id, newest_role, emoji = params.get('row_id'), params.get('newest_role'), params.get('emoji')
    author = params.get('author') or 'user'
    if (set(params) - _FIELDS or (row_id is not None and type(row_id) is not int)
            or (row_id is None and newest_role not in {'user', 'assistant'})
            or (emoji is not None and (not isinstance(emoji, str) or not emoji.strip()))
            or author not in {'user', 'agent'}):
        raise AuthorityRefusal('invalid_params')
    return row_id, newest_role, emoji.strip() if emoji else None, author


def _plain(emoji):
    return str(emoji).replace('\ufe0f', '').strip()


def _triggers():
    """``None`` when off, an empty set for any emoji, else the listed ones."""
    from hermes_cli.config import load_config_readonly
    display = load_config_readonly().get('display')
    raw = display.get('message_reaction_triggers') if isinstance(display, dict) else None
    if isinstance(raw, str):
        raw = {'true': True, 'all': True, 'false': False}.get(raw.strip().lower(), raw.split(','))
    if isinstance(raw, (list, tuple, set)):
        return {_plain(item) for item in raw if _plain(item)} or None
    return set() if raw is True else None


def _starts_turn(triggers, emoji):
    return triggers is not None and emoji is not None and (not triggers or _plain(emoji) in triggers)


def _reaction(row, author):
    """*author*'s stored reaction on *row*, or ``None``."""
    stored = ((row.display_metadata or {}).get('reactions') or []) if row is not None else []
    return next((item for item in stored if item.get('author') == author), None)


def _write(store, target, row_id, newest_role, emoji, author):
    """``(row_id, its reactions, the row and *author*'s reaction on it before the write)``."""
    if row_id is None:
        row_id = store.messages.latest_row_id(target, role=newest_role)
        if row_id is None:
            return None, None, None, None
    row = store.messages.read_display_message(target, row_id)
    reactions = store.messages.set_reaction(target, row_id, emoji, author=author)
    if reactions is None:
        return row_id, None, None, None
    return row_id, [{'emoji': r.emoji, 'author': r.author, 'at': r.at, **({'seen': True} if r.seen else {})}
                    for r in reactions], row, _reaction(row, author)


def _request_id(row_id, at):
    # The moment the reaction was stored names its turn: a repeat of the same one cannot start a second.
    return f'reaction:{row_id}:{at}'


async def _withdraw(connection, ref, row_id, before):
    """Take back the turn of a cleared or changed reaction while it still waits for a busy agent."""
    from gateway.session_persistence import authority_persistence
    queued = await authority_persistence(connection.authority).aio.admissions.find(
        principal_id=connection.actor.subject, session_id=ref.session_id,
        request_id=_request_id(row_id, before['at']))
    if queued is not None and queued.status == 'queued':
        await connection.authority.cancel_or_claimed(connection.actor, ref, queued.admission_id)


async def _route(connection, ref, row_id, row, before, after, *, triggers, live, stops, arrival_id):
    """The person's reaction on the agent's message, as the turn a typed reply to it would be."""
    from gateway.session_inbox import continue_if_inbox
    from session_rules.turns import flatten_message_text
    if triggers is None or row is None or row.role != 'assistant':
        return
    if before is not None:
        await _withdraw(connection, ref, row_id, before)
    if after is None or not _starts_turn(triggers, after['emoji']):
        return
    excerpt = flatten_message_text(row.content).strip()[:_EXCERPT_LIMIT]
    params = {'submission_id': _request_id(row_id, after['at']), 'text': after['emoji'],
              'api_text': f"reaction:added:{after['emoji']}",
              **({'reply_to': {'author': 'assistant', 'excerpt': excerpt, 'row_id': row_id}} if excerpt else {})}
    submission = connection.submission(ref, params, use_staged_images=False)
    await continue_if_inbox(connection, ref)  # a finished inbox run becomes this client's chat, once
    with in_flight(live, submission.request_id, connection.actor.subject):
        carry(live, arrival_id, submission.request_id)
        await connection.authority.submit(  # the flags a typed reply passes
            connection.actor, submission, queue_while_restarting=connection._operator is True, resumes_hold=True,
            stops=stops if connection.authority.sessions.get(ref.session_id) is live else None)


async def react(connection, ref, params):
    row_id, newest_role, emoji, author = _parse(params)
    authority = connection.authority
    if not ref.session_id or ref.session_id not in authority.sessions:
        raise AuthorityRefusal('not_found')
    authorize(connection, ref, params, 'session:submit')
    from gateway.session_ancillary import physical_target
    from gateway.session_persistence import authority_persistence
    from gateway.session_runtime_workers import tracked_write
    live = authority.sessions[ref.session_id]
    stops = live.hold_stops  # as the reaction arrived: a Stop during the waits below outranks its turn
    triggers = _triggers() if author == 'user' else None
    # Its turn's id comes from the stored reaction, so until then a Stop finds the turn under this one.
    arrival_id = f'reaction:{uuid.uuid4().hex}'
    # A reset or compression moves the conversation's rows onto a new physical session; the
    # reaction lineage check runs from that tip, as the sidecar's submit-row target did.
    target = physical_target(authority, ref)
    with (in_flight(live, arrival_id, connection.actor.subject) if _starts_turn(triggers, emoji) else nullcontext()):
        row_id, reactions, row, before = await tracked_write(authority, partial(
            _write, authority_persistence(authority), target, row_id, newest_role, emoji, author))
        if reactions is None:
            raise AuthorityRefusal('not_found')
        if author == 'user':
            try:
                await _route(connection, ref, row_id, row, before,
                             next((item for item in reactions if item['author'] == 'user'), None),
                             triggers=triggers, live=live, stops=stops, arrival_id=arrival_id)
            except AuthorityRefusal as refusal:  # the reaction itself is stored: only its turn was refused
                logger.warning('Reaction on message %s started no turn: %s', row_id, refusal.reason)
    return {'row_id': row_id, 'reactions': reactions}
