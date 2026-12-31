"""A message a person types into a scheduled job's chat continues in an ordinary new chat.

A fire owns its chat: ``session_cron.execute`` runs the job only for the exact frozen
``{cron_job, extra_prompt, request_id}`` it admitted, and ``session_cron.refuses_input`` names
everything else. A person answering the job's brief is not that fire, but refusing them strands the
output they were answering, so their turn FORKS: a new ordinary local chat, seeded with the
transcript they were looking at, where their text runs as a normal turn. The job is never re-run, and
its chat keeps a pointer to where the message went.
"""
import asyncio
from dataclasses import dataclass, replace
from functools import partial
import logging
import uuid
import weakref

from gateway.session_operator import is_viewer_input
from persistence.authority.vocabulary import CRON_PRINCIPAL_ID
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)

# Owner -> {(session id, request id): ReplyClient} for the replies ``note_reply_client`` recorded and no
# claim has taken yet. Per owner object, so a successor owner starts with none. A reply cancelled before
# its claim never pops its record; the oldest go first past ``_MAX_REPLY_CLIENTS``.
_REPLY_CLIENTS = weakref.WeakKeyDictionary()
_MAX_REPLY_CLIENTS = 256

# What a person's own prompt commits: its text, the owner's note of who was authorized, and per-turn
# facts the fork's admission can carry. An allowlist, so a turn marked ``finite``, ``unattended`` or
# ``hermes_launched`` (no person is waiting on it, and a fork would drop the mark that limits it), one
# with attachments (their bytes belong to THIS admission) and any envelope added later keep the card.
_REPLY_FIELDS = frozenset({'text', 'local_operator_v1', 'surface_v1', 'display_v1', 'cli_turn_v1'})
# Every current client sends ``clarify_batch``. A turn author, a goal resume or an opening screenshot
# belongs to the conversation it was sent to.
_REPLY_TURN_FIELDS = frozenset({'clarify_batch', 'api_text', 'model_override'})


@dataclass(frozen=True, slots=True)
class ReplyClient:
    """What the gateway verified about the connection that typed a reply: its actor, the creation label
    of its chats, the launch proofs its own ``session.create`` passes (``session_controls``), and the
    connection itself, weakly (a closed one is gone by the claim)."""
    actor: object
    source: str
    client_local: bool
    desktop_local: bool
    connection: weakref.ref


def note_reply_client(connection, ref, request_id):
    """At ``prompt.submit``, record who may continue a reply typed into a scheduled job's chat.

    Only the submitting connection knows the client, so the claim that forks the reply reads this
    record. The surfaces that may continue a run are an Inbox run's (``session_inbox.CONTINUE_SOURCES``,
    decided by ``continuing_surface``): the CLI and TUI cannot follow a reply into a new chat, so they
    record nothing and keep the read-only card. So does a reply whose record a restart forgot.
    """
    from gateway.session_cron import _local_cron_policy
    from gateway.session_inbox import CONTINUE_SOURCES, continuing_surface
    authority = connection.authority
    if _local_cron_policy(authority, getattr(authority.sessions.get(ref.session_id), 'source', None)) is None:
        return
    source = continuing_surface(connection.actor, connection.transport)
    if source not in CONTINUE_SOURCES:
        return
    clients = _REPLY_CLIENTS.setdefault(authority, {})
    clients[(ref.session_id, request_id)] = ReplyClient(
        connection.actor, source, bool(getattr(connection, 'native_owner', False)),
        bool(getattr(connection.transport, 'desktop_local', False)), weakref.ref(connection))
    while len(clients) > _MAX_REPLY_CLIENTS:
        clients.pop(next(iter(clients)))


def reply_payload(row):
    """The ``prompt.submit`` payload that sends *row*'s message to another chat, or None when the row is
    not a person answering the brief (the job's own retry, a producer's wake, hidden machine text)."""
    payload = row['payload']
    display, turn = payload.get('display_v1') or {}, payload.get('cli_turn_v1') or {}
    if (row['principal_id'] == CRON_PRINCIPAL_ID or not is_viewer_input(row) or set(payload) - _REPLY_FIELDS
            or set(turn) - _REPLY_TURN_FIELDS or display.get('kind') or not payload['text'].strip()):
        return None
    # Each committed envelope holds its submit fields under their wire names (``restore_surface``).
    return {'text': payload['text'], **(payload.get('surface_v1') or {}), **display, **turn}


def _launch_params(source, data):
    """The ``session.create`` request the fork is minted with: an ordinary chat of the client that
    typed, in the job's folder. Nothing cron runs in it. A folder that no longer exists is still named,
    so creation refuses it rather than putting the reply in the profile's default project."""
    params = {'request_id': uuid.uuid4().hex, 'source': source}
    if workdir := str((data.get('cron_job') or {}).get('workdir') or ''):
        params['cwd'] = workdir
    return params


def _about_a_reply(message):
    """A row an earlier reply left in the job's chat (its pointer, or its read-only card): about that
    chat, not part of the brief the person is answering."""
    from gateway.session_cron import CRON_SESSION_READ_ONLY_SURFACE
    metadata = message.get('display_metadata') or {}
    return ('continued_session_id' in metadata
            or (metadata.get('error_surface') or {}).get('code') == CRON_SESSION_READ_ONLY_SURFACE['code'])


def seed_transcript(authority, session_id, parent_session_id):
    """Copy the job chat's transcript into the fork with the row copy ``/branch`` uses, keeping each
    row's display kind as the TUI branch copy does: hidden scaffolding stays hidden, and a failed fire's
    card stays a card instead of reading as something the assistant said.

    Read from this profile's own store and WITHOUT alternation repair, which would fold an earlier
    reply's pointer into the message next to it; the fork's own replay repairs what it loads.
    """
    from gateway.session_persistence import authority_persistence
    from gateway.session_viewer_close import _physical_target
    from gateway.slash_commands_session import _branch_message
    from persistence.conversation.messages import ConversationRequest
    messages = authority_persistence(authority).messages
    history = [message.as_openai_message() for message in messages.read_conversation(
        _physical_target(authority, parent_session_id), ConversationRequest())]
    messages.append_batch(session_id, [
        replace(_branch_message(message), display_kind=message.get('display_kind'),
                display_metadata=message.get('display_metadata'))
        for message in history if not _about_a_reply(message)], chunk_rows=500)


def _commit_and_seed(authority, staged, parent_session_id):
    """Worker-thread half: create the chat, then seed it with what the person was reading."""
    from gateway.session_local import commit_local_session
    from gateway.session_persistence import authority_persistence
    commit_local_session(authority_persistence(authority), epoch=authority.epoch, receipt=staged)
    seed_transcript(authority, staged['session_id'], parent_session_id)


def _inbox_run(authority, session_id):
    """Whether *session_id* is a run the Inbox filed (``cron.inbox.INBOX_MARKER``).

    ``session_inbox`` has its own policy for continuing one (in place, once, for one client surface),
    so an inbox run keeps the card and that path rather than getting a fork beside it.
    """
    from cron.inbox import INBOX_MARKER
    from gateway.session_persistence import authority_persistence
    from gateway.session_viewer_close import _physical_target
    row = authority_persistence(authority).sessions.get(_physical_target(authority, session_id))
    return row is not None and isinstance((row.model_config or {}).get(INBOX_MARKER), dict)


# ``fork``'s answer for a reply the person stopped before it was admitted anywhere.
STOPPED = object()


def _stopped(authority, ref, row):
    """Whether a Stop (``SessionAuthority.interrupt``) was accepted for *row*'s turn. Nothing in this
    turn adopts an agent, so its latch stays where interrupt left it until the turn settles."""
    return row['generation'] in (authority.pending_stops.get(ref.session_id),
                                 authority.delivered_stops.get(ref.session_id))


async def fork(authority, ref, row, data):
    """Continue *row*'s message in a new ordinary chat seeded from *ref*'s transcript.

    Returns the new ``SessionRef``; ``STOPPED`` when the person stopped the turn first (before the
    copy, or during it: the chat then holds the copy and nothing runs in it); or None when the row
    does not fork (the caller then keeps the read-only refusal). It only creates and admits; the
    caller settles the original admission.
    """
    client = _REPLY_CLIENTS.get(authority, {}).pop((ref.session_id, row['request_id']), None)
    payload = reply_payload(row)
    if (client is None or payload is None or client.actor.subject != row['principal_id']
            or await asyncio.to_thread(_inbox_run, authority, ref.session_id)):
        return None
    if _stopped(authority, ref, row):
        return STOPPED
    from gateway.session_authorities import owner_scope
    from gateway.session_contract import Submission
    from gateway.session_local import stage_local_session
    from gateway.session_local_recovery import restore_local_session
    from gateway.session_runtime_workers import tracked_write
    with owner_scope(authority):  # the profile's config and launch route, never the launch profile's
        staged = stage_local_session(authority, client.actor, _launch_params(client.source, data),
                                     client_local=client.client_local, desktop_local=client.desktop_local)
    await tracked_write(authority, partial(_commit_and_seed, authority, staged, ref.session_id))
    forked = restore_local_session(authority, staged['session_id'])
    opened = await _open_for(client, forked)
    if _stopped(authority, ref, row):  # a Stop during the copy or the open
        await _hand_back(client, forked, opened)
        return STOPPED
    receipt = await authority.submit(client.actor, Submission(uuid.uuid4().hex, forked, payload, 'queue'))
    if _stopped(authority, ref, row) and await _carry_stop(authority, client.actor, forked, receipt.admission_id):
        await _hand_back(client, forked, opened)
        return STOPPED
    return forked


def _live(connection):
    """Whether *connection* is still open: its close (``AuthorityConnection._release``) drops its
    transport from the owner's event routes."""
    return connection.authority.events.get(connection.actor.transport_id) is connection.transport


async def _open_for(client, forked):
    """Open the new chat on the connection that typed the reply before anything runs there, as that
    client's own ``session.create`` does: a question the first turn asks then reaches its window
    instead of finding no viewer. Returns the subscription it opened, or None.

    A connection that closes before or during the open has torn down without this attachment, so it
    is handed back here; else the chat would count as watched by a window that is gone. A failed open
    costs only the open; the reply runs either way."""
    connection = client.connection()
    if connection is None:
        return None
    try:
        await connection.resume(forked, {'omit_messages': True})
    except Exception:  # health: allow BLE001 -- the reply still runs; only its first question may find no viewer
        logger.warning('Could not open the continued chat %s for its client', forked.session_id, exc_info=True)
        return None
    opened = connection.subscriptions.get(forked.session_id)
    if not _live(connection):
        await _hand_back(client, forked, opened)
        return None
    return opened


async def _hand_back(client, forked, subscription):
    """Drop the viewer ``_open_for`` attached to a chat its window will not show (a stopped reply, a
    closed connection), as a dropped socket's teardown does: the owner then sees the chat unwatched
    and arms its orphan close."""
    connection = client.connection()
    if connection is None or subscription is None:
        return
    if connection.subscriptions.get(forked.session_id) == subscription:
        del connection.subscriptions[forked.session_id]
    try:
        await connection.authority.detach(connection.actor, subscription, orphaned=True)
    except AuthorityRefusal:  # already detached (the session closed or was evicted)
        pass


async def _carry_stop(authority, actor, forked, admission_id):
    """A Stop that landed while the reply was being admitted: withdraw it from the new chat, or stop it
    there if its turn already started. False when that failed, so the caller points at the chat where
    the reply may still run rather than reporting it stopped."""
    try:
        started = await authority.cancel_or_claimed(actor, forked, admission_id)
        if started is not None:
            await authority.interrupt(actor, forked, started['generation'])
        return True
    except AuthorityRefusal:
        logger.warning('Stop for continued chat %s not carried over', forked.session_id, exc_info=True)
        return False


def _note_pointer(authority, ref, row, text, forked):
    """Record the pointer in the job chat's own transcript: a completed turn persists no rows of its
    own, so a reopened job chat would otherwise show nothing about the message that left it."""
    from gateway.session_persistence import authority_persistence
    from gateway.session_viewer_close import _physical_target
    authority_persistence(authority).messages.append_completion_note(
        _physical_target(authority, ref.session_id), row['admission_id'], text,
        'internal_notification', {'continued_session_id': forked.session_id})


async def continue_elsewhere(authority, ref, row, data):
    """Settle a row a job's chat must not run: fork it, else the read-only card.

    ``(text, captured_result)``: the caller stores the result as this admission's and returns the text.
    """
    from agent.i18n import t
    from gateway.session_cron import CRON_SESSION_READ_ONLY_SURFACE
    from gateway.session_runtime_workers import tracked_write
    try:
        forked = await fork(authority, ref, row, data)
    except Exception:  # health: allow BLE001 -- a chat this owner cannot mint still owes the row the card
        logger.warning('Reply fork for admission %s failed; settling read-only', row['admission_id'], exc_info=True)
        forked = None
    if forked is STOPPED:
        return '', {'final_response': '', 'messages': [], 'interrupted': True, 'completed': False}
    if forked is None:
        text = t('gateway.errors.cron_session_read_only')
        return text, {'final_response': '', 'messages': [], 'failed': True, 'completed': False,
                      'error': text, 'error_surface': dict(CRON_SESSION_READ_ONLY_SURFACE)}
    text = t('gateway.errors.cron_session_continued')
    try:
        await tracked_write(authority, partial(_note_pointer, authority, ref, row, text, forked))
    except Exception:  # health: allow BLE001 -- the message already runs in the fork; the pointer is history only
        logger.warning('Cron reply pointer for admission %s not written', row['admission_id'], exc_info=True)
    return text, {'final_response': text, 'messages': [], 'failed': False, 'completed': True,
                  'continued_session_id': forked.session_id}
