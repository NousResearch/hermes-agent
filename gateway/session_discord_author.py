"""Process-local human author of a newly committed native Discord turn.

This is not an admission gate, a serialized origin, or a permission grant. Trusted
in-process plugin code can use it alongside its own actor and destination policy.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import json
from time import monotonic, time
from typing import TYPE_CHECKING
from weakref import ref

if TYPE_CHECKING:
    from gateway.platforms.event import MessageEvent

_TTL = 300
_MAX_PENDING = 256



def _route(event):
    source = event.source
    if (source.platform.value != 'discord' or source.is_bot or source.delivered_via_upstream_relay
            or event.internal or not event.allow_gateway_control or event.turn_origin() is not None
            or not event.message_id or source.message_id != event.message_id
            or not source.user_id or source.user_id != event.sender_id()):
        return None
    return (source.user_id, source.chat_id, source.scope_id, source.thread_id, source.parent_chat_id,
            event.message_id)


def observe(adapter, event, message):
    """Called only by the direct Discord message path after its existing gates."""
    route = _route(event)
    if route is None or getattr(message.author, 'bot', None) is not False:
        return
    created = getattr(message, 'created_at', None)
    if not isinstance(created, datetime) or created.tzinfo is None:
        return
    age = time() - created.timestamp()
    if not 0 <= age < _TTL:
        return
    if (route[0] != str(message.author.id) or route[1] != str(message.channel.id)
            or route[2] != (str(message.guild.id) if message.guild else None)
            or route[-1] != str(message.id)):
        return
    event._discord_author_observation = (ref(event), ref(adapter), route, event.text, monotonic() + _TTL - age)


def capture(runner, event):
    """An observation must still be on the same, unmerged native callback event."""
    observed = getattr(event, '_discord_author_observation', None)
    if observed is None:
        return None
    from gateway.session_ingress_context import _callback
    callback = _callback.get()
    original, adapter, route, text, deadline = observed
    if (original() is not event or route != _route(event) or text != event.text or monotonic() >= deadline
            or callback is None or callback[0] is not runner or callback[1] is not event):
        return None
    owner = runner._transport_owner(event.source)
    if owner is not None and owner[0] is adapter():
        return route, event.source.profile or '', deadline
    return None


def _digest(payload):
    return sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).digest()


def committed(authority, session_ref, row, observation):
    """Forward only a *new* ledger commit; no observer or raw message goes to disk."""
    route, profile, deadline = observation
    if row['status'] != 'queued' or monotonic() >= deadline:
        return
    pending = getattr(authority, '_discord_authors', None)
    if pending is None:
        pending = authority._discord_authors = {}
    if len(pending) >= _MAX_PENDING:
        pending.pop(next(iter(pending)))  # pressure fails closed, never affects admission
    pending[row['admission_id']] = (session_ref, route, profile, deadline, _digest(row['payload']))


def admitted(authority, session_ref, row, observation):
    created = row.pop('_new_native_commit', False)
    if created and observation is not None and 'provenance' in row['payload']['native_text_v1']:
        committed(authority, session_ref, row, observation)


def observe_text(adapter, event, message, *, recovered, msg_type):
    from gateway.platforms.event import MessageType
    if not recovered and msg_type == MessageType.TEXT and not event.source.is_bot:
        observe(adapter, event, message)


def take(authority, session_ref, row):
    proof = getattr(authority, '_discord_authors', {}).pop(row['admission_id'], None)
    if proof is None or row['status'] != 'started':
        return None
    owner, route, profile, deadline, digest = proof
    if owner == session_ref and monotonic() < deadline and _digest(row['payload']) == digest:
        return route, profile, deadline
    return None


@dataclass
class _TurnAuthor:
    event: 'MessageEvent'
    proof: tuple
    scope: object
    active: bool = True


_active: ContextVar[_TurnAuthor | None] = ContextVar('native_discord_turn_author', default=None)


@contextmanager
def executing(event, proof):
    from hermes_scope import TurnScope, current_scope
    scope = current_scope()
    lease = None
    if proof is not None and isinstance(scope, TurnScope):
        route, profile, _ = proof
        if route == _route(event) and profile == (event.source.profile or ''):
            lease = _TurnAuthor(event, proof, scope)
    token = _active.set(lease)
    try:
        yield
    finally:
        if lease is not None:
            lease.active = False  # revoke even a copy held by a worker after this turn unwinds
        _active.reset(token)


def current_author():
    """Return the authenticated author ID of the current turn, or None. Never an env fallback."""
    from gateway.session_context import _SESSION_TURN_EVENT, bound_session_env
    from hermes_cli.plugin_session import fork_origin, in_delegated_child
    from hermes_scope import current_scope

    lease = _active.get()
    if (lease is None or not lease.active or lease.event is not _SESSION_TURN_EVENT.get()
            or lease.scope is not current_scope() or bound_session_env('HERMES_CRON_SESSION')
            or fork_origin() or in_delegated_child(include_subprocesses=True)):
        return None
    route, profile, deadline = lease.proof
    actor, chat, guild, thread, parent, message = route
    if (monotonic() >= deadline or _route(lease.event) != route
            or (lease.event.source.profile or '') != profile):
        return None
    expected = {'PLATFORM': 'discord', 'ACTOR_ID': actor, 'USER_ID': actor, 'CHAT_ID': chat,
                'SCOPE_ID': guild or '', 'THREAD_ID': thread or '', 'PARENT_CHAT_ID': parent or '',
                'PROFILE': profile, 'MESSAGE_ID': message}
    if any(bound_session_env('HERMES_SESSION_' + key) != value for key, value in expected.items()):
        return None
    return actor
