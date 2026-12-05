"""Display-only notes for conversations owned by the standalone TUI / Desktop backend."""
from __future__ import annotations

import asyncio
import time
import uuid
from collections import deque
from pathlib import Path

from gateway.plugin_cards import RATE_LIMIT, model_line, validate
from hermes_cli.plugin_cards import _err
from hermes_constants import hermes_home_key
from persistence.core.errors import TurnLeaseLost
from persistence_assembly import open_persistence, profile_scope


def _matches_home(home, plugin_home):
    # A profile name may be a link. Refuse a repointed name even if its cached key still matches.
    return hermes_home_key(home) == str(plugin_home) and Path(home).resolve() == plugin_home


def _owned_session(server, key, plugin_home):
    launch = server._launch_home()
    with server._sessions_lock:
        return next(((sid, session) for sid, session in server._sessions.items()
                     if key in (session.get('session_key'), server._session_lookup_key(session))
                     and not (session.get('_finalized') or session.get('_closing') or session.get('lazy'))
                     and _matches_home(session.get('profile_home') or launch, plugin_home)), None)


def _queued_inputs(session):
    return [entry for entry in [session.get('queued_prompt'), *(session.get('queued_prompts') or ())] if entry]


def _publish(server, sid, session, card):
    transport = session.get('transport') or (server._stdio_transport if server._stdio_is_rpc_channel else None)
    if transport is not None:
        # Pin the fallback to THIS session's transport if close detaches the record during the emit.
        token = server.bind_transport(transport)
        try:
            server._emit('plugin.card', sid, card)
        finally:
            server.reset_transport(token)


def recover_stored_cards(store, key):
    """Recover only orphaned cards. A viewer opening this store beside a live owner leaves its FIFO alone."""
    from hermes_cli.active_sessions import active_session_liveness_guard
    from hermes_cli.plugin_cards import has_tui_card_host
    if not has_tui_card_host() or store is None or not store.messages.has_pending_plugin_cards(key):
        return False
    with active_session_liveness_guard(key, registry_home=store.scope.profile_dir) as leased:
        if leased or store.runtime.pending_ledger_status(key):
            return True
        try:
            store.messages.drain_plugin_cards(key)
        except TurnLeaseLost:
            return True
    return False


def drain_live_cards(session):
    """On the idle side of the history lock, before an input can claim the next turn."""
    from tui_gateway import server
    sid, home = session['_pending_plugin_cards']
    with server._session_profile_runtime_scope(session, hydrate_secrets=False), open_persistence(profile_scope(home=home)) as store:
        if server._ensure_active_session_slot(sid, session):
            return
        try:
            waiting = frozenset(entry['_plugin_card_barrier'] for entry in _queued_inputs(session) if '_plugin_card_barrier' in entry)
            events, pending = store.messages.drain_plugin_cards(server._session_lookup_key(session), waiting)
        except TurnLeaseLost:
            return  # a foreign turn still owns the transcript; leave its cards durable
        if not pending:
            session.pop('_pending_plugin_cards', None)
        for event in events:
            _publish(server, sid, session, event)


def _record(server, sid, session, home, card, text):
    key = server._session_lookup_key(session)
    with server._session_profile_runtime_scope(session, hydrate_secrets=False), open_persistence(profile_scope(home=home)) as store:
        row = store.sessions.get(key)
        if row is None or not row.message_count:
            return _err('no_conversation', 'the conversation has no committed turn to post into yet')
        if row.source == 'bot_room' or session.get('_hosted_room_task') or row.chat_type not in (None, '', 'dm', 'private'):
            return _err('group_not_allowed', 'cards go to private chats only')
        if refusal := server._ensure_active_session_slot(sid, session):
            return _err('refused', str(refusal))
        session['last_active'] = time.time()
        stamps = session.setdefault('_plugin_card_posts', {}).setdefault(card['plugin_id'], deque())
        now = time.monotonic()
        while stamps and now - stamps[0] > RATE_LIMIT[1]:
            stamps.popleft()
        busy = session.get('running') or session.get('queued_prompt')
        queued = _queued_inputs(session) if busy else []
        barriers = tuple(entry.get('_plugin_card_barrier') or uuid.uuid4().hex for entry in queued)
        if not session.get('running') and session.get('_pending_plugin_cards'):
            drain_live_cards(session)
        try:
            outcome = store.messages.record_plugin_card(key, model_line(card['plugin_id'], card['card_id']), text, card,
                existing_only=len(stamps) >= RATE_LIMIT[0], wait_for=barriers if busy else None)
        except TurnLeaseLost:
            return _err('refused', 'a turn owns the transcript')
        if outcome == 'missing':
            return _err('rate_limited', 'rate window is full')
        if outcome == 'conflict':
            return _err('card_conflict', 'this card id was posted with different content')
        if outcome != 'duplicate':
            stamps.append(now)
            if outcome == 'pending':
                session['_pending_plugin_cards'] = (sid, home)
                for entry, barrier in zip(queued, barriers):
                    entry['_plugin_card_barrier'] = barrier
            else:
                _publish(server, sid, session, {**card, 'text': text})
        return {'ok': True, 'card_id': card['card_id'], 'status': 'duplicate' if outcome == 'duplicate' else 'queued'}


def post_session_card(raw, *, session_key, plugin_home, plugin_id):
    """Return None only for a route this backend does not hold, so its gateway can still answer."""
    from tui_gateway import server
    matched = _owned_session(server, session_key, plugin_home)
    if matched is None:
        return None
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        return _err('on_event_loop', 'use await ctx.apost_card(...) on the backend event loop')
    card, detail = validate(raw, plugin_id)
    if card is None:
        return _err('invalid_card', detail)
    text = card.pop('text')
    sid, session = matched
    with session['history_lock']:
        if session.get('_closing') or session.get('_finalized') or server._sessions.get(sid) is not session:
            return _err('no_conversation', 'the target session closed')
        return _record(server, sid, session, plugin_home, card, text)
