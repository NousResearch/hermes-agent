"""The Inbox (``cron/inbox.py``) on the canonical gateway: list, mark-read, and continuing an item.

``inbox.list`` / ``inbox.read`` read and write the owning profile's store only, like every session
method; read state is the session's own ``last_read_at`` watermark, so a second client (the mobile app)
sees the same unread items.

Continuing: a message typed into a FINISHED inbox run is no longer refused ``cron_session_read_only``.
On that first continuation the run's frozen cron policy is re-resolved ONCE as a fresh interactive
session of the continuing client's own surface (``build_policy`` with that source: its toolsets via
``_resolve_toolsets`` / ``platform_toolsets``, its platform and so its platform hint), committed as the
session's next policy generation, and the stored system prompt and ``tools[]`` pin are cleared so the
next turn builds them for that surface. That is the one deliberate prompt-cache break; afterwards the
session is an ordinary chat of that surface and stays byte-stable. A run still executing stays read-only.

Which surfaces may continue an item is ``CONTINUE_SOURCES``, keyed by creation label. The surface itself
is derived only from facts the gateway established (``continuing_surface``, from #154913's
``branch_surface`` by @Doueen), never from request parameters, so a new client (mobile) gets its own
toolset and hint by adding its label here and in ``gateway.session_policy.SURFACES``.
"""
import asyncio
import contextlib
import json
from dataclasses import asdict, replace
from functools import partial

from persistence.conversation.sessions import TitleConflict
from persistence.core.errors import AuthorityRefusal

from cron.inbox import INBOX_MARKER
from gateway.session_persistence import authority_persistence
from hermes_cli.dashboard_auth.ws_tickets import INTERNAL_PROVIDER

# Creation labels whose clients may continue an inbox item (``SURFACES`` key -> continues).
CONTINUE_SOURCES = frozenset({'gui'})
LIST_LIMIT, LIST_MAX = 50, 200
# Stamped once an item was continued: its open row is then a chat, not a run still executing.
CONTINUED = 'cron_inbox_continued'
# Beside the marker: the chat each keep action made from the item (``{'save': id, 'follow_up': id}``).
KEPT = 'cron_inbox_kept'
KEEP_KINDS = frozenset({'save', 'follow_up'})


def handlers(connection):
    return {'inbox.list': partial(list_items, connection), 'inbox.read': partial(mark_read, connection),
            'inbox.keep': partial(keep, connection)}


def continuing_surface(actor, transport):
    """The creation label of the client continuing an item, from what the gateway verified: the Desktop's
    own declaration on a native ticket (``transport.desktop_local``), else the operator capability of a
    dashboard-listener socket (the Web app and a remote Desktop run the Desktop renderer). A native
    ticket without the Desktop's declaration is the CLI or TUI: it holds the operator capability too,
    so that capability alone never makes it ``gui``. The one native ticket that is a renderer's is the
    one the dashboard minted to relay a signed-in client's chat (``relayed_login``, from the ticket's
    grant): that client reached the dashboard's listener, as above."""
    if getattr(transport, 'desktop_local', False):
        return 'gui'
    identity = getattr(transport, 'auth_identity', None) or {}
    # A native ticket is the CLI/TUI here (the Desktop said ``desktop_local``); the server-internal
    # credential is the dashboard's embedded TUI child. Both hold the operator capability.
    native = identity.get('native_bootstrap') is True and identity.get('relayed_login') is not True
    terminal = native or identity.get('provider') == INTERNAL_PROVIDER
    return 'gui' if not terminal and 'session:operator' in getattr(actor, 'capabilities', ()) else 'cli'


def _item(store, session_id):
    record = store.sessions.get(session_id)
    if record is None or not isinstance(marker := (record.model_config or {}).get(INBOX_MARKER), dict):
        return None
    summary = store.sessions.summary(session_id, compact_rows=True)
    # Unread means a result not yet seen. A continued item is the user's own chat now: its turns move
    # the watermark's activity past the read time, which must not re-badge the Inbox; only an explicit
    # mark-unread (``set_read(False)`` writes the 0 watermark) does.
    continued = bool((record.model_config or {}).get(CONTINUED))
    unread = record.last_read_at == 0 if continued else bool(summary is not None and summary.unread)
    return {'session_id': str(session_id), 'job_id': str(marker.get('job_id') or ''),
            'job_name': str(marker.get('job_name') or marker.get('job_id') or ''),
            'delivered_at': float(marker.get('delivered_at') or 0), 'preview': str(marker.get('preview') or ''),
            'unread': unread, 'running': record.ended_at is None and not continued,
            'kept': _live_kept(store, record)}


def _live_kept(store, record):
    """The item's kept chats that still exist (a deleted one is simply no longer kept)."""
    kept = (record.model_config or {}).get(KEPT)
    if not isinstance(kept, dict):
        return {}
    return {kind: chat for kind, chat in kept.items()
            if kind in KEEP_KINDS and isinstance(chat, str) and store.sessions.get(chat) is not None}


def _list(store, limit):
    # One bounded query returns the newest LIST_MAX live marked ids (the partial index
    # ``idx_sessions_model_config_key_live`` makes it a walk over the marked rows, not a scan of every
    # session, and a compressed root never appears: its continuation child carries the marker). Reading
    # an item costs two more queries, so only the newest LIST_MAX are read; the unread badge counts that
    # window. The page is its newest *limit* by delivery time.
    ids = store.sessions.recent_model_config_key_ids(INBOX_MARKER, LIST_MAX)
    items = [item for sid in ids if (item := _item(store, sid)) is not None]
    items.sort(key=lambda item: item['delivered_at'], reverse=True)
    return {'items': items[:limit], 'unread_count': sum(item['unread'] for item in items)}


async def list_items(connection, ref, params):
    if 'session:read' not in connection.actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    limit = params.get('limit', LIST_LIMIT)
    if type(limit) is not int or not 1 <= limit <= LIST_MAX:
        raise AuthorityRefusal('invalid_params', field='limit', detail=f'must be an integer 1..{LIST_MAX}')
    return await asyncio.to_thread(_list, authority_persistence(connection.authority), limit)


def _mark(store, session_id, read):
    if _item(store, session_id) is None:
        raise AuthorityRefusal('not_found')
    store.sessions.set_read(session_id, read)
    return {'session_id': session_id, 'unread': not read}


async def mark_read(connection, ref, params):
    if 'session:control' not in connection.actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    read = params.get('read', True)
    if not isinstance(params.get('session_id'), str) or type(read) is not bool:
        raise AuthorityRefusal('invalid_params')
    return await asyncio.to_thread(_mark, authority_persistence(connection.authority), params['session_id'], read)


def _issued_text(store, session_id):
    """The text the run issued: its last assistant reply (a run with no reply falls back to the preview)."""
    for message in reversed(store.messages.read_conversation(session_id)):
        if message.role == 'assistant' and isinstance(message.content, str) and message.content.strip():
            return message.content.strip()
    return ''


def _snapshot(store, item, kind, chat_id):
    """Fill a keep chat once: a title and the issued text with its source reference, then record it on
    the item. Only the item's issued text is copied (no tool output, no prompt); the run is untouched."""
    from datetime import UTC, datetime
    from persistence.conversation.messages import NewMessage
    if not store.messages.read_conversation(chat_id):
        text = _issued_text(store, item['session_id']) or item['preview']
        issued = datetime.fromtimestamp(item["delivered_at"], UTC).strftime('%Y-%m-%d %H:%M UTC')
        source = f"*From the Inbox: {item['job_name']}, issued {issued} (run {item['session_id']}).*"
        store.messages.append(chat_id, NewMessage(role='assistant', content=f'{source}\n\n{text}'))
        title = f"{item['job_name'][:60]} · {issued[:10]}" + (' · follow-up' if kind == 'follow_up' else '')
        with contextlib.suppress(TitleConflict):  # a same-day namesake keeps its title; this one stays untitled
            store.sessions.set_title(chat_id, title)
    kept = {**_live_kept(store, store.sessions.get(item['session_id'])), kind: chat_id}
    store.sessions.patch_model_config_at_tip(item['session_id'], {KEPT: kept})


async def keep(connection, ref, params):
    """Save an item as a chat, or open a follow-up chat on it: at most one chat per (item, kind). An
    existing one is adopted before anything is created, and a retry reuses the same creation request."""
    caps = connection.actor.capabilities
    if 'session:read' not in caps or 'session:create' not in caps:
        raise AuthorityRefusal('permission_denied')
    session_id, kind = params.get('session_id'), params.get('kind')
    if not isinstance(session_id, str) or kind not in KEEP_KINDS:
        raise AuthorityRefusal('invalid_params', field='kind', detail='session_id and kind save|follow_up')
    authority = connection.authority
    store = authority_persistence(authority)
    lock = getattr(authority, '_inbox_keep_lock', None)
    if lock is None:
        lock = authority._inbox_keep_lock = asyncio.Lock()
    async with lock:
        item = await asyncio.to_thread(_item, store, session_id)
        if item is None:
            raise AuthorityRefusal('not_found')
        if item['running']:
            raise AuthorityRefusal('invalid_params', field='session_id', detail='the run has not finished')
        if chat := item['kept'].get(kind):
            return {'session_id': session_id, 'kind': kind, 'chat_id': chat, 'created': False}
        from gateway.session_local import commit_local_session, stage_local_session
        from gateway.session_runtime_workers import tracked_write
        request = {'source': continuing_surface(connection.actor, connection.transport),
                   'request_id': f'inbox-keep:{kind}:{session_id}'}
        staged = stage_local_session(authority, connection.actor, request,
                                     client_local=getattr(connection, 'native_owner', False),
                                     desktop_local=getattr(connection.transport, 'desktop_local', False))
        if isinstance(staged, dict):
            await tracked_write(authority, partial(commit_local_session, store, epoch=authority.epoch, receipt=staged))
            chat = staged['session_id']
        else:
            chat = staged.session_id
        await tracked_write(authority, partial(_snapshot, store, item, kind, chat))
    return {'session_id': session_id, 'kind': kind, 'chat_id': chat, 'created': True}


def _continuable(store, session_id):
    """``(owner, stored policy, generation)`` of a finished inbox run still on its cron policy, else None.
    Compression splits the run: the policy receipt stays on the lineage root (the admission identity),
    while the marker and the finished state are the live tip's, so a reply through either id reads both."""
    lineage = store.lineage.lineage(session_id)
    owner = lineage[0] if lineage else session_id
    record = store.sessions.get(store.lineage.tip(owner) or owner)
    if record is None or record.ended_at is None or not isinstance((record.model_config or {}).get(INBOX_MARKER), dict):
        return None
    stored = store.bindings.receipt(owner).policy
    if stored.get('source') != 'cron':
        return None
    return owner, stored, store.sessions.get(owner).runtime_generation


def _interactive_policy(authority, session_id, stored, surface, desktop_local):
    """A fresh chat's launch policy for *surface*, in the run's folder (``stage_local_session``'s rules)."""
    from gateway.run import _resolve_gateway_model
    from gateway.session_local import load_profile_config, profile_env_scope
    from gateway.session_policy import LOCAL_DESKTOP_CHAT, bind_launch_key, build_policy
    home = authority_persistence(authority).scope.profile_dir
    with profile_env_scope(home):
        config = load_profile_config(home)
    private = {}
    policy = build_policy({'source': surface, 'cwd': stored['cwd']}, config, private_secrets=private)
    if policy.model is None:
        policy = replace(policy, model=_resolve_gateway_model(policy.config()) or None)
    if desktop_local and surface == 'gui':
        policy = replace(policy, config_json=json.dumps({**json.loads(policy.config_json), LOCAL_DESKTOP_CHAT: True}))
    return bind_launch_key(authority, session_id, policy, None, config_secrets=private)


def _clear_prompt_snapshot(store, session_id):
    """The cron surface's stored prompt and tools[] pin (the next turn builds both for the new surface)
    and the continued mark. Idempotent, and written BEFORE the policy commit: a stop between the two
    leaves the policy ``cron``, so the next reply finds the item continuable and finishes the job."""
    target = store.bindings.receipt(session_id).current_target
    store.sessions.update_system_prompt(target, None)
    store.sessions.update_tool_pin(target, None)
    store.sessions.patch_model_config_at_tip(session_id, {CONTINUED: True})  # beside the marker


async def continue_if_inbox(connection, ref):
    """Before a submit: re-resolve a finished inbox run as the continuing client's chat, once."""
    authority = connection.authority
    store = authority_persistence(authority)
    found = await asyncio.to_thread(_continuable, store, ref.session_id)
    if found is None:
        return
    surface = continuing_surface(connection.actor, connection.transport)
    if surface not in CONTINUE_SOURCES:
        return  # the run keeps its read-only refusal on a surface that may not continue it
    owner, stored, generation = found
    from gateway.session_authorities import owner_scope
    from gateway.session_policy_refresh import _publish
    from gateway.session_runtime_workers import tracked_write
    with owner_scope(authority):
        policy = await asyncio.to_thread(_interactive_policy, authority, owner, stored, surface,
                                         getattr(connection.transport, 'desktop_local', False))
    await asyncio.to_thread(_clear_prompt_snapshot, store, owner)
    try:
        await tracked_write(authority, partial(store.runtime.commit_refreshed_policy, authority.epoch,
                                               session_id=owner, old=stored, new=asdict(policy),
                                               generation=generation),
                            then=lambda _generation: _publish(authority, ref))
    except AuthorityRefusal as refusal:
        # Two first replies at once: the other one converted it, and this message is admitted after it.
        if refusal.reason != 'revision_conflict' or await asyncio.to_thread(_continuable, store, ref.session_id):
            raise
