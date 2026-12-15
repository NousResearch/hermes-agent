"""The Inbox (``cron/inbox.py``) on the canonical gateway: list, mark-read, and continuing an item.

``inbox.list`` / ``inbox.read`` / ``inbox.review`` read and write the owning profile's store only, like
every session method; read state is the session's own ``last_read_at`` watermark, so a second client (the
mobile app) sees the same unread items.

Reviewing is a decision separate from reading: opening a result marks it read, while ``Reviewed`` /
``Reopen`` set ``REVIEW`` (``{reviewed, revision, at}``) beside the marker. Each write names the revision
it was decided on, so a duplicate tap or a stale client's reopen is reported (``applied: false``) instead
of undoing a newer decision, and a result filed again keeps its decision (the marker is rewritten, the
review key is not).

The listing reads every kept result (``RETAINED_MAX``) in ONE indexed query, so the unread and
needs-review counts cover all of them, not a newest window, and an old unread result is reached by the
``unread`` filter or by walking ``before`` cursors (delivery time + run id, a total order: a result
filed mid-walk lands above the cursor and never repeats a row, and a removed one leaves no gap).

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
import json
import threading
import time
from dataclasses import asdict, replace
from functools import partial

from persistence.core.errors import AuthorityRefusal

from cron.inbox import INBOX_MARKER
from gateway.session_persistence import authority_persistence
from hermes_cli.dashboard_auth.ws_tickets import INTERNAL_PROVIDER

# Creation labels whose clients may continue an inbox item (``SURFACES`` key -> continues).
CONTINUE_SOURCES = frozenset({'gui'})
LIST_LIMIT, LIST_MAX = 50, 200
# The kept results a listing reads and counts: one indexed walk over the marked rows, newest first.
RETAINED_MAX = 2000
# Stamped once an item was continued: its open row is then a chat, not a run still executing.
CONTINUED = 'cron_inbox_continued'
# The review decision beside the marker: ``{reviewed, revision, at}``.
REVIEW = 'cron_inbox_review'
FILTERS = {'all': lambda item: True, 'unread': lambda item: item['unread'],
           'needs_review': lambda item: item['needs_review']}
# One gateway owns a home (multiplex-only), so a process lock makes a review's read-check-write atomic.
_REVIEW_LOCK = threading.Lock()


def handlers(connection):
    return {'inbox.list': partial(list_items, connection), 'inbox.read': partial(mark_read, connection),
            'inbox.review': partial(review, connection)}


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


def _row_item(row):
    """The Inbox item of a kept marked row (``KeyedSessionRow``), or None when the marker is malformed."""
    config = dict(row.model_config or {})
    if not isinstance(marker := config.get(INBOX_MARKER), dict):
        return None
    # Unread means a result not yet seen. A continued item is the user's own chat now: its turns move
    # the watermark's activity past the read time, which must not re-badge the Inbox; only an explicit
    # mark-unread (``set_read(False)`` writes the 0 watermark) does.
    continued = bool(config.get(CONTINUED))
    if continued:
        unread = row.last_read_at == 0
    else:
        unread = row.last_read_at is not None and row.last_active > row.last_read_at
    stored_review = config.get(REVIEW)
    decision = stored_review if isinstance(stored_review, dict) else {}
    running = row.ended_at is None and not continued
    reviewed = bool(decision.get('reviewed'))
    return {'session_id': str(row.session_id), 'job_id': str(marker.get('job_id') or ''),
            'job_name': str(marker.get('job_name') or marker.get('job_id') or ''),
            'delivered_at': float(marker.get('delivered_at') or 0), 'preview': str(marker.get('preview') or ''),
            'unread': unread, 'running': running, 'archived': row.archived, 'reviewed': reviewed,
            'review_revision': int(decision.get('revision') or 0), 'needs_review': not running and not reviewed}


def _cursor(row):
    return f'{row.order_at!r}:{row.session_id}'


def _parse_cursor(cursor):
    started, sep, session_id = str(cursor).partition(':')
    try:
        if not sep or not session_id:
            raise ValueError(cursor)
        return float(started), session_id
    except ValueError:
        raise AuthorityRefusal('invalid_params', field='before', detail='not a cursor from inbox.list') from None


def _kept(store):
    rows = store.sessions.recent_model_config_key_rows(INBOX_MARKER, RETAINED_MAX, 'delivered_at')
    return [(row, item) for row in rows if (item := _row_item(row)) is not None]


def _item(store, session_id):
    return next((item for _row, item in _kept(store) if item['session_id'] == str(session_id)), None)


def _list(store, limit, before=None, wanted='all'):
    """A page of kept results newest first, after *before*, matching *wanted*, and counts over them all."""
    kept = _kept(store)
    after = _parse_cursor(before) if before is not None else None
    matching = [(row, item) for row, item in kept if FILTERS[wanted](item)
                and (after is None or (row.order_at, str(row.session_id)) < after)]
    page = matching[:limit]
    return {'items': [item for _row, item in page],
            'unread_count': sum(item['unread'] for _row, item in kept),
            'needs_review_count': sum(item['needs_review'] for _row, item in kept),
            'retained_count': len(kept),
            'next_cursor': _cursor(page[-1][0]) if len(matching) > limit else None}


async def list_items(connection, ref, params):
    if 'session:read' not in connection.actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    limit = params.get('limit', LIST_LIMIT)
    if type(limit) is not int or not 1 <= limit <= LIST_MAX:
        raise AuthorityRefusal('invalid_params', field='limit', detail=f'must be an integer 1..{LIST_MAX}')
    wanted, before = params.get('filter') or 'all', params.get('before')
    if wanted not in FILTERS:
        raise AuthorityRefusal('invalid_params', field='filter', detail=f'one of {", ".join(FILTERS)}')
    return await asyncio.to_thread(_list, authority_persistence(connection.authority), limit, before, wanted)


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


def _review(store, session_id, reviewed, revision):
    with _REVIEW_LOCK:
        item = _item(store, session_id)
        if item is None:
            raise AuthorityRefusal('not_found')
        if item['running']:
            raise AuthorityRefusal('session_busy', field='session_id', detail='a running result cannot be reviewed')
        current = item['review_revision']
        # A decision made on an older revision, or one that changes nothing, is reported, never applied:
        # a duplicate Reviewed or a stale client's Reopen cannot undo a newer decision.
        if revision != current or reviewed == item['reviewed']:
            return {'session_id': session_id, 'reviewed': item['reviewed'], 'revision': current, 'applied': False}
        store.sessions.patch_model_config_at_tip(
            session_id, {REVIEW: {'reviewed': reviewed, 'revision': current + 1, 'at': time.time()}})
        return {'session_id': session_id, 'reviewed': reviewed, 'revision': current + 1, 'applied': True}


async def review(connection, ref, params):
    """Mark a finished result Reviewed (or reopen it as Needs review), decided on *revision*."""
    if 'session:control' not in connection.actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    reviewed, revision = params.get('reviewed'), params.get('revision')
    if not isinstance(params.get('session_id'), str) or type(reviewed) is not bool \
            or type(revision) is not int or revision < 0:
        raise AuthorityRefusal('invalid_params')
    return await asyncio.to_thread(_review, authority_persistence(connection.authority),
                                   params['session_id'], reviewed, revision)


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
