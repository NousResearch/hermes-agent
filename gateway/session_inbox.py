"""The Inbox (``cron/inbox.py``) on the canonical gateway: list, mark-read, and continuing an item.

``inbox.list`` / ``inbox.read`` / ``inbox.review`` read and write the owning profile's store only, like
every session method; read state is the session's own ``last_read_at`` watermark, so a second client (the
mobile app) sees the same unread items.

Reviewing is a decision separate from reading: opening a result marks it read, while ``Reviewed`` /
``Reopen`` set ``REVIEW`` (``{reviewed, revision, at}``) beside the marker. Each write names the revision
it was decided on, so a duplicate tap or a stale client's reopen is reported (``applied: false``) instead
of undoing a newer decision, and a result filed again keeps its decision (the marker is rewritten, the
review key is not).

Reading has its own revision (``READ``: ``{revision, at}``), bumped by every applied ``inbox.read``. A
receipt names the ``read_revision`` the client displayed, so a delayed receipt cannot clear a mark-unread
another client made after it: read then unread again leaves the same visible ``unread`` with a newer
revision (an ABA a boolean compare misses). A client that names no revision (an older one) still applies.

Every filed result stays listed until its session is deleted: a page is one store read (``marker_listing``
walks a delivery-time index from the cursor and stops at the page), its filter runs in that read, and
the unread and needs-review counts are one aggregate over every live result, so none ages out behind a
newest window. An old unread result is reached by the ``unread`` filter or by walking ``before``
cursors (delivery time + run id, a total order: a result filed mid-walk lands above the cursor and never
repeats a row, and a removed one leaves no gap).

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

from persistence.conversation.sessions import READ_STATE_KEY, MarkerListingQuery
from persistence.core.errors import AuthorityRefusal

from cron.inbox import INBOX_MARKER
from gateway.session_persistence import authority_persistence
from hermes_cli.dashboard_auth.ws_tickets import INTERNAL_PROVIDER

# Creation labels whose clients may continue an inbox item (``SURFACES`` key -> continues).
CONTINUE_SOURCES = frozenset({'gui'})
LIST_LIMIT, LIST_MAX = 50, 200
# Stamped once an item was continued: its open row is then a chat, not a run still executing.
CONTINUED = 'cron_inbox_continued'
# The review decision beside the marker: ``{reviewed, revision, at}``.
REVIEW = 'cron_inbox_review'
# The read-state revision beside the marker: ``{revision, at}``, distinct from the review decision.
READ = READ_STATE_KEY
FILTERS = ('all', 'unread', 'needs_review')
# One gateway owns a home (multiplex-only), so a process lock makes a review's read-check-write atomic.
# A receipt needs none: its compare and write are one store transaction.
_WRITE_LOCK = threading.Lock()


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
    """The Inbox item of a listed marked row (``KeyedSessionRow``: the store derived read and review)."""
    marker, stored_review = row.model_config[INBOX_MARKER], row.model_config.get(REVIEW)
    decision = stored_review if isinstance(stored_review, dict) else {}
    stored_read = row.model_config.get(READ)
    read_state = stored_read if isinstance(stored_read, dict) else {}
    return {'session_id': str(row.session_id), 'job_id': str(marker.get('job_id') or ''),
            'job_name': str(marker.get('job_name') or marker.get('job_id') or ''),
            'delivered_at': float(marker.get('delivered_at') or 0), 'preview': str(marker.get('preview') or ''),
            'unread': row.unread, 'running': row.running, 'archived': row.archived,
            'reviewed': bool(decision.get('reviewed')), 'review_revision': int(decision.get('revision') or 0),
            'needs_review': row.needs_review, 'read_revision': int(read_state.get('revision') or 0)}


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


def _page(store, limit, **narrow):
    return store.sessions.marker_listing(MarkerListingQuery(
        marker=INBOX_MARKER, order_field='delivered_at', continued_key=CONTINUED, review_key=REVIEW,
        limit=limit, **narrow))


def _item(store, session_id):
    rows = _page(store, 1, session_id=str(session_id)).rows
    return _row_item(rows[0]) if rows else None


def _list(store, limit, before=None, wanted='all'):
    """A page of results newest first, after *before*, matching *wanted*, and counts over them all."""
    after = _parse_cursor(before) if before is not None else None
    page = _page(store, limit + 1, before=after, filter=wanted)
    shown = page.rows[:limit]
    return {'items': [_row_item(row) for row in shown], 'unread_count': page.unread,
            'needs_review_count': page.needs_review, 'retained_count': page.total,
            'next_cursor': _cursor(shown[-1]) if len(page.rows) > limit else None}


def _lookup(store, session_id):
    """One run's item by id, resolved through its compression lineage to the live tip (``_item``): an
    empty page means the run is no longer a kept result, which a newest page alone never proves."""
    item = _item(store, session_id)
    return {'items': [item] if item else [], 'unread_count': 0, 'needs_review_count': 0, 'retained_count': 0,
            'next_cursor': None, 'session_id': session_id}


async def list_items(connection, ref, params):
    if 'session:read' not in connection.actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    if params.get('session_id') is not None:
        if not isinstance(params['session_id'], str) or not params['session_id']:
            raise AuthorityRefusal('invalid_params', field='session_id')
        return await asyncio.to_thread(_lookup, authority_persistence(connection.authority), params['session_id'])
    limit = params.get('limit', LIST_LIMIT)
    if type(limit) is not int or not 1 <= limit <= LIST_MAX:
        raise AuthorityRefusal('invalid_params', field='limit', detail=f'must be an integer 1..{LIST_MAX}')
    wanted, before = params.get('filter') or 'all', params.get('before')
    if wanted not in FILTERS:
        raise AuthorityRefusal('invalid_params', field='filter', detail=f'one of {", ".join(FILTERS)}')
    return await asyncio.to_thread(_list, authority_persistence(connection.authority), limit, before, wanted)


def _mark(store, session_id, read, seen=None):
    """Write a receipt (or a mark-unread) unless *seen*, the read revision the client displayed, is not the
    stored one: then report the current state unapplied. The compare and the write are one store
    transaction (``write_read``), shared with the sidebar's ``session.mutate {unread}``."""
    if _item(store, session_id) is None:
        raise AuthorityRefusal('not_found')
    written = store.sessions.write_read(session_id, read, expected_revision=seen)
    if written is None:
        raise AuthorityRefusal('not_found')
    if not written.applied:
        item = _item(store, session_id)
        return {'session_id': session_id, 'unread': bool(item and item['unread']),
                'read_revision': written.revision, 'applied': False}
    return {'session_id': session_id, 'unread': not read, 'read_revision': written.revision, 'applied': True}


async def mark_read(connection, ref, params):
    if 'session:control' not in connection.actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    read, seen = params.get('read', True), params.get('read_revision')
    if not isinstance(params.get('session_id'), str) or type(read) is not bool \
            or (seen is not None and (type(seen) is not int or seen < 0)):
        raise AuthorityRefusal('invalid_params')
    return await asyncio.to_thread(_mark, authority_persistence(connection.authority), params['session_id'],
                                   read, seen)


def _review(store, session_id, reviewed, revision):
    with _WRITE_LOCK:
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
