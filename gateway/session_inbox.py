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
import json
from dataclasses import asdict, replace
from functools import partial

from persistence.authority.vocabulary import CRON_PRINCIPAL_ID
from persistence.core.errors import AuthorityRefusal

from cron.inbox import INBOX_MARKER, PREVIEW_CHARS
from cron.scheduler_failure_copy import is_failure_notice
from gateway.session_persistence import authority_persistence
from gateway.text_preview import plain_preview
from hermes_cli.dashboard_auth.ws_tickets import INTERNAL_PROVIDER

# Creation labels whose clients may continue an inbox item (``SURFACES`` key -> continues).
CONTINUE_SOURCES = frozenset({'gui'})
LIST_LIMIT, LIST_MAX = 50, 200
# A cron admission in one of these may still be executing (``unknown``: a worker nobody could verify yet).
OPEN_ADMISSIONS = frozenset({'queued', 'started', 'unknown'})
# Stamped once an item was continued: its open row is then a chat, not a run still executing.
CONTINUED = 'cron_inbox_continued'


def handlers(connection):
    return {'inbox.list': partial(list_items, connection), 'inbox.read': partial(mark_read, connection),
            'inbox.answer': partial(answer_waiting, connection)}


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


def _cron_admission_terminal(store, session_id: str) -> bool:
    """Whether the run's own admission settled: a run whose process died can leave ``ended_at`` NULL
    (rows from before recovery ended them stay so), and its item is still the user's to continue."""
    lineage = store.lineage.lineage(session_id)
    owner = lineage[0] if lineage else session_id
    cron_rows = [
        row for row in store.admissions.list(session_id=owner, pending_only=False)
        if row.principal_id == CRON_PRINCIPAL_ID
    ]
    return bool(cron_rows) and all(row.status == 'terminal' for row in cron_rows)


def _live_runs(store) -> frozenset[str]:
    """The rows a scheduled run may still be writing: every open cron admission's session, at its live
    tip. The gateway fences and settles the admissions of a dead process, so a run missing here is over
    whatever its row says. Reads grow with the runs in flight, never with the Inbox."""
    targets = store.admissions.pending_targets(statuses=OPEN_ADMISSIONS, principal_id=CRON_PRINCIPAL_ID)
    return targets | {store.lineage.tip(target) or target for target in targets}


def _item_from_record(record, *, unread_when_active: bool, live: frozenset[str]):
    model_config = record.model_config or {}
    if not isinstance(marker := model_config.get(INBOX_MARKER), dict):
        return None
    # Unread means a result not yet seen. A continued item is the user's own chat now: its turns move
    # the watermark's activity past the read time, which must not re-badge the Inbox; only an explicit
    # mark-unread (``set_read(False)`` writes the 0 watermark) does.
    continued = bool(model_config.get(CONTINUED))
    unread = record.last_read_at == 0 if continued else unread_when_active
    preview = str(marker.get('preview') or '')
    # The delivery-time preview of a continued item is history, and a failure notice would keep reporting a
    # run that is over on a chat the user is working in: ``_fill_replies`` puts the thread's outcome there.
    if continued and is_failure_notice(preview):
        preview = None
    elif not marker.get('preview_plain') and not is_failure_notice(preview):
        # Filed by an older version: raw Markdown, whitespace-collapsed and then cut.
        preview = plain_preview(preview, collapsed=True, cut=len(preview) >= PREVIEW_CHARS)
    return {'session_id': str(record.session_id), 'job_id': str(marker.get('job_id') or ''),
            'job_name': str(marker.get('job_name') or marker.get('job_id') or ''),
            'delivered_at': float(marker.get('delivered_at') or 0), 'preview': preview,
            'unread': unread,
            'running': record.ended_at is None and not continued and str(record.session_id) in live,
            **({'failed': True} if marker.get('failed') is True and not continued else {})}


def _item(store, session_id):
    record = store.sessions.get(session_id)
    if record is None or not isinstance((record.model_config or {}).get(INBOX_MARKER), dict):
        return None
    summary = store.sessions.summary(session_id, compact_rows=True)
    item = _item_from_record(record, unread_when_active=bool(summary is not None and summary.unread),
                             live=_live_runs(store))
    return _fill_replies(store, [item])[0]


def _fill_replies(store, items):
    """Give each item without a preview how its chat's newest turn ended (``''`` when none), in one read: the
    reply, or the thread's own failure notice when that is newer, never a success the failure came after."""
    waiting = [item for item in items if item['preview'] is None]
    if waiting:
        outcomes = store.sessions.latest_outcomes([item['session_id'] for item in waiting])
        for item in waiting:
            text = outcomes.get(item['session_id'], '')
            shown = text.removesuffix('...')
            item['preview'] = plain_preview(shown, collapsed=True, cut=shown != text) + text[len(shown):]
    return items


def _list(store, limit):
    # One bounded query returns the newest LIST_MAX live marked ids (the partial index
    # ``idx_sessions_model_config_key_live`` makes it a walk over the marked rows, not a scan of every
    # session, and a compressed root never appears: its continuation child carries the marker). A run the
    # user archived is left out there, before the limit; one the idle sweep hid stays listed. A single
    # batched summary query then loads metadata and unread state for those ids (skipping system_prompt
    # and message previews, since the inbox item carries its own marker preview). The unread badge
    # counts the LIST_MAX window; the page is its newest *limit* by delivery time.
    ids = store.sessions.recent_model_config_key_ids(INBOX_MARKER, LIST_MAX)
    if not ids:
        return {'items': [], 'unread_count': 0}
    entries = store.sessions.summaries_by_ids(ids, compact_rows=True, include_preview=False)
    live = _live_runs(store)
    items = [
        item for sid in ids
        if (entry := entries.get(sid)) is not None
        and (item := _item_from_record(entry.session, unread_when_active=bool(entry.unread), live=live)) is not None
    ]
    items.sort(key=lambda item: item['delivered_at'], reverse=True)
    return {'items': _fill_replies(store, items[:limit]), 'unread_count': sum(item['unread'] for item in items)}


async def list_items(connection, ref, params):
    if 'session:read' not in connection.actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    limit = params.get('limit', LIST_LIMIT)
    if type(limit) is not int or not 1 <= limit <= LIST_MAX:
        raise AuthorityRefusal('invalid_params', field='limit', detail=f'must be an integer 1..{LIST_MAX}')
    from gateway.needs_you.listing import items as waiting_items
    listed = await asyncio.to_thread(_list, authority_persistence(connection.authority), limit)
    waiting = await asyncio.to_thread(waiting_items, connection.authority)
    return {**listed, 'archive': True, 'waiting': [item.row() for item in waiting]}


async def answer_waiting(connection, ref, params):
    """Answer (or, for a kept question, dismiss) one item of ``inbox.list``'s ``waiting``."""
    from gateway.needs_you import answers
    item_id, typed, picks, text = (params.get(key) for key in ('id', 'answer', 'picks', 'text'))
    dismiss = params.get('dismiss') is True
    if (not isinstance(item_id, str) or not item_id or any(part is not None and not isinstance(part, str) for part in (typed, text))
            or (picks is not None and not (isinstance(picks, list) and all(isinstance(pick, str) for pick in picks)))
            or [dismiss, typed is not None, bool(picks) or text is not None].count(True) != 1):
        raise AuthorityRefusal('invalid_params')
    if dismiss:
        return await answers.dismiss(connection.authority, connection.actor, item_id)
    return await answers.answer(connection.authority, connection.actor, item_id, typed, picks=picks, text=text)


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


def _continuable(store, session_id):
    """``(owner, stored policy, generation)`` of a finished inbox run still on its cron policy, else None.
    Compression splits the run: the policy receipt stays on the lineage root (the admission identity),
    while the marker and the finished state are the live tip's, so a reply through either id reads both."""
    lineage = store.lineage.lineage(session_id)
    owner = lineage[0] if lineage else session_id
    record = store.sessions.get(store.lineage.tip(owner) or owner)
    # The marker first: every ordinary chat's send stops here, before the admissions are read.
    if (record is None or not isinstance((record.model_config or {}).get(INBOX_MARKER), dict)
            or (record.ended_at is None and not _cron_admission_terminal(store, owner))):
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
