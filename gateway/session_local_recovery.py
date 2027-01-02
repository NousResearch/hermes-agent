"""Restore only private, profile-bound local policy into the existing authority."""
import asyncio
import contextlib
import json
import logging

from gateway.config import Platform
from gateway.session import SessionEntry, SessionSource, _session_key_namespace
from gateway.session_contract import SessionRef
from gateway.session_persistence import authority_persistence
from persistence import STORE_FAILURES
from persistence.authority.bindings import local_session_id
from persistence.core.errors import AuthorityRefusal

# Every pre-multiplex standalone gateway wrote its local receipts under the default namespace,
# whatever profile it was launched as. The suffix after this prefix is the receipt's own chat.
_LEGACY_LOCAL_PREFIX = 'agent:main:local:'
_LEGACY_NAMESPACE = 'agent:main'


def local_adapter_map(authority):
    """The adapter map a LOCAL session of *authority* lives in: ``runner.adapters`` for the launch
    profile, ``runner._profile_adapters[name]`` for a served secondary (its routed home, so
    ``_adapter_for_source`` / ``_adapters_for_profile`` resolve the right transport)."""
    runner = authority.runner
    registry = getattr(runner, 'session_authorities', None)
    name = registry.profile_name(authority) if registry is not None else None
    if name is None:
        return runner.adapters
    profile_adapters = getattr(runner, '_profile_adapters', None)
    if profile_adapters is None:
        profile_adapters = runner._profile_adapters = {}
    return profile_adapters.setdefault(name, {})


def local_adapter(authority):
    """The LOCAL adapter *authority*'s local sessions, and the conversations its chats moved past
    (gateway/session_detached.py), deliver through: created on first use."""
    adapters = local_adapter_map(authority)
    adapter = adapters.get(Platform.LOCAL)
    previous = getattr(adapter, 'authority', None)
    # Recovery can run before hot-serve has replaced the retired adapter.
    if adapter is None or (previous is not authority and getattr(previous, 'retired', False)):
        from gateway.session_local import LocalSessionAdapter
        adapter = adapters[Platform.LOCAL] = LocalSessionAdapter(authority)
    return adapter


def local_source(authority, chat_id, user_id):
    """LOCAL SessionSource for a session owned by *authority*. A served secondary's local sessions
    carry its profile so ``build_session_key`` namespaces them (``agent:<name>:local:...``) and the
    SessionStore writes their rows to that profile's ``state.db``, not the launch store."""
    source = SessionSource(platform=Platform.LOCAL, chat_id=chat_id, user_id=user_id, chat_type='dm')
    registry = getattr(authority.runner, 'session_authorities', None)
    name = registry.profile_name(authority) if registry is not None else None
    if name is not None:
        source.profile = name
    return source


def _refused_check(exc):
    """``<reason[field: detail] at <function>:<line>``: where a receipt check raised, and why, followed
    through every chained ``__cause__`` (``restore_policy`` and ``local_receipt`` wrap the check
    that failed into a bare ``storage_unavailable``). A refusal that names its field shows it here,
    so the log identifies the check rather than only its line (#148540)."""
    import traceback
    frames = traceback.extract_tb(exc.__traceback__)
    cause = exc.reason if isinstance(exc, AuthorityRefusal) else f'{type(exc).__name__}: {exc}'
    if isinstance(exc, AuthorityRefusal) and exc.field:
        cause += f'[{exc.field}]' + (f': {exc.detail}' if exc.detail else '')
    where = f' at {frames[-1].name}:{frames[-1].lineno}' if frames else ''
    chained = f', caused by {_refused_check(exc.__cause__)}' if exc.__cause__ is not None else ''
    return f'{cause}{where}{chained}'


class _ReceiptRefused(AuthorityRefusal):
    """A refused receipt ``restore_local_session`` already logged with its failing check."""


class LocalSessionGone(_ReceiptRefused):
    """The chat was deleted, on proof (``_deleted``): no retry can restore it, so its callers stop asking (#155582)."""

    def __init__(self):
        super().__init__('not_found')


class LocalPolicyPending(AuthorityRefusal):
    """A policy writer may still be tearing down the previous terminal binding."""

    def __init__(self, sid):
        self.session_id = sid
        super().__init__('storage_unavailable', field='policy', detail='local policy publication pending')


class _CatchUpPending(AuthorityRefusal):
    """The receipt's compression catch-up is committing in a worker; this restore is refused."""


def _stored_receipt(authority, sid):
    """*sid*'s stored creation receipt as a dict (``legacy_session_id`` only on an adopted legacy row)."""
    binding = authority_persistence(authority).bindings.receipt(sid)
    receipt = {'profile_id': binding.profile_id, 'principal_id': binding.principal_id, 'request_id': binding.request_id,
               'session_id': binding.session_id, 'route': binding.route, 'entry': binding.entry,
               'policy': binding.policy, 'lineage': list(binding.lineage)}
    if binding.legacy_session_id is not None:
        receipt['legacy_session_id'] = binding.legacy_session_id
    if binding.yolo is not None:
        receipt['yolo'] = binding.yolo
    return receipt


def _with_untracked_compression(authority, sid, receipt):
    """*receipt*, after recording compression steps an older build published past its tip (#140060).

    The catch-up writes, so it never runs on the owner loop: a contended writer there would stall every
    profile the loop serves. The async restore paths commit it in a worker first
    (``session_local_adoption``); a sync restore on the loop that still finds it hands it to a tracked
    worker, which publishes the session once it commits, and refuses this read.
    """
    from gateway.session_local_adoption import _adopt, _binding, on_owner_loop, schedule_adoption
    if not authority_persistence(authority).bindings.compression_adoptable(_binding(receipt)):
        return receipt
    if on_owner_loop():
        schedule_adoption(authority, sid, receipt)
        raise _CatchUpPending('storage_unavailable')
    _adopt(authority, sid, receipt)
    return _stored_receipt(authority, sid)


def _promote_legacy_local_route(receipt, source, route):
    """Rewrite a standalone gateway's legacy local route to *source*'s profile namespace.

    Any profile that ran standalone before the host multiplexed wrote ``agent:main:local:<suffix>``,
    not only the profile literally named ``main``. The receipt is promoted only when the current
    authority's route is its exact namespaced twin and the receipt still agrees with itself: the
    suffix must be identical, ``entry.session_key`` must be that same legacy route, and an explicit
    origin profile must be the default (what standalone wrote) or already this profile. A receipt
    for a different chat, profile or route therefore still refuses.
    """
    profile = getattr(source, 'profile', None)
    legacy_route = receipt.get('route')
    if not profile or profile == 'default' or not isinstance(legacy_route, str):
        return False
    if not legacy_route.startswith(_LEGACY_LOCAL_PREFIX):
        return False
    if route != _session_key_namespace(profile) + legacy_route[len(_LEGACY_NAMESPACE):]:
        return False
    entry = receipt.get('entry')
    if not isinstance(entry, dict) or entry.get('session_key') != legacy_route:
        return False
    origin = entry.get('origin')
    if isinstance(origin, dict):
        if origin.get('profile') not in (None, '', 'default', profile):
            return False
        origin['profile'] = profile
    entry['session_key'] = route
    receipt['route'] = route
    return True


def _checked_entry(authority, receipt, source, route):
    """*receipt*'s entry, once its route, origin and stored identity are this authority's."""
    if receipt['route'] != route and not _promote_legacy_local_route(receipt, source, route):
        raise ValueError('route mismatch')
    entry = SessionEntry.from_dict(receipt['entry'])
    # Older local receipts omitted the served profile from the origin. The receipt's
    # route already matched this authority; fill only that absent field,
    # never accept an explicitly different profile or change the durable route.
    if entry.origin is None:
        raise ValueError('entry mismatch')
    if 'profile' not in receipt['entry']['origin']:
        entry.origin.profile = source.profile
    if (entry.session_key != route
            or entry.origin.to_dict() != source.to_dict()):
        raise ValueError('entry mismatch')
    row = authority_persistence(authority).sessions.get(entry.session_id)
    if row is None or (row.session_key, row.chat_id, row.user_id) != (route, source.chat_id, source.user_id):
        raise ValueError('stored identity mismatch')
    return entry


def owned_receipt(authority, sid):
    """*sid*'s stored receipt with its LOCAL source, route and entry, once all are this owner's.

    The receipt's ``profile_id`` is the home path that minted it, kept as stored: the session id
    hashes it (``local_session_id``; a legacy-adopted receipt is bound by its route alone), so a
    store that moved with its profile (another machine, a moved home) still owns its rows. Its
    owner is this store; the route namespace binds the profile."""
    receipt = _stored_receipt(authority, sid)
    chat_id = (receipt['legacy_session_id'] if 'legacy_session_id' in receipt else
               local_session_id(receipt['profile_id'], receipt['principal_id'], receipt['request_id']))
    if receipt['session_id'] != sid or sid != chat_id:
        raise ValueError('identity mismatch')
    source = local_source(authority, chat_id, receipt['principal_id'])
    route = authority.runner.session_store._generate_session_key(source)
    return receipt, source, route, _checked_entry(authority, receipt, source, route)


def restorable_receipt(authority, sid):
    """*sid*'s receipt and entry once ``restore_local_session``'s checks on the stored receipt pass,
    judged read-only: ``owned_receipt`` plus the stored policy and lineage. A compression catch-up
    still to adopt is judged as the restore would commit it (``bindings.restorable``)."""
    from gateway.session_local_adoption import _binding
    from gateway.session_policy import restore_policy
    receipt, source, route, entry = owned_receipt(authority, sid)
    restore_policy(receipt['policy'])
    judged = authority_persistence(authority).bindings.restorable(_binding(receipt))
    if judged.current_target == receipt['entry']['session_id']:
        return receipt, entry
    receipt = dict(receipt, entry=dict(judged.entry), lineage=list(judged.lineage))
    # Outside the read: _checked_entry reads the stored row itself.
    return receipt, _checked_entry(authority, receipt, source, route)


def _stray_route_target(authority, receipt, session_id):
    """*session_id* is a replacement the SessionStore's stale-route self-heal minted on this local
    route before #140642: outside the receipt's lineage, never admitted, no transcript. The receipt
    is the route's truth, so restoring it drops that entry instead of refusing the conversation
    forever (``admission_conflict`` on every resume). Anything with history or ledger rows still
    refuses: it is not provably a stray."""
    if not session_id or session_id in receipt.get('lineage', [receipt['session_id']]):
        return False
    if authority_persistence(authority).bindings.target_has_history(session_id):
        return False
    logging.getLogger(__name__).warning(
        'Local route for %s named an empty replacement %s outside its lineage; restoring the receipt target',
        receipt['session_id'], session_id)
    return True


def _deleted(authority, sid):
    """Whether *sid* was deleted: its retirement marker is there and its receipt is not. A missing receipt or
    row alone proves nothing (a swept marker ages out, another profile may own the chat, a legacy binding can
    lose its receipt), and a retired reset ancestor keeps the receipt its conversation still lives by."""
    store = authority_persistence(authority)
    try:
        return store.runtime.retired_session(sid) and not store.bindings.binding_marks(sid).policy
    except STORE_FAILURES:
        return False  # unread, so unproven: the refusal stays retryable


def prepare_local_session(authority, sid, *, catch_up=True):
    """Blocking receipt validation, with no live-session publication.

    Startup uses ``catch_up=False``: any intervening compression is handed back to the
    coordinator, never adopted as an untracked write merely because this is a worker.
    """
    from gateway.session_policy import restore_policy
    try:
        # The catch-up writes, so the receipt as stored must already be this owner's (#140060).
        receipt, source, route, entry = owned_receipt(authority, sid)
        adopted = _with_untracked_compression(authority, sid, receipt) if catch_up else receipt
        policy = restore_policy(adopted['policy'])
        if adopted is not receipt:  # re-read after a catch-up: check the copy that will be served
            receipt, entry = adopted, _checked_entry(authority, adopted, source, route)
        from gateway.session_local_adoption import _binding
        bindings, binding = authority_persistence(authority).bindings, _binding(receipt)
        if not catch_up and bindings.compression_adoptable(binding):
            raise _CatchUpPending('storage_unavailable')
        bindings.validate_lineage(binding)
    except _CatchUpPending:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        if _deleted(authority, sid):
            raise LocalSessionGone() from exc
        # The client only sees the bounded code: gateway.log names the check that refused (#140099).
        logging.getLogger(__name__).warning('Local session %s receipt refused: %s', sid, _refused_check(exc))
        if isinstance(exc, AuthorityRefusal):
            raise _ReceiptRefused(exc.reason, field=exc.field, detail=exc.detail) from exc
        raise _ReceiptRefused('storage_unavailable') from exc
    return receipt, source, route, entry, policy


def restore_local_session(authority, sid):
    prepared = prepare_local_session(authority, sid)
    return publish_local_session(authority, sid, prepared)


def publish_local_session(authority, sid, prepared, *, route_proof=None):
    """Publish on the owner loop. Startup supplies a locked, read-only route proof."""
    from gateway.session_authority import LiveSession
    from gateway.session_local import LocalSessionAdapter
    from gateway.session_policy_refresh import pending_refresh, publish_committed_policy
    receipt, source, route, entry, policy = prepared
    chat_id, target, store = source.chat_id, entry.session_id, authority.runner.session_store
    adapter = local_adapter(authority)
    if not isinstance(adapter, LocalSessionAdapter) or adapter.authority is not authority:
        raise AuthorityRefusal('runtime_draining')
    live = authority.sessions.get(sid)
    from gateway.session_history_mount import is_history_mount
    if live is None or is_history_mount(live):
        source = adapter.kept_source(source)
        with _proven_route(authority, store, route, receipt, route_proof) as (current, stray):
            if current is not None and current.session_id != target:
                # An earlier segment of this very conversation: another gateway of this profile moved the
                # chat on (``/new``, a compression) while this one was not serving it. The receipt leads.
                if not stray and current.session_id not in receipt.get('lineage', [sid]):
                    raise AuthorityRefusal('admission_conflict')
                current = None
            # The receipt's entry is the creation copy; a persisted entry for the same target keeps the
            # route's explicit ``/yolo`` toggle (an OFF over a ``--yolo`` launch must survive a
            # cold restore). An untoggled entry stays None and keeps following the launch policy.
            # A choice recorded in the receipt itself comes first: another gateway may have served
            # the chat since this one stored its entry.
            if 'yolo' in receipt:
                entry.yolo = receipt['yolo']
            elif current is not None:
                entry.yolo = current.yolo
            entry.origin = source
            _publish_local_route_locked(store, entry)
        adapter.policies[chat_id] = policy
        if live is None:
            authority.sessions[sid] = LiveSession(source, route)
            authority.retired_local.discard(sid)  # back in memory (session_retirement)
        else:
            # A read-only view opened before the adoption (a metadata read, another viewer) becomes the
            # adopted conversation in place, so its viewers keep their subscriptions (as restore_api_session).
            live.source, live.route = source, route
        adapter.register_source(source)
    elif not adapter.authorize_source(live.source) or live.source.to_dict() != source.to_dict():
        raise AuthorityRefusal('storage_unavailable', field='source', detail='local source differs from receipt')
    # A writer must finish dropping the old terminal before either projection is repaired.
    # Startup's off-loop preparation may itself be stale relative to a live edit.
    elif adapter.policies.get(chat_id) != policy and (
            route_proof is not None or live.mutation_lock.locked() or pending_refresh(authority, sid)):
        raise LocalPolicyPending(sid)
    elif _route_already_restored(store, route, target, receipt.get('lineage', [sid])):
        pass  # every claim of a live session lands here: no write, so no wait on the store lock
    else:
        with _proven_route(authority, store, route, receipt, route_proof) as (current, stray):
            if current is None:
                # A route the loaded store cannot see (an older release's scope, a pruned row) is the
                # receipt's to rebuild, as on a cold restore: refusing wedges every claim until a restart.
                entry.origin = source
                _publish_local_route_locked(store, entry)
            elif current.session_id not in receipt.get('lineage', [sid]) and not stray:
                raise AuthorityRefusal('admission_conflict')
            else:
                current.session_id = target
                _publish_local_route_locked(store, current)
    ref = SessionRef(authority.profile_id, sid)
    if adapter.policies.get(chat_id) != policy:
        publish_committed_policy(authority, ref)
    pace = getattr(authority.runner, '_kanban_wake_backoff', None)
    if pace is not None:  # the receipt passed every check: wakes slowed while it was refused go out now
        pace.restored(authority.profile_id, {sid, *receipt.get('lineage', ())})
    return ref


def _route_snapshot(store, route):
    entry = store._entries.get(route)
    return None if entry is None else (entry.session_id, entry.origin.to_dict() if entry.origin else None)


def prove_route(authority, store, route, receipt):
    """``(route snapshot, stray verdict)`` for *route*, both read off ``store._lock``: loading the
    index and the stray check read state.db. The holder of the lock re-checks the snapshot."""
    store._ensure_loaded()
    with store._lock:
        snapshot = _route_snapshot(store, route)
    return snapshot, snapshot is not None and _stray_route_target(authority, receipt, snapshot[0])


@contextlib.contextmanager
def _proven_route(authority, store, route, receipt, proof):
    """Hold ``store._lock`` over the body with *route*'s entry and its stray verdict. Startup passes
    the *proof* it took and re-checked under the lock it already holds; otherwise the proof is taken
    off the lock and taken again whenever the route moved before the lock was won."""
    if proof is not None:
        yield store._entries.get(route), proof[1]
        return
    while True:
        snapshot, stray = prove_route(authority, store, route, receipt)
        with store._lock:
            if _route_snapshot(store, route) == snapshot:
                yield store._entries.get(route), stray
                return


def _publish_local_route_locked(store, entry):
    """Publish a local route through the store's persistence fence (``store._lock`` held): a turn-marker
    or prompt-pin write still running for the previous route then writes this one back instead of
    overwriting it."""
    store._publish_route_locked(entry, json.dumps(entry.to_dict()))


def _route_already_restored(store, route, target, lineage):
    """The loaded route already names *target*, a lineage member: the locked branch would only
    re-assign the same id. Read without ``store._lock`` (one dict lookup, atomic under the GIL), so
    a claim on the loop never waits for it. Any other shape takes the lock and is re-checked there."""
    current = store._entries.get(route)
    return current is not None and current.session_id == target and target in lineage


def transcript_target(authority, ref):
    """The current physical transcript of logical *ref* (a local receipt's entry, else the tip)."""
    live = authority.sessions[ref.session_id]
    if live.source is not None and live.source.platform == Platform.LOCAL:
        restore_local_session(authority, ref.session_id)
    return stored_transcript_target(authority, ref, live)


def stored_transcript_target(authority, ref, live):
    """``transcript_target`` of an already restored *live* session: storage reads only, so a worker may
    call it."""
    if live.source is not None and live.source.platform == Platform.LOCAL:
        return authority_persistence(authority).bindings.receipt(ref.session_id).current_target
    return authority.physical_target(ref)


# A resume reply's rows reach Ink twice (``messages`` and ``display_messages``). Archived rows are display-only
# and fill only what the live rows leave of this budget, so they keep the reply well under the gateway clients'
# 8 MiB WebSocket frame cap (``hermes_cli/gateway_client.py``) and never push a reply main could send past it.
# Live rows are never dropped.
RESUME_HISTORY_BYTES = 3 * 1024 * 1024


def _live_rows(store, target):
    """The live transcript of physical *target* as replay dicts, each with its ``_row_id``."""
    from persistence.conversation.messages import ConversationRequest
    return [row.as_openai_message() for row in store.messages.read_conversation(
        target, ConversationRequest(include_row_ids=True))]


def display_rows(store, target):
    """``(live row ids, display rows, truncated)`` of physical *target*, the live ids read first
    (``local_history``'s fence). The display rows are the compression lineage as main's resume and the
    REST transcript show it: every live row, and the newest compaction-archived rows that fit what the
    live rows leave of ``RESUME_HISTORY_BYTES`` (``truncated`` when older ones were left out). A lineage
    over the resume cap shows only the live rows."""
    from persistence.conversation.messages import ConversationRequest, ResumeTooLarge, TranscriptView
    from storage_limits import resolved_max_resume_messages
    live_rows = _live_rows(store, target)
    live = {row['_row_id'] for row in live_rows}
    try:
        store.messages.assert_resume_safe(target, max_messages=resolved_max_resume_messages())
    except ResumeTooLarge:
        return live, [], False
    kept, truncated = _fit_archive(live_rows, [row.as_openai_message() for row in store.messages.read_conversation(
        target, ConversationRequest(view=TranscriptView.DISPLAY, include_lineage=True, include_row_ids=True))])
    return live, kept, truncated


def _fit_archive(live_rows, display):
    """``(display rows kept, truncated)``: every live row of *display*, and its newest archived rows that fit
    what *live_rows* leave of ``RESUME_HISTORY_BYTES``."""
    live = {row['_row_id'] for row in live_rows}
    kept, used, truncated = [], sum(len(json.dumps(row, default=str)) for row in live_rows), False
    for row in reversed(display):
        if row['_row_id'] not in live:
            used += len(json.dumps(row, default=str))
            truncated = truncated or used > RESUME_HISTORY_BYTES
            if truncated:
                continue
        kept.append(row)
    return kept[::-1], truncated


async def prepare_history(authority, ref):
    """``local_history``'s lineage read, off the owner loop; the locked part re-reads only the live tip.
    ``reconcile_local_replies`` and ``display_rows`` are storage work plus the in-process cached resume limit,
    so they run on the store's own pool: an attach never queues behind slow work on asyncio.to_thread's shared one."""
    target = transcript_target(authority, ref)
    store = authority_persistence(authority)
    from gateway.reply_delivery import reconcile_local_replies
    await store.aio.call(reconcile_local_replies, store, target)
    return target, await store.aio.call(display_rows, store, target)


def omitted_history_state(store, target):
    """``(todo_state, message_count)`` of a resume that omits its transcript: the physical *target*'s stored
    count and its todo plan, read through the storage handle *store*. Skips the display-row lineage read; the
    todo lookup still walks the lineage's todo rows (removed ones included, so an undone plan stays gone)."""
    from tui_gateway.tool_progress import _todo_state_from_db
    row = store.sessions.get(target)
    if row is None:  # deleted since the attach resolved it
        raise AuthorityRefusal('not_found')
    return _todo_state_from_db(store, target), int(row.message_count or 0)


def _merge_live_in_stored_order(display, live):
    """The live rows in stored (``row_id``) order, each archived display row placed before the live
    row it preceded in display order.

    Display deduplication keeps a carried message at its FIRST copy's position, so after a rotated
    compression the copied tail sits before the new summary. Clients take the live rows of a resume
    as the transcript (the CLI's ``conversation_history``, ``/undo``'s prefix, rollback, ACP replay),
    so the live subsequence must be the stored one; archived rows only anchor between live rows."""
    current = {row['_row_id'] for row in live}
    groups, pending, shown = [], [], {}
    for row in display:
        if row['_row_id'] in current:
            groups.append(pending)
            pending = []
            shown[row['_row_id']] = row
        else:
            pending.append({**row, 'archived': True})
    rows, seen = [], 0
    for row in sorted(live, key=lambda r: r['_row_id']):
        if row['_row_id'] in shown:
            rows.extend(groups[seen])
            seen += 1
            # The display shows a message at its first copy's timestamp (one message per uid, #155151).
            if 'timestamp' in shown[row['_row_id']]:
                row = {**row, 'timestamp': shown[row['_row_id']]['timestamp']}
        rows.append(row)
    return rows + pending


def local_history(authority, ref, prepared=None, *, target=None):
    """Display history of logical *ref*: every stored row the user saw, in display order.

    A row outside the current physical transcript's active set (summarized away by a compression)
    carries ``archived: true``: it is shown, never live, so no undo, retry or rewind may target it.
    The rows without it are exactly the live transcript's, so a client choosing among live rows sees
    what it saw before. That includes a micro-compaction merge (``display_metadata.model_only``): its
    originals are the archived rows renderers show, so renderers skip the merge itself.

    Each row carries its durable ``messages.id`` as ``row_id`` (the ``TranscriptMessage`` field
    Desktop hydration and the legacy ``session.history`` already use): a ``session.mutate`` rewind
    addresses its ``target_message_id`` by it, so a snapshot without it leaves no way to undo/retry.
    *prepared* (``prepare_history``) is kept while every row it read as live still is; a rewind or
    compaction since then re-reads the lineage here. When the byte budget left older archived rows out
    (``display_rows``), the first row carries ``archived_truncated: true``. *target*: the physical
    transcript the caller already resolved (a worker's ``stored_transcript_target``).
    """
    store = authority_persistence(authority)
    target = transcript_target(authority, ref) if target is None else target
    read_live, display, truncated = (prepared[1] if prepared is not None and prepared[0] == target
                                     else display_rows(store, target))
    live = _live_rows(store, target)
    live_ids = {row['_row_id'] for row in live}
    if not read_live <= live_ids:
        read_live, display, truncated = display_rows(store, target)
        live = _live_rows(store, target)
    elif live_ids - read_live:
        # Rows appended since the prepare count against the archive budget too (no lineage re-read).
        display, cut = _fit_archive(live, display)
        truncated = truncated or cut
    rows = [{**{k: v for k, v in row.items() if k != '_row_id'}, 'row_id': row['_row_id']}
            for row in _merge_live_in_stored_order(display, live)]
    if truncated and rows:
        rows[0]['archived_truncated'] = True  # earlier archived history was left out (the byte budget)
    return rows


def reopen_local_session(authority, ref):
    """The first admitted turn makes a finalized local session live again (#85303).

    Mounting (``session.resume``) is a read and leaves ``ended_at``/``end_reason`` alone; the drain
    calls this after the turn's local preflight, before execution routes it. A TUI shutdown / WS
    disconnect / idle eviction stamps ``end_reason`` on the physical row. ``SessionStore`` reads any
    stamped row as a stale route (#54878) and, since those reasons are not recoverable, answers the
    turn with a FRESH session — the client keeps waiting on an id that never emits again. The classic
    surfaces clear the stamp on the first real turn (tui_gateway ``_reopen_if_finalized``); the
    authority must too. Only the lineage tip is reopened: a
    compression parent or reset predecessor is never the physical target.
    """
    live = authority.sessions.get(ref.session_id)
    if live is None or live.source is None or live.source.platform != Platform.LOCAL:
        return
    store = authority_persistence(authority)
    target = store.bindings.receipt(ref.session_id).current_target
    from gateway.reply_delivery import reconcile_local_replies
    reconcile_local_replies(store, target)
    row = store.sessions.get(target)
    if row is not None and row.end_reason is not None:
        store.sessions.reopen(target)


def record_local_yolo(store, route, enabled):
    """Put a local chat's new ``/yolo`` choice in its receipt too: the chat may go on in another gateway."""
    entry, handle = store.lookup_by_session_key(route), store._persistence_for_key(route)
    epoch = getattr(store, '_local_authority_epochs', {}).get(handle and handle.scope.hermes_home_key)
    if epoch is not None and entry and entry.origin and entry.origin.platform == Platform.LOCAL:
        handle.bindings.record_yolo(epoch=epoch, session_id=entry.origin.chat_id, enabled=enabled)


def reset_local_session(store, old_entry, session_id, now, display_name):
    entry = SessionEntry(old_entry.session_key, session_id, now, now,
        origin=old_entry.origin, platform=old_entry.platform, chat_type=old_entry.chat_type,
        display_name=display_name if display_name is not None else old_entry.display_name,
        is_fresh_reset=True)
    handle = store._persistence_for_key(old_entry.session_key)
    epochs = getattr(store, '_local_authority_epochs', None) or {}
    epoch = (epochs.get(handle.scope.hermes_home_key, store._local_authority_epoch) if handle is not None
             else store._local_authority_epoch)
    handle.bindings.reset_target(epoch=epoch, parent_session_id=old_entry.session_id, entry=entry.to_dict())
    with store._lock:
        current = store._entries.get(old_entry.session_key)
        # A route dropped or moved while the reset committed stays as that later change left it.
        if current is None or current.session_id != old_entry.session_id:
            return None
        _publish_local_route_locked(store, entry)
    return entry


def restore_completion_route(runner, session_key):
    """Background work that outlived its local session reports after a restart: boot left that ended
    session unrestored, so restore it first, as ``authorize`` does on a viewer's first touch, and its
    completion is noted on it as before. Anything else is left to the delivery's own checks; the receipt's
    refusal is returned, for a caller that would otherwise retry it every few seconds forever."""
    from gateway.session import parse_session_key
    from gateway.session_authorities import active_authority
    authority, parsed = active_authority(runner), parse_session_key(session_key) or {}
    if authority is None or parsed.get('platform') != Platform.LOCAL.value or parsed['chat_id'] in authority.sessions:
        return None
    try:
        restore_local_session(authority, parsed['chat_id'])
    except _ReceiptRefused as exc:
        return exc
    except AuthorityRefusal:
        pass
    return None


def local_session_deleted(runner, session_key):
    """Whether *session_key*'s closed local chat was deleted, on proof (``_deleted``): a read, never a restore, so a
    scan that only asks logs nothing and publishes nothing. An open chat, or any other platform's, is not deleted."""
    from gateway.session import parse_session_key
    from gateway.session_authorities import active_authority
    authority, parsed = active_authority(runner), parse_session_key(session_key) or {}
    if authority is None or parsed.get('platform') != Platform.LOCAL.value or parsed['chat_id'] in authority.sessions:
        return False
    return _deleted(authority, parsed['chat_id'])


def local_owner_source(authority, source):
    """*source*, or the same source on the chat that owns it when it names a compression or reset segment: the
    segment has no receipt of its own, its conversation lives on under the receipt whose lineage lists it."""
    if authority is None or source.platform != Platform.LOCAL or source.chat_id in authority.sessions:
        return source
    owner = authority_persistence(authority).bindings.lineage_owner(source.chat_id)
    if owner == source.chat_id:
        return source
    from gateway.session_identity import replace_source
    return replace_source(source, chat_id=str(owner))


def _messaging_lanes():
    """Every source label ``_messaging_platform`` names a messaging lane for: the platform values and the
    bundled (by directory and manifest name) and registered plugin platforms."""
    from gateway.platform_registry import platform_registry
    from gateway.session_route_recovery import _messaging_platform
    names, aliases = Platform._scan_bundled_plugin_platforms()
    labels = {platform.value for platform in Platform} | names | set(aliases) | platform_registry.registered_names()
    return frozenset(label for label in labels if _messaging_platform(label) is not None)


async def release_handed_off_receipts(store, *, epoch):
    """Boot heal for #143286: an older build's ``/handoff`` (or a platform ``/resume``) moved a local
    session onto a messaging lane but kept its local receipt, so every open, pin or rename refused it
    (``stored identity mismatch``) and its title never resolved. Retire each such receipt, so the row
    restores from its route like any other platform session, and move the rest of its conversation
    there with it. Only receipts whose CURRENT target a messaging lane now holds: any other refused
    receipt stays as it is, logged when it is touched. *store* is the storage interface handle.
    The lane names come from a plugin manifest scan (file reads): resolved on asyncio.to_thread, so only the
    bindings write runs on the store's own pool."""
    lanes = await asyncio.to_thread(_messaging_lanes)
    handed = await store.aio.bindings.release_handed_off_receipts(epoch=epoch, lanes=lanes)
    for owner, (target, source) in handed.items():
        logging.getLogger(__name__).info(
            'Local session %s was handed off to %s (row %s); released its local receipt', owner, source, target)


async def adopt_local_routes(authority):
    """Before the owner restores anything: bring this profile's local chats under the key it serves them by.

    A named profile's own gateway keys its chats ``agent:main:...``, a multiplexing one
    ``agent:<profile>:...``, and the two serve the same store in turn. A chat left under the other key
    was refused on every open (``route mismatch``, ``stored identity mismatch``). Only these two keys of
    this one profile are exchanged, and only for local chats: a messaging key is its adapter's. The
    default profile has one key in both modes, so nothing is read or written for it. A store that fails
    the write leaves the chats refused until the next start; the profile is served without them."""
    from gateway.session_authorities import served_profile_name
    name = served_profile_name(authority.profile_id)
    if name == 'default':
        return
    current = authority.runner.session_store._resolve_profile_for_key(local_source(authority, '', '')) or 'default'
    if current not in ('default', name):
        return
    if current != 'default':
        from approval.yolo import forget_gateway_yolo
        from persistence.housekeeping.profile_identity import profile_namespace
        forget_gateway_yolo(profile_namespace(current) + 'local:')
    from persistence import STORE_FAILURES
    try:
        moved = await authority_persistence(authority).aio.bindings.move_local_routes(
            epoch=authority.epoch, old_name=name if current == 'default' else 'default', new_name=current)
    except STORE_FAILURES as exc:
        logging.getLogger(__name__).error('Profile %s: its earlier local sessions were not moved: %s', name, exc)
        return
    if moved:
        logging.getLogger(__name__).info('Profile %s: moved %d local session(s) to the key this gateway serves them by',
                                         name, moved)


def local_receipt_ids(authority):
    """The receipts boot restores: an open row (or one compressed away, for its catch-up), unsettled input
    or a stored close. An ended session keeps its receipt and stays resumable; ``authorize`` restores it
    on first touch, so the live registry no longer grows with every session ever opened (#143547 LC-36)."""
    return authority_persistence(authority).bindings.boot_session_ids()


def recover_local_sessions(authority, *, schedule=False):
    from gateway.session_viewer_close import forget_finished_closes
    forget_finished_closes(authority)
    orphans = []
    for sid in local_receipt_ids(authority):
        try:
            ref = restore_local_session(authority, sid)
            pending = authority_persistence(authority).admissions.list(session_id=sid)
            if any(row.status == 'unknown' for row in pending):
                continue  # the drain pauses on it until its user's Discard
            if schedule and pending:
                authority._schedule(ref)
            orphans.append(sid)
        except (_ReceiptRefused, _CatchUpPending):
            continue  # logged: the check that refused it, or the catch-up handed to a worker
        except AuthorityRefusal as exc:
            logging.getLogger(__name__).warning('Local session %s paused: %s', sid, _refused_check(exc))
    if schedule:
        # A last-viewer close the previous owner stopped before completing (#134889 LC-6b).
        from gateway.session_viewer_close import rearm_persisted_closes, resume_stored_close
        for sid in rearm_persisted_closes(authority):
            resume_stored_close(authority, sid, authority_persistence(authority).admissions.list(session_id=sid))
        from gateway.session_viewer_close import arm_startup_orphan_closes
        arm_startup_orphan_closes(authority, orphans)
