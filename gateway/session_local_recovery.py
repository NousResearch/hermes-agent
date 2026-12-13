"""Restore only private, profile-bound local policy into the existing authority."""
import asyncio
import contextlib
import json
import logging
import sys

from gateway.config import Platform
from gateway.session import SessionEntry, SessionSource
from gateway.session_contract import SessionRef
from gateway.session_persistence import authority_persistence
from persistence.authority.bindings import local_session_id
from persistence.core.errors import AuthorityRefusal

# t_7c5ed02d: ``SessionStore._lock`` used to be held across whole-index state.db
# writes; when the owner loop reached for it in ``publish_local_session`` it stalled
# for as long as the writer stalled, the liveness watchdog fired (3 x 10 s), and the
# gateway restarted with exit 75, dropping every client. The writers moved their
# I/O outside the lock; this deadline is the belt-and-braces half: a loop-thread
# caller would rather answer ``runtime_busy`` (retryable) than freeze the loop.
_LOOP_STORE_LOCK_TIMEOUT_S = 2.0


@contextlib.contextmanager
def _store_lock_or_busy(store, acquire: bool = True):
    """``with store._lock`` for the owner loop, with a deadline.

    Replaces the bare ``with store._lock`` in :func:`publish_local_session`
    (``acquire=False`` reproduces the old ``contextlib.nullcontext()`` branch used
    when a locked route proof was supplied). A worker thread parked on disk can no
    longer hold the lock (t_7c5ed02d moved those writes out), so a timeout means
    something pathological: refuse retryably instead of stalling the loop and
    letting the watchdog kill the process. The refusal is an
    ``AuthorityRefusal('runtime_busy')`` — clients/callers such as ``cron.submit``
    retry it.
    """
    if not acquire:
        yield
        return
    if not store._lock.acquire(timeout=_LOOP_STORE_LOCK_TIMEOUT_S):
        raise AuthorityRefusal(
            'runtime_busy',
            detail=f'SessionStore._lock held >{_LOOP_STORE_LOCK_TIMEOUT_S}s; retry',
        )
    try:
        yield
    finally:
        store._lock.release()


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
    if (adapter := adapters.get(Platform.LOCAL)) is None:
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
    """A refused receipt ``restore_local_session`` already logged with its failing check.

    ``refused_check`` names the check that proved the refusal FINAL (set when
    ``wake.permanent_receipt_check`` matches), so the mark stays visible to wake producers
    when the exception is re-raised from the process-wide record."""

    refused_check: str | None = None


# Sessions whose FIRST receipt-refused WARNING in this process carried the caller chain
# (t_6fd3748f): ``local-5b43e18a…`` produced 2,897 identical WARNINGs in one day and none of
# them named who asked — its hammerer was found only by hand-grep. Bounded by distinct
# refused sids per process, the same shape (and scale) as ``_permanent_receipt_refusals``.
_attributed_receipt_refusals: set = set()


def _caller_attribution(limit: int = 6) -> str:
    """module:function:line of the frames outside this module — the producer chain that asked
    for this receipt — carrying no locals and no argument values. Same shape as
    ``agent/runtime_session_store._caller_summary``, replicated because gateway does not
    import agent/."""
    own, frames, frame = __name__, [], sys._getframe(1)
    while frame is not None and len(frames) < limit:
        module = frame.f_globals.get('__name__', '?')
        if module != own:
            frames.append(f'{module}:{frame.f_code.co_name}:{frame.f_lineno}')
        frame = frame.f_back
    return ' <- '.join(frames) or 'unknown'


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


def _checked_entry(authority, receipt, source, route):
    """*receipt*'s entry, once its route, origin and stored identity are this authority's."""
    if receipt['route'] != route:
        raise ValueError('route mismatch')
    entry = SessionEntry.from_dict(receipt['entry'])
    # Older local receipts omitted the served profile from the origin. The receipt's
    # route already matched this authority; fill only that absent field,
    # never accept an explicitly different profile or change the durable route.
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
        # The client only sees the bounded code: gateway.log names the check that refused (#140099).
        # The first refusal per session also names WHO asked: a hammerer that produced 2,897 of
        # these in a day left no stack and had to be found by hand-grep (t_6fd3748f).
        if sid not in _attributed_receipt_refusals:
            _attributed_receipt_refusals.add(sid)
            logging.getLogger(__name__).warning('Local session %s receipt refused: %s [callers: %s]',
                                                sid, _refused_check(exc), _caller_attribution())
        else:
            logging.getLogger(__name__).warning('Local session %s receipt refused: %s', sid, _refused_check(exc))
        if isinstance(exc, AuthorityRefusal):
            raise _ReceiptRefused(exc.reason, field=exc.field, detail=exc.detail) from exc
        raise _ReceiptRefused('storage_unavailable') from exc
    return receipt, source, route, entry, policy


def restore_local_session(authority, sid):
    cached = _permanent_receipt_refusals.get(sid)
    if cached is not None:
        # Refused by a FINAL check earlier in this process (t_a4202026): re-running the restore
        # would read the same immutable rows to the same answer, and re-logging it produced
        # 15k WARNINGs/day behind one dead receipt. The stored exception carries the original
        # raise-site, so every consumer's log and permanence proof sees the check that fired.
        raise cached
    try:
        prepared = prepare_local_session(authority, sid)
        return publish_local_session(authority, sid, prepared)
    except _ReceiptRefused as refused:
        from gateway.wake import permanent_receipt_check, refusal_proven_permanent
        if (check := permanent_receipt_check(refused)) is not None:
            refused.refused_check = check  # the proof survives for the producer's log
            _permanent_receipt_refusals[sid] = refused
        elif refusal_proven_permanent(refused):
            # The REASON itself is final (wake.PERMANENT_REFUSAL_REASONS — e.g. 'not_found' for a
            # receipt the whole store proves absent, t_6fd3748f). No ``refused_check`` mark: that
            # one claims lineage proof, and PERMANENT_RECEIPT_CHECKS stays untouched. But the
            # record still applies — these rows never change on their own, and admit_route_wake
            # answers LOCAL producers from it; without it the route miss returns False, the
            # notifier sees no reason, and its cursor rewinds forever.
            _permanent_receipt_refusals[sid] = refused
        raise


def publish_local_session(authority, sid, prepared, *, route_proof=None):
    """Publish on the owner loop. Startup supplies a locked, read-only route proof."""
    from gateway.session_authority import LiveSession
    from gateway.session_local import LocalSessionAdapter
    receipt, source, route, entry, policy = prepared
    chat_id, target, store = source.chat_id, entry.session_id, authority.runner.session_store
    adapter = local_adapter(authority)
    if not isinstance(adapter, LocalSessionAdapter) or adapter.authority is not authority:
        raise AuthorityRefusal('runtime_draining')
    live = authority.sessions.get(sid)
    from gateway.session_history_mount import is_history_mount
    if live is None or is_history_mount(live):
        source = adapter.kept_source(source)
        with _store_lock_or_busy(store, route_proof is None):
            if route_proof is None:
                store._ensure_loaded_locked()
            current = store._entries.get(route)
            if current is not None and current.session_id != target:
                if not (_stray_route_target(authority, receipt, current.session_id)
                        if route_proof is None else route_proof[1]):
                    raise AuthorityRefusal('admission_conflict')
                current = None
            # The receipt is the creation copy; a persisted entry for the same target keeps the
            # route's explicit ``/yolo`` toggle (an OFF over a ``--yolo`` launch must survive a
            # cold restore). An untoggled entry stays None and keeps following the launch policy.
            if current is not None:
                entry.yolo = current.yolo
            entry.origin = source
            store._entries[route] = entry
        adapter.policies[chat_id] = policy
        if live is None:
            authority.sessions[sid] = LiveSession(source, route)
            authority.retired_local.discard(sid)  # back in memory (session_retirement)
        else:
            # A read-only view opened before the adoption (a metadata read, another viewer) becomes the
            # adopted conversation in place, so its viewers keep their subscriptions (as restore_api_session).
            live.source, live.route = source, route
        adapter.register_source(source)
    elif (not adapter.authorize_source(live.source)
          or live.source.to_dict() != source.to_dict()
          or adapter.policies.get(chat_id) != policy):
        raise AuthorityRefusal('storage_unavailable')
    elif _route_already_restored(store, route, target, receipt.get('lineage', [sid])):
        pass  # every claim of a live session lands here: no write, so no wait on the store lock
    else:
        with _store_lock_or_busy(store, route_proof is None):
            current = store._entry_locked(route) if route_proof is None else store._entries.get(route)
            if current is None:
                # A route the loaded store cannot see (an older release's scope, a pruned row) is the
                # receipt's to rebuild, as on a cold restore: refusing wedges every claim until a restart.
                entry.origin = source
                store._entries[route] = entry
            elif (current.session_id not in receipt.get('lineage', [sid])
                    and not (_stray_route_target(authority, receipt, current.session_id)
                             if route_proof is None else route_proof[1])):
                raise AuthorityRefusal('admission_conflict')
            else:
                current.session_id = target
    return SessionRef(authority.profile_id, sid)


def _route_already_restored(store, route, target, lineage):
    """The loaded route already names *target*, a lineage member: the locked branch would only
    re-assign the same id. Read without ``store._lock`` (one dict lookup, atomic under the GIL),
    because worker threads hold that lock across state.db writes and the restore runs on the loop.
    Any other shape takes the lock and is re-checked there."""
    current = store._entries.get(route)
    return current is not None and current.session_id == target and target in lineage


def transcript_target(authority, ref):
    """The current physical transcript of logical *ref* (a local receipt's entry, else the tip)."""
    live = authority.sessions[ref.session_id]
    if live.source is not None and live.source.platform == Platform.LOCAL:
        restore_local_session(authority, ref.session_id)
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
    """``local_history``'s lineage read, off the owner loop; the locked part re-reads only the live tip."""
    target = transcript_target(authority, ref)
    return target, await asyncio.to_thread(display_rows, authority_persistence(authority), target)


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
    groups, pending, shown = [], [], 0
    for row in display:
        if row['_row_id'] in current:
            groups.append(pending)
            pending, shown = [], shown + 1
        else:
            pending.append({**row, 'archived': True})
    shown_ids = {row['_row_id'] for row in display} & current
    rows, seen = [], 0
    for row in sorted(live, key=lambda r: r['_row_id']):
        if row['_row_id'] in shown_ids:
            rows.extend(groups[seen])
            seen += 1
        rows.append(row)
    return rows + pending


def local_history(authority, ref, prepared=None):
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
    (``display_rows``), the first row carries ``archived_truncated: true``.
    """
    store = authority_persistence(authority)
    target = transcript_target(authority, ref)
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
    row = store.sessions.get(target)
    if row is not None and row.end_reason is not None:
        store.sessions.reopen(target)


def reset_local_session(store, old_entry, session_id, now, display_name):
    """Local reset: authority transaction OFF ``_lock``, then a fenced route publish.

    ``reset_target`` is a state.db transaction (it queues behind the writer
    mutex), so ``reset_session`` releases ``_lock`` before calling this (t_29986836).
    The publish lands only while the route still points at the parent this reset
    replaced: the committed transaction moved the authority's target to the child,
    so the route must follow — unless a concurrent heal already moved it, in which
    case that value wins and this call does not graft a stale route back over it.
    """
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
        if current is old_entry or (current is not None and current.session_id == old_entry.session_id):
            store._entries[old_entry.session_key] = entry
    return entry


# Receipts this process has seen refused FINAL: either by a lineage check in
# ``wake.PERMANENT_RECEIPT_CHECKS`` or by a reason in ``wake.PERMANENT_REFUSAL_REASONS``
# (t_a4202026, t_6fd3748f). The store rows behind such a refusal do not change on their own, so
# a second restore would answer identically: the background completion path keeps the refusal
# here and answers every later wake from it — one WARNING per session per process, then quiet.
# A gateway restart clears it and may re-check once. Direct callers (a viewer's touch, startup
# recovery) still get the refusal raised.
_permanent_receipt_refusals: dict = {}


def permanent_receipt_refusal(session_id):
    """The permanent refusal recorded for *session_id* in this process, else None.
    Read-only and cheap: wake producers consult it before falling through to a path that
    rewinds forever. The stored exception keeps its original raise-site traceback, so the
    producer's log names the same check the first refusal did."""
    return _permanent_receipt_refusals.get(session_id)


def restore_completion_route(runner, session_key):
    """Background work that outlived its local session reports after a restart: boot left that ended
    session unrestored, so restore it first, as ``authorize`` does on a viewer's first touch, and its
    completion is noted on it as before. Anything else is left to the delivery's own checks.

    A receipt refused by a FINAL check (``wake.PERMANENT_RECEIPT_CHECKS``) is recorded and never
    re-attempted in this process: the stored rows behind it do not change on their own, and the old
    suppress-without-record turned one dead receipt into ~36 restores and WARNINGs a minute, forever
    (t_a4202026). One WARNING per session per process, then quiet — ADR-239's ``announce()`` pattern
    on the llmbox side; a gateway restart clears the record and may re-check once. Transient refusals
    are NOT recorded: they may clear, and stay today's suppress-and-let-the-producer-retry."""
    from gateway.run import _parse_session_key
    from gateway.session_authorities import active_authority
    authority, parsed = active_authority(runner), _parse_session_key(session_key) or {}
    if authority is None or parsed.get('platform') != Platform.LOCAL.value or parsed['chat_id'] in authority.sessions:
        return
    if parsed['chat_id'] in _permanent_receipt_refusals:
        return  # the restore and its WARNING ran once in this process, not once per producer wake
    with contextlib.suppress(AuthorityRefusal):
        restore_local_session(authority, parsed['chat_id'])


def _messaging_lanes():
    """Every source label ``_messaging_platform`` names a messaging lane for: the platform values and the
    bundled (by directory and manifest name) and registered plugin platforms."""
    from gateway.platform_registry import platform_registry
    from gateway.session_route_recovery import _messaging_platform
    names, aliases = Platform._scan_bundled_plugin_platforms()
    labels = {platform.value for platform in Platform} | names | set(aliases) | platform_registry.registered_names()
    return frozenset(label for label in labels if _messaging_platform(label) is not None)


def release_handed_off_receipts(store, *, epoch):
    """Boot heal for #143286: an older build's ``/handoff`` (or a platform ``/resume``) moved a local
    session onto a messaging lane but kept its local receipt, so every open, pin or rename refused it
    (``stored identity mismatch``) and its title never resolved. Retire each such receipt, so the row
    restores from its route like any other platform session, and move the rest of its conversation
    there with it. Only receipts whose CURRENT target a messaging lane now holds: any other refused
    receipt stays as it is, logged when it is touched. *store* is the storage interface handle."""
    for owner, (target, source) in store.bindings.release_handed_off_receipts(epoch=epoch, lanes=_messaging_lanes()).items():
        logging.getLogger(__name__).info(
            'Local session %s was handed off to %s (row %s); released its local receipt', owner, source, target)


def local_receipt_ids(authority):
    """The receipts boot restores: an open row (or one compressed away, for its catch-up), unsettled input
    or a stored close. An ended session keeps its receipt and stays resumable; ``authorize`` restores it
    on first touch, so the live registry no longer grows with every session ever opened (#143547 LC-36)."""
    return authority_persistence(authority).bindings.boot_session_ids()


def recover_local_sessions(authority, *, schedule=False):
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
        from gateway.session_viewer_close import rearm_persisted_closes, settle_viewer_close
        from gateway.session_runtime_workers import track_mutation
        for sid in rearm_persisted_closes(authority):
            authority._schedule(SessionRef(authority.profile_id, sid))
            if any(row.status == 'unknown' for row in authority_persistence(authority).admissions.list(session_id=sid)):
                # A hard-killed owner's turn: the drain pauses on it, so the close resolves it.
                track_mutation(authority, settle_viewer_close(authority, sid))
        from gateway.session_viewer_close import arm_startup_orphan_closes
        arm_startup_orphan_closes(authority, orphans)
