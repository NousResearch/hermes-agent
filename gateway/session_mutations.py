"""Action-specific authority mutations, shared by WS and authenticated HTTP.

No legacy slash handler is executed after a receipt: those handlers own separate
transactions. Local reset prepares its replacement in the receipt transaction;
branch/compress/model still require their own prepared runtime publication.
"""
import asyncio
import logging
import time
from contextlib import nullcontext
from functools import partial

from gateway.session_messaging_compress import is_chat_compress
from gateway.session_messaging_picks import CHAT_PICKS, is_chat_pick
from gateway.session_persistence import authority_persistence, owner_rule
from gateway.user_device_bridge import release_session_devices
from persistence.authority.vocabulary import CRON_PRINCIPAL_ID
from persistence.core.errors import MUTATION_GUARD_REFUSALS, AuthorityRefusal

logger = logging.getLogger(__name__)

_METADATA = frozenset({'rename', 'archive', 'sidebar'})
# Prepared off the commit like model, then published as a new frozen policy.
_POLICY = frozenset({'model', 'reasoning', 'workspace', 'editor_mcp', 'edit_policy'})
# Commits whose next request re-sends the whole prompt (a route switch, a compaction, a new session).
_CACHE_REWRITES = frozenset({'model', 'reset', 'compress'})
# Controls that leave the transcript alone authorize on the lineage owner (see ``_owner_ref``).
_OWNER_AUTHORIZED = _METADATA | {'delete'}
_FIELDS = frozenset({'session_id', 'request_id', 'expected_revision', 'operation', 'payload'})


def _authorize_import(authority, actor, ref, params):
    """Import authorization; returns the imported session ids the write must claim."""
    if actor.profile_id != authority.profile_id or ref.profile_id != authority.profile_id:
        raise AuthorityRefusal('profile_mismatch')
    if 'session:create' not in actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    from persistence.authority.runtime import parse_mutation
    from session_rules.imports import validate_import_payload
    parse_mutation('import', params['payload'])
    normalized, errors = validate_import_payload(params['payload']['sessions'])
    if errors:
        raise AuthorityRefusal('invalid_params')
    return tuple(item['session']['id'] for item in normalized)


def _authorize_control(authority, actor, ref, params, owner=None):
    """Control authorization; True when the session is cold history the write must claim. *owner* is
    ``_owner_ref``'s answer when the caller already resolved it (one read per mutation, not two)."""
    if actor.profile_id != authority.profile_id or ref.profile_id != authority.profile_id:
        raise AuthorityRefusal('profile_mismatch')
    if 'session:control' not in actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    cold_history = False
    # A receipt authorizes only its original principal's exact retry; the
    # transaction still verifies the entire digest and current epoch.
    store = authority_persistence(authority)
    if not store.runtime.has_mutation_receipt(actor.subject, ref.session_id, params['request_id']):
        ref = owner or _owner_ref(authority, ref, params)
        if ref.session_id not in authority.sessions:
            # Import receipts confer ownership; merely knowing an old ID does not: unclaimed history needs the
            # login that created it or a same-profile native transport (the registry's answer).
            try:
                cold_history = store.bindings.authorize_history(
                    session_id=ref.session_id, profile_id=actor.profile_id, subject=actor.subject,
                    may_create='session:create' in actor.capabilities,
                    native_transport=getattr(authority, '_native_legacy_transports', {}).get(actor.transport_id) == actor,
                    owner=owner_rule())
            except AuthorityRefusal as exc:
                # #143845: a finished cron run's row carries the automation principal or no owner, so the
                # claim check refused the operator's delete/archive/pin, which claim nothing. The read gate
                # below mounts it for an operator only, and ``require_history_leaf`` still keeps a row with
                # children; any other row, or a person's stamp, stays refused here.
                row = store.sessions.get(ref.session_id)
                if (exc.reason != 'permission_denied'
                        or params.get('operation') not in {'delete', 'archive', 'sidebar'}
                        or 'session:operator' not in actor.capabilities
                        or row is None or row.source != 'cron'
                        or row.user_id not in (None, '', CRON_PRINCIPAL_ID)):
                    raise
        if not cold_history:
            operation = params.get('operation')
            if operation in {'delete', 'archive', 'sidebar'}:
                from gateway.session_local_recovery import LocalSessionGone, _ReceiptRefused
                # The read gate mounts a cold row first, so the checks below see what it is.
                try:
                    authority.authorize(actor, ref, 'session:read')
                except _ReceiptRefused as exc:
                    # Only a receipt that cannot be read back (``storage_unavailable``) leaves delete as the way out;
                    # any other refusal (a stale epoch, a conflict) is the answer for the delete too.
                    if operation != 'delete' or isinstance(exc, LocalSessionGone) or exc.reason != 'storage_unavailable':
                        raise
                    _require_unopenable_owner(authority, actor, ref, exc)
                    return False
            from gateway.session_history_mount import is_history_mount
            if operation == 'delete':
                from gateway.session_history_mount import require_history_leaf
                require_history_leaf(authority, ref.session_id)
            if not (operation in {'delete', 'archive', 'sidebar'} and is_history_mount(authority.sessions[ref.session_id])):
                # Stored history is read-only, but deleting it retires its own lineage only, and
                # archiving or pinning it flags that lineage's rows only.
                authority.authorize(actor, ref, 'session:control')
    return cold_history


def _require_unopenable_owner(authority, actor, ref, refused):
    """A local chat whose stored receipt no longer opens (a legacy binding without its receipt, a row that no longer
    matches it) stays deletable by its owner, as an opened chat is by its source's user (#155582): nothing can repair
    it, so delete is the one way out. The delete write still runs every ledger fence.

    Its owner is who the stored receipt names, as far as it can still be read: its ``principal_id`` (an operator may
    delete any), and its ``route`` must be in this profile's namespace, or *refused* stands. Only a chat whose receipt
    names no principal is its stored row's user's."""
    from gateway.owner_identity import same_owner
    store = authority_persistence(authority)
    row = store.sessions.get(ref.session_id)
    if row is None:
        raise AuthorityRefusal('not_found')
    named = store.bindings.delete_owner(ref.session_id)
    if named.route is not None and not _local_route_of_this_profile(authority, ref.session_id, named.route):
        raise refused
    owner = named.principal_id if named.principal_id is not None else row.user_id
    if not same_owner(owner, actor.subject) and 'session:operator' not in actor.capabilities:
        raise AuthorityRefusal('permission_denied')


def _local_route_of_this_profile(authority, sid, route):
    """Whether *route* is a local route in this authority's session-key namespace. A served secondary may still hold
    the default namespace's ``agent:main:local:`` route its standalone build wrote (``_promote_legacy_local_route``)."""
    from gateway.session import _session_key_namespace
    from gateway.session_local_recovery import _LEGACY_LOCAL_PREFIX, local_source
    profile = local_source(authority, sid, None).profile
    if route.startswith(_session_key_namespace(profile) + ':local:'):
        return True
    return profile not in (None, '', 'default') and route.startswith(_LEGACY_LOCAL_PREFIX)


def _owner_ref(authority, ref, params):
    """A metadata control (rename, archive, pin) or a delete names the listed row, which may be a
    later reset or compression segment of a local conversation; the conversation's creation id owns
    its live session, so control and the session gate are checked on that owner. The write itself
    still names the listed row (a title or archive flag belongs to it; delete takes the lineage).
    Gating only ``delete`` answered rename/archive of a compressed conversation with
    ``storage_unavailable`` (#134889 LC-22, as LC-12 on resume).

    A transcript- or policy-changing operation on a LOCAL session (rewind, reset, compress, a
    policy pick) keeps the listed id: its busy gate, generation fence and eviction are keyed by
    the session it writes, so authorizing it on the owner while writing the segment would bypass
    the owner's FIFO. A segment of a live local owner therefore stays a named refusal for those,
    as on main. A delete of a messaging conversation's later compression segment, or a viewer
    model/reasoning pick or ``/compress`` on it, resolves to its lineage root, where its lane's
    session lives (``messaging_owner_ref``, as resume does)."""
    if params.get('operation') in CHAT_PICKS or params.get('operation') == 'compress':
        # A messaging chat's picks and /compress target its lane's mount (its lineage root): a
        # compression segment names that root. Any other row (e.g. LOCAL) keeps its id.
        from gateway.session_route_recovery import messaging_owner_ref
        return messaging_owner_ref(authority, ref)
    if params.get('operation') not in _OWNER_AUTHORIZED:
        return ref
    from gateway.session_contract import SessionRef
    bindings = authority_persistence(authority).bindings
    if params.get('operation') == 'delete':
        # A damaged chat's segment answers for its owner, whose delete takes the whole chat or refuses (#155582).
        owner = bindings.delete_owner(ref.session_id).owner
    else:
        owner = bindings.lineage_owner(ref.session_id)
    if owner == ref.session_id and params.get('operation') == 'delete':
        from gateway.session_route_recovery import messaging_owner_ref
        return messaging_owner_ref(authority, ref)
    return ref if owner == ref.session_id else SessionRef(ref.profile_id, owner)


def _refuse_archive_of_messaging_chat(authority, ref):
    """A terminal's ``/archive`` moves the terminal to a new chat but not the messaging app, whose next
    message would land in the hidden one. The app's own ``/archive`` moves the app along. A chat the app
    has already left takes no more messages, so it archives like any other."""
    from gateway.config import PLATFORMS_WITHOUT_MESSAGING_INGRESS
    from gateway.session_local import refuse_unless_local_command
    from gateway.session_route_recovery import messaging_owner_ref, superseded_hand_off
    ref = messaging_owner_ref(authority, ref)
    live = authority.sessions.get(ref.session_id)
    source = live.source if live is not None else None
    if (source is not None and source.platform.value not in PLATFORMS_WITHOUT_MESSAGING_INGRESS
            and not superseded_hand_off(authority, ref)):
        refuse_unless_local_command(authority.runner, source, command='archive')


async def mutate_session(authority, actor, ref, params):
    from gateway.session_runtime_workers import track_mutation
    authority._require_admission_open()
    # A request socket can disappear while its writer is inside to_thread. The owner task keeps
    # the session gate until commit AND publication finish, and retirement joins that same task.
    task = track_mutation(authority, _owned_mutation_and_rehome(authority, actor, ref, params))
    return await asyncio.shield(task)


async def _owned_mutation_and_rehome(authority, actor, ref, params):
    # One tracked, shielded task: a cancelled request cannot commit the assignment and skip the move.
    if not _assigns_project(params):
        return await _owned_mutation(authority, actor, ref, params)
    owner = _owner_ref(authority, ref, params)
    live = authority.sessions.get(owner.session_id)
    if live is None:
        result = await _owned_mutation(authority, actor, ref, params)
        # The membership write's read gate may have mounted the row; repair under its lock then.
        live = authority.sessions.get(owner.session_id)
        async with live.mutation_lock if live is not None else nullcontext():
            repaired = await _rehome_gone_workspace(authority, actor, ref, owner, params, result)
    else:
        # The membership write and its repair share the session's mutation lock: no other write
        # lands between them, and the repair reads the membership that write left behind.
        async with live.mutation_lock:
            result = await _mutate_session(authority, actor, ref, params, owner=owner)
            repaired = await _rehome_gone_workspace(authority, actor, ref, owner, params, result)
    if repaired is not result and live is not None:
        authority._schedule(owner)  # the workspace move published a new frozen policy
    return repaired


def _assigns_project(params):
    payload = params.get('payload')
    return (params.get('operation') == 'sidebar' and isinstance(payload, dict)
            and 'project_membership' in payload)


async def _rehome_gone_workspace(authority, actor, ref, owner, params, result):
    """Filing a chat whose working folder is gone in a project also moves it into that project's
    folder. Such a chat refuses every turn, and its refusal names Move to project as the way out,
    but a project assignment is membership metadata only, so the chat stayed bricked after the move
    (a project folder renamed outside Hermes). A chat whose folder still exists keeps it.

    The folder is the chat's CURRENT project's, read from the same row snapshot as the revision the
    move is fenced on, never the request's target: an exact retry of an older assignment (A, after a
    later move to B) replays its stored receipt and must not move the chat into A's folder while the
    sidebar shows B. The caller holds the owner's mutation lock (when the session is live); the
    revision fence still refuses the move if any write landed after that snapshot. Returns *result*,
    or *result* with the post-repair revision when the move committed.
    """
    from gateway.session_policy import restore_policy, workspace_ready
    from hermes_cli.projects_db import active_project_primary_path
    store = authority_persistence(authority)
    row = await asyncio.to_thread(store.sessions.get, owner.session_id)
    project_id = getattr(row, 'project_id', None)
    if not project_id:
        return result  # the chat is in no project now (a later removal won): nothing to re-home into
    try:
        receipt = await asyncio.to_thread(store.bindings.receipt, owner.session_id)
    except AuthorityRefusal:
        return result  # no frozen policy (a messaging chat): nothing to re-home
    if workspace_ready(restore_policy(receipt.policy)):
        return result
    folder = await asyncio.to_thread(active_project_primary_path, store.scope.profile_dir, project_id)
    if folder is None:
        return result
    move = {'session_id': owner.session_id,
            'request_id': f"{params['request_id']}:workspace:{row.runtime_revision}",
            'expected_revision': row.runtime_revision, 'expected_generation': row.runtime_generation,
            'operation': 'workspace', 'payload': {'cwd': folder}}
    try:
        await _mutate_session(authority, actor, owner, move, owner=owner)
    except (AuthorityRefusal, *MUTATION_GUARD_REFUSALS) as exc:
        # The assignment stands; the chat keeps its refusal, which still names the way out.
        logger.warning('Moving session %s into project folder %s refused: %s', owner.session_id, folder,
                       getattr(exc, 'reason', exc))
        return result
    # The client fences its next write on the revision it is answered with: the post-repair one.
    current = await asyncio.to_thread(store.sessions.get, ref.session_id)
    if current is None or not isinstance(result, dict):
        return result
    return {**result, 'revision': current.runtime_revision, 'execution_generation': current.runtime_generation}


async def _owned_mutation(authority, actor, ref, params):
    if (params.get('operation') in {*_POLICY, 'compress', 'reset', 'rewind'}
            and ref.session_id not in authority.sessions and 'request_id' in params):
        _authorize_control(authority, actor, ref, params)
    owner = _owner_ref(authority, ref, params)
    live = authority.sessions.get(owner.session_id)
    if live is None:
        return await _mutate_session(authority, actor, ref, params, owner=owner)
    # Prepared policy/route publication is inseparable from its durable commit
    # for admission and claim: neither may observe a half-published policy.
    if params.get('operation') == 'compress':
        # LOCAL summarization (an LLM call) runs outside the session gate, so a submit or metadata
        # edit is not parked behind it; the commit is revision/generation-fenced under ``commit_lock``.
        # Messaging /compress holds ``commit_lock`` across its write because its transcript rewrite
        # cannot be rolled back before ``commit_chat_pick``. Claims wait on ``claim_gate`` either way.
        async with live.claim_gate:
            result = await _mutate_session(authority, actor, ref, params, commit_lock=live.mutation_lock, owner=owner)
    else:
        async with live.mutation_lock:
            try:
                result = await _mutate_session(authority, actor, ref, params, owner=owner)
            except (AuthorityRefusal, *MUTATION_GUARD_REFUSALS) as exc:
                # A pick on a running session is for the next turn (the running turn keeps its route).
                if (params.get('operation') not in {'model', 'reasoning'}
                        or getattr(exc, 'reason', 'session_busy') != 'session_busy'):
                    raise
                from gateway.session_deferred_pick import defer_pick
                # Its own BEGIN IMMEDIATE: off the loop, like the receipt commit.
                return await asyncio.to_thread(defer_pick, authority, actor, ref, params)
    if (params.get('operation') in {*_POLICY, 'compress', 'reset'}
            and not is_chat_pick(live, params['operation'])
            and not is_chat_compress(live, params['operation'])):
        authority._schedule(ref)
    return result


async def _mutate_session(authority, actor, ref, params, *, commit_lock=None, owner=None):
    if (set(params) - {'expected_generation'} != _FIELDS
            or params['session_id'] != ref.session_id):
        raise AuthorityRefusal('invalid_params')
    operation = params['operation']
    if not isinstance(operation, str) or (operation in _POLICY and params.get('expected_generation') is None):
        raise AuthorityRefusal('invalid_params')
    from gateway.session_local_mcp import private_mutation_payload
    # Editor MCP transport specs (credentials) stay in owner memory; the store sees a fingerprint.
    payload, editor_servers = private_mutation_payload(operation, params['payload'])
    params = {**params, 'payload': payload}
    cold_history = False
    imported_ids = None
    if operation == 'import':
        imported_ids = _authorize_import(authority, actor, ref, params)
    else:
        cold_history = _authorize_control(authority, actor, ref, params, owner)
    if operation == 'archive' and payload.get('archived') is True:
        _refuse_archive_of_messaging_chat(authority, ref)
    if operation == 'branch' and 'session:create' not in actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    if operation == 'sidebar' and 'project_membership' in payload:
        store = authority_persistence(authority)
        if not store.runtime.has_mutation_receipt(actor.subject, ref.session_id, params['request_id']):
            from persistence.authority.runtime import parse_project_membership
            membership = parse_project_membership(payload['project_membership'])
            if membership.state == 'assigned':
                from hermes_cli.projects_db import is_active_project_id
                if not is_active_project_id(store.scope.profile_dir, membership.project_id):
                    raise AuthorityRefusal('invalid_project', field='project_id',
                                           detail=f'unknown or archived project: {membership.project_id}')
    authority._require_admission_open()
    live = authority.sessions.get((owner or ref).session_id)
    if is_chat_pick(live, operation):
        # No frozen policy to commit into: the chat's own /model and /reasoning override (#141152).
        from gateway.session_messaging_picks import apply_chat_pick
        return await apply_chat_pick(authority, ref, owner or ref, live, params, principal_id=actor.subject)
    if is_chat_compress(live, operation):
        # No frozen policy to prepare against: run the chat's own /compress on its lane (#144422).
        from gateway.session_messaging_compress import apply_chat_compress
        return await apply_chat_compress(
            authority, ref, owner or ref, live, params, principal_id=actor.subject, commit_lock=commit_lock)

    history = None
    if cold_history or operation == 'import':
        from persistence.authority.runtime import ClaimHistory, HistoryActor, ImportControl
        from session_rules.legacy_local import login_label
        writer = HistoryActor(actor.profile_id, actor.subject, login_label(actor.subject),
                              'session:create' in actor.capabilities)
        history = ImportControl(writer, imported_ids) if operation == 'import' else ClaimHistory(writer)
    return await write_mutation(authority, ref, params, editor_servers, principal_id=actor.subject, history=history,
                                commit_lock=commit_lock, owner=owner)


def _runtime_owns_authority(authority) -> bool:
    """Whether *authority* is one of its own runner's authorities, so one process coordinates
    both writes of a delete: the receipt commit to the authority's store and the routing retire
    through the runner store's routing index. Raw ``db_path`` equality only ever holds for the
    launch home — the routing index is pinned to the launch home for every profile (#66887) —
    so a multiplexed secondary profile's store never compares equal and each of its deletes
    was refused with ``runtime_coordination_required`` (#138826)."""
    runner = getattr(authority, 'runner', None)
    registry = getattr(runner, 'session_authorities', None)
    if registry is not None:
        return any(a is authority for a in registry)
    return getattr(runner, 'session_authority', None) is authority


async def write_mutation(authority, ref, params, editor_servers, *, principal_id, history=None, commit_lock=None,
                         owner=None, editor_found=None, prepare=None):
    """The writer phase of ``session.mutate``, and of the admission-start editor MCP re-freeze
    (``refreeze_editor_mcp``): fenced prepare, the receipt commit, then its runtime projections.
    The caller authorized the change and holds the session's locks; this takes neither. *history* is the
    history-control write the receipt transaction runs (a cold-history claim or an import's binding).
    *owner*: ``_owner_ref``'s answer, the live session whose viewers an archive parks.
    *editor_found*: what the re-freeze already discovered (``rebind_editor_mcp``'s *found*).
    *prepare*: the owner's own, in place of *operation*'s."""
    from persistence.authority.admissions import GateRefusal
    from persistence.authority.runtime import LocalSnapshot, MutationOutcome, PreparedMutation, parse_mutation
    operation = params['operation']
    live = authority.sessions.get(ref.session_id)
    store = authority_persistence(authority)

    def live_guard():
        if operation in _METADATA or operation == 'import':
            return None
        # Idleness is the ledger's call (require_idle, same transaction). The drain
        # task outlives the final settlement by one loop iteration, so its liveness
        # would refuse a session whose receipt the client already saw as terminal.
        if operation == 'delete':
            session_store = getattr(authority.runner, 'session_store', None)
            if session_store is not None and (session_store._routing_persistence is None
                    or not _runtime_owns_authority(authority)):
                return GateRefusal('runtime_coordination_required')
        if operation in {'rewind', 'reset'} and not callable(getattr(authority.runner, '_evict_cached_agent', None)):
            return GateRefusal('runtime_coordination_required')
        return None

    fields = dict(principal_id=principal_id, session_id=ref.session_id,
                  request_id=params['request_id'], expected_revision=params['expected_revision'],
                  expected_generation=params.get('expected_generation'),
                  command=parse_mutation(operation, params['payload']))

    async def prepare_only():
        # Its own BEGIN IMMEDIATE, so off the loop like the commit below.
        snapshot = await asyncio.to_thread(store.runtime.prepare_mutation, authority.epoch, **fields,
                                           live_guard=live_guard())
        if isinstance(snapshot, MutationOutcome):
            return snapshot.result  # an exact retry: its stored receipt
        return {'snapshot': {'receipt': snapshot.receipt, 'target': snapshot.target,
                             'target_revision': snapshot.target_revision}}

    started = time.monotonic()
    prepared = None
    if operation == 'branch':
        from gateway.session_local_mcp import prepare_branch_editor
        # Discovery launches the child's servers: the fences (receipt, revision, generation, no
        # unknown turn, no compression) answer first.
        prepared, editor_servers = await prepare_branch_editor(authority, ref, editor_servers, prepare_only)
    if operation in {*_POLICY, 'compress'}:
        prepared = await prepare_only()
        if 'snapshot' in prepared:
            from gateway.session_mutation_model import prepare_model
            from gateway.session_mutation_compress import prepare_compress
            from gateway.session_mutation_policy import PREPARE
            from gateway.session_local_mcp import prepare_editor_mcp
            prepare = prepare or {'model': prepare_model, 'compress': prepare_compress, **PREPARE,
                       'editor_mcp': partial(prepare_editor_mcp, servers=editor_servers, found=editor_found)}[operation]
            prepared = await prepare(authority, live, params['payload'], prepared)
            if operation == 'model' and prepared.get('status') == 'noop' and live is not None and live.local_pick:
                # ``/model reset`` onto the model the chat still runs: the user's choice replaces the local pick.
                stored = await store.aio.runtime.deferred_pick(ref.session_id)
                if stored is not None:
                    await store.aio.runtime.forget_deferred_pick(ref.session_id, stored=stored.stored)
                live.local_pick = None
            if prepared.get('status') in {'preview', 'noop', 'confirmation_required'}:
                # ``--preview`` and a compress that removes nothing are read-only reports, and a
                # guarded model target awaits the user's confirmation: no receipt, no publication,
                # no eviction.
                return {'session_id': ref.session_id, 'operation': operation, **prepared}
    applied = False
    result = None
    async with commit_lock or nullcontext():
        if prepared is not None and 'snapshot' not in prepared:
            # Exact retry: the durable receipt is the result. Never re-prepare (compress
            # would summarize again); the runtime repairs below still run, because the
            # first attempt may have committed and then failed before publishing them.
            result = prepared
        else:
            # The receipt transaction is synchronous SQLite: run it off the event loop so a large
            # state.db or a contended writer lock never stalls other clients (main 1769024ca3b).
            guard = live_guard()

            def commit():
                from gateway.session_ingress_media import native_inputs_root
                from session_retention import emit_session_deleted
                outcome = store.runtime.mutate(
                    authority.epoch, **fields, live_guard=guard, history=history,
                    prepared=None if prepared is None else PreparedMutation(
                        LocalSnapshot(**prepared['snapshot']), {k: v for k, v in prepared.items() if k != 'snapshot'}),
                    media_root=str(native_inputs_root()) if operation == 'delete' else None, owner=owner_rule())
                if outcome.gone is not None:
                    emit_session_deleted(store.scope.profile_dir, outcome.gone.session_ids, reason=outcome.gone.reason,
                                         primary=ref.session_id)
                return outcome
            if operation == 'delete':
                from gateway.session_onboarding import ending_run_on_delete
                commit = partial(ending_run_on_delete, store, ref.session_id, commit, persistence=store)
            try:
                from gateway.session_policy import protect_branch_secrets
                # Branch publication below is synchronous from the moment the commit returns.
                with protect_branch_secrets(authority, ref.session_id) if operation == 'branch' else nullcontext():
                    outcome = await asyncio.to_thread(commit)
                result, applied = outcome.result, not outcome.replayed
                if applied and operation == 'compress':
                    # The summary call logs nothing while it runs: mark the commit so a long /compress
                    # reads as finished in agent.log, not hung (#161602). Exact retries replay silently.
                    logger.info('context compression done: session=%s target=%s revision=%s messages=%d in %.1fs',
                                ref.session_id, result.get('target_session_id'), result.get('revision'),
                                len((prepared or {}).get('messages') or ()), time.monotonic() - started)
            finally:
                if operation == 'compress':
                    # Before the projection's boundary eviction ends the resident agent's engine
                    # session; a refused commit only releases a one-off engine.
                    from gateway.session_mutation_compress import finish_compress_engine
                    await finish_compress_engine(authority, prepared, result if applied else None)
        if applied and operation == 'compress' and result['target_session_id'] == result['previous_target_session_id']:
            # Before the projection lets a queued turn run. A rotation's child stores no prompt and builds its own.
            from agent.prompt_refresh import request_refresh_after_compaction
            await asyncio.to_thread(request_refresh_after_compaction, store, result['target_session_id'])
        if applied and operation in {'archive', 'sidebar'} and 'archived' in params['payload']:
            # First, with no await since the commit: no result may find the archived chat still viewed. An
            # exact retry parks nobody, since the user may have reopened the chat meanwhile.
            from gateway.session_viewer_close import park_viewers, unpark_viewers
            if params['payload']['archived']:
                park_viewers(authority, (owner or ref).session_id, announce=owner not in (None, ref))
            else:
                unpark_viewers(authority, (owner or ref).session_id)
        try:
            await _project_result(authority, ref, live, params, result, editor_servers, applied=applied)
        finally:
            # The receipt is committed: a failed projection must not swallow the hook, and an exact
            # retry (applied=False) never refires it.
            if operation == 'compress' and applied and (prepared or {}).get('post_compaction'):
                from gateway.session_mutation_compress import fire_post_compaction_hook
                await fire_post_compaction_hook(authority, prepared, result)
    if operation == 'delete':
        # After the synchronous projections (no yield before retirement), off the loop: the
        # retired-media owner check is a messages-table pass (exact retries repeat it too).
        from session_retention import collect_retired_media
        await asyncio.to_thread(collect_retired_media, store, store.scope.profile_dir)
    return result


async def _project_result(authority, ref, live, params, result, editor_servers, *, applied):
    """A committed receipt's projections, under the writer's commit lock. They are idempotent reads
    of the committed receipt, so exact retries repeat them (like delete's retirement); only the
    one-shot event is fenced."""
    operation = params['operation']
    current = authority_persistence(authority).sessions.get(ref.session_id)
    owns_projection = current is not None and (
        current.runtime_generation == result.get('execution_generation', params.get('expected_generation')))
    if operation == 'compress' and applied and owns_projection:
        # No agent turn ran this compaction: the chat's prompt-cache miss ledger follows it here.
        from agent.prompt_cache_lifecycle.miss import follow_published_compaction
        follow_published_compaction(authority.profile_id, (result.get('previous_target_session_id'), ref.session_id),
                                    result.get('target_session_id'))
    if operation == 'compress' and applied and owns_projection and live is not None:
        # Before the boundary evicts the agent whose compressor holds the running count.
        from gateway.session_usage import note_compression
        note_compression(authority, ref, live, committed_target=result['target_session_id'])
    elif operation == 'reset' and applied and live is not None:
        live.compression_count = 0  # a fresh conversation, as main's /new builds a fresh agent
    if editor_servers is not None and (operation == 'branch' or owns_projection):
        # Before the policy publication below, so no execution sees the policy without them.
        from gateway.session_local_mcp import install_editor_mcp
        install_editor_mcp(authority, result.get('branched_session_id', ref.session_id), editor_servers)
        if operation == 'editor_mcp' and not editor_servers:
            # An empty selection: the old servers must not keep running for a viewer.
            from gateway.session_local_mcp import retire_editor_mcp
            await asyncio.to_thread(retire_editor_mcp, authority, ref.session_id)
    if operation not in {*_POLICY, 'reset', 'compress', 'rewind'} or owns_projection:
        if operation == 'workspace':
            # Main's move drops the terminal environment so the next command starts in the new folder: the
            # route-keyed one a turn built and the cwd its commands recorded, which would win over the move.
            # Off-loop (a remote teardown takes seconds) and before the policy publishes and the queue runs,
            # so no turn starts on the old environment.
            from gateway.session_policy_refresh import drop_session_terminal
            try:
                await asyncio.to_thread(drop_session_terminal, authority, ref)
            except Exception:  # health: allow BLE001 -- the move is committed: it must still publish
                logger.warning('Session %s moved without dropping its terminal environment', ref.session_id,
                               exc_info=True)
        _project_committed(authority, ref, operation, result)
    if live is not None:
        if operation == 'rewind' and owns_projection:
            authority.runner._evict_cached_agent(live.route)
            # The removed turn may hold the result an "unchanged" stub points at.
            from agent.tool_guardrails import _reset_read_dedup_caches
            from gateway.session_ancillary import physical_target
            target = physical_target(authority, ref)
            _reset_read_dedup_caches(target, session_id=target)
        if applied:
            live.event_stream.publish(ref.session_id, result, event_type='session.updated')
            from gateway.session_local_mcp import announce_tools_changed
            announce_tools_changed(live, ref.session_id, result)


def _project_committed(authority, ref, operation, result):
    """Publish a committed receipt's runtime projections (safe to repeat on exact retry)."""
    if operation == 'model' and ref.session_id in authority.sessions:
        authority.sessions[ref.session_id].local_pick = None  # this commit replaced (or is) the waiting pick
    if operation in _POLICY:
        from gateway.session_local import publish_local_policy
        # The edit policy is read per edit, never by the built agent: it keeps its agent (and prompt cache).
        publish_local_policy(authority, ref.session_id, evict=operation != 'edit_policy')
        # A drain that ran while the receipt committed off-loop saw the new stored policy beside
        # the old live one and paused; with both now equal, queued input must run, not wait for
        # the next submit or restart.
        authority._schedule(ref)
    if operation == 'reasoning' or (operation == 'model' and 'effort' in result):
        # The picked level is the policy's now; a typed /reasoning override must not shadow it, nor an older
        # command still waiting for a turn boundary.
        authority.runner._set_session_reasoning_override(authority.sessions[ref.session_id].route, None)
        authority.sessions[ref.session_id].pending_reasoning = None
    if operation == 'workspace':
        # The committed folder is newer than a project tool move still waiting for the turn boundary.
        authority.sessions[ref.session_id].pending_workspace = None
    if operation in {'model', 'reasoning', 'workspace', 'edit_policy'}:
        # Every viewer repaints its model, reasoning pill or workspace from the published policy,
        # as main's _emit_session_info did after the live change.
        from gateway.session_local import publish_local_session_info
        publish_local_session_info(authority, ref)
    if operation == 'branch':
        from gateway.session_local_recovery import restore_local_session
        restore_local_session(authority, result['branched_session_id'])
    if operation in {'reset', 'compress'}:
        from gateway.session_local_recovery import restore_local_session
        restore_local_session(authority, ref.session_id)
        route = authority.sessions[ref.session_id].route
        if operation == 'reset':
            # The user ended this chat: its prepared summary must not be saved for it as the agent closes.
            from agent.compaction.modes.prepared import forget_for_agent, forget_saved
            from gateway.run import _cached_agent_for_hygiene
            forget_for_agent(_cached_agent_for_hygiene(authority.runner, route))
            # A summary an evicted agent already saved goes too. Agents save on the transcript row they ran
            # on, the reset's previous target, not on the logical session id.
            for saved_on in dict.fromkeys((result.get('previous_target_session_id'), ref.session_id)):
                forget_saved(authority_persistence(authority), saved_on)
        # A session boundary, not a resource evict: memory providers get on_session_end first.
        evict = getattr(authority.runner, '_evict_cached_agent_at_boundary', None) or authority.runner._evict_cached_agent
        evict(route)
        # Publish the prepared entry, not just its target ID, so fresh-reset and
        # per-session counters match cold recovery in this process too.
        from gateway.session import SessionEntry
        store = authority.runner.session_store
        entry = SessionEntry.from_dict(authority_persistence(authority).bindings.receipt(ref.session_id).entry)
        entry.origin = authority.sessions[ref.session_id].source
        store.publish_external_route(entry)
    if operation == 'delete':
        # Repeat local retirement on an exact retry too: publication may have
        # failed after the transaction committed. Never repeat the event.
        retire_live_sessions(authority, result['deleted_ids'], require_fence=True)
    if operation in _CACHE_REWRITES and (live := authority.sessions.get(ref.session_id)) is not None:
        from gateway.session_usage import publish_cold_cache
        publish_cold_cache(live, ref.session_id)


def retire_live_sessions(authority, session_ids, *, require_fence=False):
    """Drop committed deletions from this owner's memory: routes, launch secrets, live sessions
    and their cached agents. Shared by canonical delete and the owner-run bulk prune.
    ``require_fence``: refuse ``storage_unavailable`` when the shared routing fence could not be
    written (canonical delete, whose exact retry replays the receipt and repeats this call)."""
    store = getattr(authority.runner, 'session_store', None)
    fence_error = None
    if store is not None:
        store.retire_runtime_sessions(session_ids)
        # The delete transaction fenced and dropped routes in the owning store; a multiplexed
        # secondary's routes live in the launch home's shared index, so the store fences them
        # there too (fences + drop in one transaction). Without the fence in THAT database a
        # whole-index snapshot taken before this delete and saved after it restored the route
        # (#138826). The fence is keyed by this profile's routing namespace, so the launch
        # profile never takes it for its own deletion, and it ages out with a sweep's marker.
        # A failure surfaces after the rest of the cleanup: an exact retry replays the
        # committed receipt and repeats this fence.
        routing = getattr(store, '_routing_persistence', None)
        if session_ids and routing is not None and routing.scope != authority_persistence(authority).scope:
            try:
                from gateway.session import _session_key_namespace
                registry = getattr(authority.runner, 'session_authorities', None)
                profile = registry.profile_name(authority) if registry is not None else None
                store.fence_retired_routes(
                    session_ids, namespace=_session_key_namespace(profile).split(':', 1)[1],
                    expiring=authority_persistence(authority).runtime.expiring_retirements(session_ids))
            except Exception as exc:
                logger.warning('could not fence shared routing rows for deleted sessions', exc_info=True)
                fence_error = exc
        # The dropped routes stay in sessions.json until the next full save, which an idle gateway
        # may not make before a prune's fence ages out; the next start would then import them back.
        # Strip them now, after the fences, whatever write_sessions_json says.
        strip = getattr(store, 'strip_retired_mirror_routes', None)
        if session_ids and callable(strip):
            try:
                strip(session_ids)
            except Exception:
                logger.warning('could not strip retired routes from sessions.json', exc_info=True)
    from gateway.session_policy import release_launch_secrets, release_session_workspaces
    release_launch_secrets(authority, session_ids)
    release_session_workspaces(authority, session_ids)
    from agent.subagents.background import allow_for_session
    from gateway.session_vault_prompt import release_unlocks
    for sid in session_ids:
        # A closed session's refusal of new delegations (session_viewer_close) goes with its live state.
        allow_for_session((authority.profile_id, sid))
        # So do the password managers it unlocked: this path never reaches the viewer-close settle.
        release_unlocks(sid)
        candidate = authority.sessions.pop(sid, None)
        if candidate is None and sid in getattr(authority, 'retired_routes', ()):
            # A conversation retirement let go: its cached agent, and what the local adapter keeps for it.
            from gateway.session_retirement import forget_retired
            forget_retired(authority, sid)
        elif candidate is not None:
            getattr(authority, 'retired_routes', {}).pop(sid, None)
        if candidate is not None:  # a detached conversation's route is its own key
            evict = getattr(authority.runner, '_evict_cached_agent', None)
            if callable(evict):
                evict(candidate.route)
            from gateway.session_local import forget_live_session
            forget_live_session(authority, sid, candidate)
            if candidate.detached:  # the ids its key owned in the store (session_detached.detached_entry)
                from gateway.session_detached import drop_owner_hints
                drop_owner_hints(authority.runner.session_store, candidate.route)
    from gateway.session_local_mcp import release_editor_mcp
    release_editor_mcp(authority, session_ids)
    from gateway.session_worker_construct import release_session_prefill
    release_session_prefill(authority, session_ids)
    release_session_devices(authority, session_ids)
    if fence_error is not None and require_fence:
        raise AuthorityRefusal('storage_unavailable') from fence_error
