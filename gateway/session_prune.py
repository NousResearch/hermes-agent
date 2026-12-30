"""``session.prune``: the owner runs `hermes sessions prune` for its own store.

The CLI computes the filters and shows the preview from a read-only view; the delete itself is
this owner's write, through the same ``prune_sessions`` / ``retire_prunable`` path housekeeping
uses (busy sessions and the logical owner of a retained reset child are skipped). A CLI writing
the store under a live gateway would be a second writer, so it never does.

A standalone dashboard's bulk delete (``ids``) and delete-empty sweep (``empty``) come here for the
same reason: the owner runs the store calls those routes run when no gateway owns the home.
"""
import asyncio
from pathlib import Path

from persistence.core.errors import AuthorityRefusal

_SCALARS = (type(None), bool, int, float, str)


def _filters(raw):
    from hermes_cli.session_filters import REMOVED_COST_FILTERS, removed_cost_filter_error
    from persistence.housekeeping.maintenance import PRUNE_FILTER_NAMES
    if isinstance(raw, dict):
        # A CLI from before the cost bounds were removed sends both, as None when unused.
        for name in REMOVED_COST_FILTERS:
            if raw.get(name) is not None:
                raise AuthorityRefusal('invalid_params', field=name, detail=removed_cost_filter_error(name))
        raw = {name: value for name, value in raw.items() if name not in REMOVED_COST_FILTERS}
    if (not isinstance(raw, dict) or set(raw) - (PRUNE_FILTER_NAMES | {'older_than_days'})
            or not all(isinstance(value, _SCALARS) for value in raw.values())):
        raise AuthorityRefusal('invalid_params')
    return dict(raw)


async def prune(connection, ref, params):
    authority, actor = connection.authority, connection.actor
    # Store-wide deletion across every principal's rows: the local operator only (a ticket from
    # this host's private control socket), never a remote or browser grant.
    if not connection.native_owner or 'session:operator' not in actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    if actor.profile_id != authority.profile_id:
        raise AuthorityRefusal('profile_mismatch')
    never_active, ids = params.get('never_active_days'), params.get('ids')
    never_source = params.get('never_active_source')
    modes = ('filters' in params, never_active is not None, ids is not None, params.get('empty') is True)
    if sum(modes) != 1 or (
            never_active is not None and (isinstance(never_active, bool) or not isinstance(never_active, (int, float))
                                          or never_active < 0)) or (
            never_source is not None and (never_active is None or not isinstance(never_source, str) or not never_source)) or (
            ids is not None and (not isinstance(ids, list) or len(ids) > 500
                                 or not all(isinstance(sid, str) and sid for sid in ids))):
        raise AuthorityRefusal('invalid_params')
    filters = _filters(params['filters']) if 'filters' in params else None
    authority._require_admission_open()
    from gateway.session_runtime_workers import track_mutation
    task = track_mutation(authority, _apply(authority, filters, never_active, ids, modes[3], never_source))
    return await asyncio.shield(task)


async def _apply(authority, filters, never_active, ids=None, empty=False, never_source=None):
    from hermes_constants import get_hermes_home
    from gateway.session_ingress_media import native_inputs_root
    from gateway.session_mutations import retire_live_sessions
    from gateway.session_persistence import authority_persistence
    from persistence.housekeeping.maintenance import PruneCriteria
    from session_retention import after_sessions_removed
    store = authority_persistence(authority)
    # Same transcript dir the CLI's local prune unlinks under (dispatch runs in the owner's scope).
    sessions_dir = Path(get_hermes_home()) / 'sessions'
    media_root = str(native_inputs_root())

    def prune_never_active():
        outcome = store.routing.prune_never_active(older_than_days=float(never_active), source=never_source, media_root=media_root)
        if outcome.deleted_ids or outcome.sessions_skipped:  # the delete ran: its post-commit work follows
            single = len(outcome.deleted_ids) == 1 and not outcome.sessions_skipped
            after_sessions_removed(store, store.scope.profile_dir, outcome.removed_ids, reason='delete',
                                   primary=outcome.deleted_ids[0] if single else None, sessions_dir=sessions_dir)
            store.routing.sweep_routing_entries_for_sessions(outcome.deleted_ids)
        return outcome

    def prune_sessions():
        bounds = {key: filters[key] for key in ('older_than_days', 'source') if key in filters}
        criteria = PruneCriteria(**{key: value for key, value in filters.items() if key not in bounds})
        def _run_cleanup(ids):
            try:
                after_sessions_removed(store, store.scope.profile_dir, ids, reason='prune',
                                       sessions_dir=sessions_dir)
            except Exception as cleanup_exc:
                cleanup_exc.__dict__['committed_ids'] = ids
                raise

        try:
            outcome = store.maintenance.prune_sessions(
                **bounds, criteria=criteria, exclude_active_write_guards=True, media_root=media_root)
        except Exception as exc:
            if committed := getattr(exc, 'committed_ids', None):
                _run_cleanup(committed)
            raise
        _run_cleanup(outcome.deleted_ids)
        return outcome

    def delete_named(named_ids):  # the dashboard's bulk delete (``hermes_cli/web_routers/sessions.py``)
        outcome = store.sessions.delete_many(named_ids, skip_guarded=True, include_compression_chain=True,
                                             media_root=media_root)
        unique = list(dict.fromkeys(named_ids))
        after_sessions_removed(store, store.scope.profile_dir, outcome.removed_ids, reason='delete',
                               primary=unique[0] if len(unique) == 1 else None)
        return outcome

    def delete_empty():  # the dashboard's delete-empty sweep
        removed = store.sessions.delete_empty(media_root=media_root)
        after_sessions_removed(store, store.scope.profile_dir, removed, reason='empty_sweep',
                               sessions_dir=sessions_dir)
        return removed

    if ids is not None:
        outcome = await asyncio.to_thread(delete_named, ids)
        retire_live_sessions(authority, list(outcome.removed_ids))
        return {'deleted': outcome.deleted, 'skipped_ids': list(outcome.skipped_guarded)}
    if empty:
        removed = await asyncio.to_thread(delete_empty)
        retire_live_sessions(authority, list(removed))
        return {'deleted': len(removed)}
    if filters is None:
        outcome = await asyncio.to_thread(prune_never_active)
        result = {'deleted': outcome.sessions_deleted, 'routing_deleted': outcome.routing_entries_deleted,
                  'skipped': outcome.sessions_skipped}
    else:
        try:
            outcome = await asyncio.to_thread(prune_sessions)
        except Exception as exc:
            committed = getattr(exc, 'committed_ids', None)
            if committed:
                retire_live_sessions(authority, list(committed))
            raise
        result = {'deleted': outcome.count}
    retire_live_sessions(authority, list(outcome.deleted_ids))
    return result
