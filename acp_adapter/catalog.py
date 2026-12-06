"""ACP historical catalog without storage initialization or an execution owner."""
from pathlib import Path

from persistence_assembly import open_persistence_reader, profile_scope, store_exists
from acp_adapter.session import (
    _normalize_cwd_for_compare, _parse_model_config, _session_info, _updated_at_sort_key,
)


def _store_scope(home):
    """The profile scope of *home*, a profile's folder."""
    return profile_scope(home=Path(home))


def read_catalog_rows(home):
    scope = _store_scope(home)
    if not store_exists(scope):
        return {}
    from persistence.conversation.sessions import SessionQuery, SessionWindow
    # Only interactive local histories have a writable cross-surface resume path.
    with open_persistence_reader(scope.profile_dir) as persistence:
        query = SessionQuery(sources=("acp", "cli", "tui", "gui", "desktop", "local"),
                             local_created_sources=("acp", "cli", "tui", "gui", "desktop"))
        owners = _local_owners(persistence)
        rows = []
        offset = 0
        while True:
            entries = persistence.sessions.list_sessions(query, SessionWindow(limit=1000, offset=offset))
            rows.extend(entry.as_list_row() for entry in entries
                        if _owned_interactive_row(persistence, entry.session, owners))
            if len(entries) < 1000:
                break
            offset += len(entries)
        return {str(row["id"]): dict(row) for row in rows}


def _owned_interactive_row(persistence, row, owners):
    """Use resume's existing owner rules without adopting or restoring a session."""
    from gateway.session_local_migration import legacy_row
    from gateway.session_persistence import owner_rule
    from persistence.core.errors import AuthorityRefusal
    from session_rules.legacy_local import binding_names, same_owner, validate_legacy_row
    from persistence_assembly import store_owner_name

    rule = owner_rule()
    own_profile = store_owner_name(persistence.scope.profile_dir) or 'default'
    if row.profile_name not in (None, '', own_profile):
        return False
    owner = owners.get(row.session_id)
    marks = persistence.bindings.binding_marks(row.chat_id or row.session_id)
    if row.source == 'local' or owner is not None or marks.policy:
        owner = owner or row.chat_id or row.session_id
        if not persistence.bindings.binding_marks(owner).policy:
            return False
        receipt = persistence.bindings.receipt(owner)
        return same_owner(receipt.principal_id, rule.host_subject, rule)
    try:
        validate_legacy_row(own_profile, legacy_row(row), subject=rule.host_subject, rule=rule)
    except AuthorityRefusal:
        return False
    binding = persistence.bindings.history_binding(row.session_id)
    return binding is None or binding_names(binding, rule.host_subject, rule)


def _local_owners(persistence):
    """Physical id -> retained logical owner, from each private local creation receipt's lineage.
    A canonical reset or compression advances the receipt's physical target but keeps policy/FIFO
    on the creation id. Legacy reset histories have no receipt and stay independent chats."""
    owners = {}
    for receipt in persistence.bindings.list_lineages():
        for physical in receipt.lineage:
            owners[physical] = receipt.owner
    return owners


def read_local_owners(home):
    scope = _store_scope(home)
    if not store_exists(scope):
        return {}
    with open_persistence_reader(scope.profile_dir) as persistence:
        return _local_owners(persistence)


def logical_session_id(home, session_id):
    """The authority's logical id for an id an editor already holds: compression and a canonical
    reset advance the physical transcript, never the session identity (the local receipt's owner,
    else ``SessionAuthority.logical_owner``'s compression root)."""
    scope = _store_scope(home)
    if not store_exists(scope):
        return session_id
    with open_persistence_reader(scope.profile_dir) as persistence:
        lineage = persistence.lineage.lineage(session_id)
        root = lineage[0] if lineage else session_id
        return _local_owners(persistence).get(root, root)


def catalog_sessions(home, cwd=None):
    normalized = _normalize_cwd_for_compare(cwd) if cwd else None
    owners = read_local_owners(home)
    results = {}
    for sid, row in read_catalog_rows(home).items():
        # The listing projects a compressed chat's tip; the editor must hold the logical id.
        sid = row.get("_lineage_root_id") or sid
        sid = owners.get(sid, sid)
        count = int(row.get("message_count") or 0)
        session_cwd = row.get('cwd') or _parse_model_config(row.get("model_config")).get("cwd", ".")
        if count <= 0 or (normalized and _normalize_cwd_for_compare(session_cwd) != normalized):
            continue
        info = _session_info(sid, session_cwd, row.get("model") or "", count, row.get("title"),
                             row.get("preview"), row.get("last_active") or row.get("started_at"))
        # One row per logical conversation: its most recently active segment represents it.
        held = results.get(sid)
        if held is None or _updated_at_sort_key(info.get("updated_at")) > _updated_at_sort_key(held.get("updated_at")):
            results[sid] = info
    return sorted(results.values(), key=lambda row: _updated_at_sort_key(row.get("updated_at")), reverse=True)
