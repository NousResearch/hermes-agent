"""Local conversation lineages: owners, segments and receipts."""


import json
import threading
from collections import OrderedDict

from persistence.sqlite._schema_ddl import (
    LOCAL_LINEAGE_LEN_EXPR, LOCAL_POLICY_GLOB_LITERAL, POLICY_PREFIX, local_policy_target_expr,
)
from persistence.sqlite._state.packed_rows import fetch_rows


API_BINDING_PREFIX = 'gateway.api.binding.v1.'


API_DECLARED_PREFIX = 'gateway.api.conversation.v1.'


# User rows stamped with these display_kinds are machinery, not a genuine turn (an internal
# notification or a background producer's completion notice). Mirrors
# gateway.response_filters.MACHINERY_DISPLAY_KINDS; persistence/ cannot import gateway/.
_MACHINERY_DISPLAY_KINDS = frozenset({'internal_notification', 'process_complete', 'async_delegation_complete'})


def _policy_target(raw):
    """Current physical target a creation receipt routes to; None for a malformed receipt, which
    then stays (its own reads already refuse it as ``storage_unavailable``) and cannot abort
    the delete of an unrelated session."""
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return None
    entry = value.get('entry') if isinstance(value, dict) else None
    return entry.get('session_id') if isinstance(entry, dict) else None


def retire_local_receipts(conn, session_ids):
    """Deletion fence half for owner receipts. A local creation policy carries the launch request
    (``request_json``: a cron fire's job and raw prompt), so it goes exactly when its route does:
    when the receipt's current physical target is deleted (a pruned reset ancestor whose logical
    session lives on in a child keeps it). An API binding and the declared conversation key that
    resolves to it go with their id, so that key starts a fresh session."""
    targets = set(session_ids)
    if not targets:
        return
    # Covering partial index scan (idx_state_meta_local_policy_target) avoids reading
    # tens-of-KB receipt blobs into Python and calling json.loads() on every row.
    target_expr = local_policy_target_expr('value')
    gone = [key for (key,) in conn.execute(
        f"SELECT key FROM state_meta WHERE key GLOB {LOCAL_POLICY_GLOB_LITERAL} "
        f"AND {target_expr} IN (SELECT value FROM json_each(?))",
        (json.dumps(sorted(targets)),),
    )]
    gone += [key for key, value in conn.execute('SELECT key,value FROM state_meta WHERE key GLOB ?',
                                                (API_DECLARED_PREFIX + '*',)) if value in targets]
    gone += [API_BINDING_PREFIX + sid for sid in targets]
    conn.executemany('DELETE FROM state_meta WHERE key=?', [(key,) for key in gone])


def local_lineage_owner(conn, session_id):
    """The creation id whose receipt lineage holds physical segment *session_id* (a reset or
    compression child, which carries the owner as ``chat_id``); *session_id* itself otherwise."""
    row = conn.execute('SELECT chat_id FROM sessions WHERE id=?', (session_id,)).fetchone()
    owner = row[0] if row else None
    if not owner or owner == session_id:
        return session_id
    saved = conn.execute('SELECT value FROM state_meta WHERE key=?', (POLICY_PREFIX + owner,)).fetchone()
    try:
        lineage = json.loads(saved[0]).get('lineage') if saved else None
    except (TypeError, ValueError, AttributeError):
        return session_id
    return owner if isinstance(lineage, list) and session_id in lineage else session_id


def _is_local_route(route):
    """Whether *route* is a LOCAL chat's session key (``agent:<namespace>:local:...``)."""
    return isinstance(route, str) and route.startswith('agent:') and ':local:' in route


def _reset_from(model_config):
    try:
        config = json.loads(model_config or '{}')
    except (TypeError, ValueError):
        return None
    return config.get('_reset_from') if isinstance(config, dict) else None


def recovered_local_lineage(conn, owner):
    """The segments of the local chat *owner* rebuilt from its rows, for a delete when its creation receipt is gone:
    from *owner* (a local root, which carries itself as ``chat_id``), each ``/new`` child that names its parent in
    ``_reset_from`` and each compression chain step, carrying the owner's ``chat_id``, route and user. A fork is
    neither. None for a row that is not a local chat's root; ``storage_unavailable`` when the walk cannot be
    established (two children each claiming the next step, or a chain past the cap)."""
    from persistence.core.errors import AuthorityRefusal
    from .compression import _CHAIN_CAP, _CHAIN_STEP_SQL
    root = conn.execute('SELECT chat_id, session_key, user_id FROM sessions WHERE id=?', (owner,)).fetchone()
    if root is None or root[0] != owner or not _is_local_route(root[1]):
        return None
    same = 'chat_id=? AND session_key IS ? AND user_id IS ?'
    lineage = [owner]
    for _ in range(_CHAIN_CAP):
        tip = lineage[-1]
        ended = conn.execute('SELECT end_reason FROM sessions WHERE id=?', (tip,)).fetchone()[0]
        steps = []
        if ended == 'session_reset':
            steps = [sid for sid, config in conn.execute(
                f'SELECT id, model_config FROM sessions WHERE parent_session_id=? AND {same}', (tip, *root))
                if _reset_from(config) == tip]
        elif ended == 'compression':
            step = conn.execute(_CHAIN_STEP_SQL, (tip,)).fetchone()
            if step is not None and conn.execute(f'SELECT 1 FROM sessions WHERE id=? AND {same}',
                                                 (step[0], *root)).fetchone():
                steps = [step[0]]
        if len(steps) > 1:
            raise AuthorityRefusal('storage_unavailable')
        if not steps or steps[0] in lineage:
            return lineage
        lineage.append(steps[0])
    raise AuthorityRefusal('storage_unavailable')


def delete_lineage_owner(conn, session_id):
    """The creation id a delete of *session_id* answers for: ``local_lineage_owner``, except that a segment of a local
    chat (its ``chat_id`` names a root that carries itself) whose owner receipt cannot vouch for it still answers for
    that owner: when the receipt is gone and the rows' verified lineage (``recovered_local_lineage``) holds the
    segment, and whenever the receipt does not read as a receipt, so the delete refuses instead of taking the lone
    segment. A readable receipt whose lineage leaves the segment out (a fork) keeps it its own."""
    from persistence.core.errors import AuthorityRefusal
    owner = local_lineage_owner(conn, session_id)
    row = conn.execute('SELECT chat_id FROM sessions WHERE id=?', (session_id,)).fetchone()
    root = row[0] if row else None
    if owner != session_id or not root or root == session_id:
        return owner
    if conn.execute('SELECT 1 FROM sessions WHERE id=? AND chat_id=?', (root, root)).fetchone() is None:
        return session_id
    saved = conn.execute('SELECT value FROM state_meta WHERE key=?', (POLICY_PREFIX + root,)).fetchone()
    if saved is None:
        try:
            recovered = recovered_local_lineage(conn, root)
        except AuthorityRefusal:
            return root
        return root if recovered and session_id in recovered else session_id
    from persistence.sqlite.conversation._store.local_lineage import validate_local_lineage
    try:
        receipt = json.loads(saved[0])
        if not isinstance(receipt, dict):
            return root
        validate_local_lineage(conn, receipt)
    except (AuthorityRefusal, KeyError, TypeError, ValueError):
        return root
    return session_id


def owned_lineage_ids(conn, session_id):
    """[session_id] for any row outside a local reset/compression lineage, else the whole
    conversation (*session_id* first). Any segment deletes as all of it: the owner's policy goes
    with its current target, and an earlier segment's gap breaks the lineage, so a lone segment
    delete strands the rest (and the owner's queued work) readable but never continuable."""
    return list(dict.fromkeys([session_id, *local_conversation_ids(conn, session_id)]))


def local_conversation_ids(conn, session_id):
    """Every row of the local conversation *session_id* belongs to: its creation id first, then
    each segment of the receipt lineage. A canonical reset never forks the logical session (one
    policy, FIFO and generation), so listing, delete and retirement treat these ids as one."""
    owner = local_lineage_owner(conn, session_id)
    saved = conn.execute('SELECT value FROM state_meta WHERE key=?', (POLICY_PREFIX + owner,)).fetchone()
    try:
        lineage = json.loads(saved[0]).get('lineage') if saved else None
    except (TypeError, ValueError, AttributeError):
        lineage = None
    if not isinstance(lineage, list):
        return [session_id]
    return list(dict.fromkeys([owner, *(sid for sid in lineage if isinstance(sid, str))]))


def local_lineage_index(conn):
    """``(superseded, heads)`` for listing a local conversation as one row, as
    ``acp_adapter.catalog`` does: a canonical reset keeps the creation id as the owner and moves the
    transcript to a child, so every segment is one conversation. ``superseded`` holds the listable
    roots of earlier reset segments (filtered in SQL, before paging); ``heads`` maps the segment
    that represents the conversation to ``(owner, lineage)`` for the row that represents the
    conversation. A delete of that row removes the whole lineage
    (``hermes_state_mutation_guards.delete_targets``).

    The representative is the latest reset segment that holds a genuine user turn, then the latest
    that holds any rows, then the latest: a compression-exhaustion auto-reset mints an empty
    successor (the growth-loop guard skips its transcript and no follow-up lands), a background
    successor holds only machinery rows, and either head passes no listing's message floor, hiding
    a conversation whose transcript is intact."""
    superseded, heads = set(), {}
    # Same rows as ``key GLOB POLICY_PREFIX* AND json_valid AND json_array_length(lineage) > 1``,
    # phrased as the indexed expression (idx_state_meta_local_lineage) so it is an index seek.
    receipts = []
    for (raw,) in fetch_rows(conn, f"SELECT value FROM state_meta WHERE {LOCAL_LINEAGE_LEN_EXPR} > 1"):
        receipt = json.loads(raw)
        owner, lineage = receipt.get('session_id'), receipt.get('lineage')
        if isinstance(owner, str) and all(isinstance(sid, str) for sid in lineage):
            receipts.append((owner, lineage))
    if not receipts:
        return superseded, heads
    segments = json.dumps([sid for _owner, lineage in receipts for sid in lineage])
    ended = dict(map(tuple, fetch_rows(
        conn, 'SELECT id,end_reason FROM sessions WHERE id IN (SELECT value FROM json_each(?))', (segments,))))
    for owner, lineage in receipts:
        starts = [sid for i, sid in enumerate(lineage) if i == 0 or ended.get(lineage[i - 1]) == 'session_reset']
        head = _lineage_head(conn, starts, lineage, ','.join('?' * len(lineage)))
        superseded.update(sid for sid in starts if sid != head)
        heads[head] = (owner, lineage)
    return superseded, heads


def _lineage_head(conn, starts, lineage, marks):
    """The reset segment that represents the conversation: the latest holding a genuine user turn,
    else the latest holding any rows, else the latest. Message rows, not ``sessions.message_count``:
    the counter drifts (compaction folds), a folded segment still holds a transcript, an auto-reset
    successor holds none, and a background successor holds only machinery rows (a process_complete
    ack, no turn a user spoke). The any-rows tier keeps an empty successor from representing a
    conversation whose only content is machinery."""
    # A legacy database can predate the messages table; with no transcript rows to compare, the
    # latest segment represents the conversation.
    if conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='messages' LIMIT 1").fetchone() is None:
        return starts[-1]
    machinery = ','.join('?' * len(_MACHINERY_DISPLAY_KINDS))
    genuine = dict(conn.execute(
        f"SELECT session_id, COUNT(*) FROM messages WHERE session_id IN ({marks}) AND role='user' "
        f"AND (display_kind IS NULL OR display_kind NOT IN ({machinery})) GROUP BY session_id",
        [*lineage, *_MACHINERY_DISPLAY_KINDS]).fetchall())
    for candidate in reversed(starts):
        if genuine.get(candidate, 0) > 0:
            return candidate
    # No genuine user turn anywhere: the latest segment holding any rows still represents the
    # conversation; an empty successor must not take it from a machinery-only owner.
    populated = {row[0] for row in conn.execute(
        f"SELECT DISTINCT session_id FROM messages WHERE session_id IN ({marks})", lineage).fetchall()}
    for candidate in reversed(starts):
        if candidate in populated:
            return candidate
    return starts[-1]


def _lineage_version(conn):
    # data_version sees OTHER connections' commits; total_changes sees this connection's writes.
    return conn.total_changes, conn.execute('PRAGMA main.data_version').fetchone()[0]


def _copy_lineage_index(value):
    superseded, heads = value
    return set(superseded), {key: (owner, list(lineage)) for key, (owner, lineage) in heads.items()}


def _cached_local_lineage_index(db, conn):
    # Owned by this SessionDB, not a process-global path/id cache. Bound retained connections
    # across read-pool churn and close/reopen; a closed/replaced connection cannot match a new one.
    cache, lock = db.__dict__.setdefault('_local_lineage_cache', (OrderedDict(), threading.Lock()))
    if conn.in_transaction:
        # A snapshot or uncommitted answer must never outlive its transaction (including rollback).
        with lock:
            cache.pop(conn, None)
        return local_lineage_index(conn)
    version = _lineage_version(conn)
    with lock:
        saved = cache.get(conn)
        if saved is not None and saved[0] == version:
            cache.move_to_end(conn)
            return _copy_lineage_index(saved[1])
    value = local_lineage_index(conn)
    # A concurrent writer may commit between the receipt scan and the end_reason reads. Never
    # publish that in-flight projection as a stable cache entry; the next call must rebuild it.
    if not conn.in_transaction and _lineage_version(conn) == version:
        with lock:
            cache[conn] = (version, value)
            cache.move_to_end(conn)
            if len(cache) > 8:
                cache.popitem(last=False)
    return _copy_lineage_index(value)


def exclude_superseded_segments(db, where_clauses, params):
    """Drop earlier reset segments from a listing or count query (one conversation, one row),
    in SQL before paging; returns ``heads`` for :func:`annotate_local_lineages`."""
    with db._read_ctx() as conn:
        superseded, heads = _cached_local_lineage_index(db, conn)
    if superseded:
        where_clauses.append("s.id NOT IN (SELECT value FROM json_each(?))")
        params.append(json.dumps(sorted(superseded)))
    return heads


def annotate_local_lineages(sessions, heads):
    """Name every segment on the conversation's representative row (``_lineage_ids``, which the
    Desktop matches deletes, tombstones and stored ids against). ``_lineage_root_id`` stays the
    compression root: pins and archive flags live on the listed segment's own chain."""
    for row in sessions:
        found = heads.get(row.get('_lineage_root_id') or row['id'])
        if found is not None:
            row['_lineage_ids'] = list(dict.fromkeys([*found[1], *(row.get('_lineage_ids') or ())]))
    return sessions
