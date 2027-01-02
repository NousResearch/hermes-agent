"""Local lineage validation and the routed target advance."""


import json
import re
from persistence.core.errors import AuthorityRefusal
from persistence.core.canonical import canonical_json as _json
from persistence.sqlite._schema_ddl import _sql_json_extract
from persistence.sqlite.conversation._store.local import POLICY_PREFIX
from persistence.sqlite.conversation._store.terminal import RESULT_PREFIX
import itertools

# The id an automatic reset gives the new session (``gateway/session_lifecycle.py::_new_session_id``). A reset the
# user asked for (``reset_in_transaction``) mints a bare uuid.
_AUTOMATIC_RESET_ID = re.compile(r'\d{8}_\d{6}_[0-9a-f]{8}')

# Whether the newest settled turn of owner ``?`` that ran in session ``?`` ended with no room left to compress: the
# one ending after which Hermes resets a chat by itself. A stored result keeps both fields for good.
_RAN_OUT_OF_ROOM_SQL = (
    f"SELECT {_sql_json_extract('saved.value', '$.result.compression_exhausted')} FROM session_admissions turn "
    f"JOIN state_meta saved ON saved.key = '{RESULT_PREFIX}' || turn.admission_id "
    "WHERE turn.target_session_id = ? AND turn.status = 'terminal' "
    f"AND {_sql_json_extract('saved.value', '$.result.session_id')} = ? ORDER BY turn.seq DESC LIMIT 1")


def is_overflow_reset(holder, child, parent):
    """Whether Hermes itself moved a local chat from *parent* to the empty *child* because the chat no longer
    fitted its model. Older versions did that to any Desktop, TUI or CLI chat, and a bot's DM still does it to a
    Bot Chat: the user never cleared it, so display reads keep showing *parent* (#174173). Every other reset is a
    boundary: the last turn in *parent* must have run out of room, and the id tells the move from a reset the user
    asked for after such a turn."""
    owner = child['chat_id']
    if (parent['end_reason'] != 'session_reset' or not owner or parent['chat_id'] != owner
            or not _AUTOMATIC_RESET_ID.fullmatch(child['id'])):
        return False
    try:
        config = json.loads(child['model_config'] or '{}')
    except ValueError:
        return False
    if not isinstance(config, dict) or config.get('_reset_from') != parent['id']:
        return False
    last = holder._read_one(_RAN_OUT_OF_ROOM_SQL, (owner, parent['id']))
    return last is not None and bool(last[0])


def earlier_chat_segments(conn, owner, tip):
    """Every other id the local chat *owner* was stored under, oldest first, *tip* being its current one: the rows
    an older version's compactions split off before the chat had a receipt, then the receipt's own segments."""
    from persistence.sqlite.conversation._store.compression import _CHAIN_STEP_SQL
    from persistence.sqlite.conversation._store.local import local_conversation_ids
    segments = local_conversation_ids(conn, owner)
    while True:
        row = conn.execute('SELECT parent_session_id FROM sessions WHERE id=?', (segments[0],)).fetchone()
        parent = row[0] if row else None
        step = conn.execute(_CHAIN_STEP_SQL, (parent,)).fetchone() if parent and parent not in segments else None
        if step is None or step['id'] != segments[0]:
            return [sid for sid in segments if sid not in (owner, tip)]
        segments.insert(0, parent)


def validate_local_lineage(conn, receipt):
    from persistence.sqlite.conversation._store.compression import _CHAIN_STEP_SQL, _LINEAGE_STEP_SQL
    from persistence.authority.bindings import local_session_id
    if ('legacy_session_id' not in receipt and
            receipt['session_id'] != local_session_id(receipt['profile_id'], receipt['principal_id'], receipt['request_id'])):
        raise AuthorityRefusal('storage_unavailable')
    from persistence.sqlite.conversation._store.local_migration import legacy_lineage_root
    root = legacy_lineage_root(conn, receipt)
    lineage = receipt.get('lineage', [root])
    if (not isinstance(lineage, list) or not lineage or len(set(lineage)) != len(lineage)
            or lineage[0] != root or lineage[-1] != receipt['entry']['session_id']):
        raise AuthorityRefusal('storage_unavailable')
    if len(lineage) == 1:
        if conn.execute(_CHAIN_STEP_SQL, (root,)).fetchone() is not None:
            raise AuthorityRefusal('storage_unavailable')
        return root

    # One bound parameter regardless of depth. Keep missing hops visible and
    # validate the preferred successor of the tip in the same snapshot.
    rows = conn.execute(f"""
        SELECT node.id, node.parent_session_id, node.end_reason,
               CASE WHEN prev.end_reason = 'session_reset' THEN node.model_config END AS reset_config,
               ({_LINEAGE_STEP_SQL}) AS successor
          FROM json_each(?) AS hop
          LEFT JOIN sessions AS node ON node.id = hop.value
          LEFT JOIN sessions AS prev ON prev.id = node.parent_session_id
         ORDER BY hop.key
    """, (json.dumps(lineage),)).fetchall()
    if [row['id'] for row in rows] != lineage:
        raise AuthorityRefusal('storage_unavailable')
    for parent, child in itertools.pairwise(rows):
        if child['parent_session_id'] != parent['id']:
            raise AuthorityRefusal('storage_unavailable')
        if parent['end_reason'] == 'session_reset':
            valid = json.loads(child['reset_config'] or '{}').get('_reset_from') == parent['id']
        else:
            valid = parent['end_reason'] == 'compression' and parent['successor'] == child['id']
        if not valid:
            raise AuthorityRefusal('storage_unavailable')
    if rows[-1]['successor'] is not None:
        raise AuthorityRefusal('storage_unavailable')
    return lineage[-1]


def _routed_entry(conn, route, tip):
    """*route*'s routing entry while it still targets *tip*, else None."""
    row = conn.execute("SELECT entry_json FROM gateway_routing WHERE scope='' AND session_key=?", (route,)).fetchone()
    routed = json.loads(row[0]) if row else None
    return routed if routed is not None and routed['session_id'] == tip else None


def _commit_local_target(conn, receipt, routed):
    """Store *receipt* and its route's entry *routed* and bump the logical revision, in one transaction."""
    from persistence.sqlite.authority._runtime import _sqlite_payload_json
    conn.execute("UPDATE gateway_routing SET entry_json=? WHERE scope='' AND session_key=?",
                 (_json(routed), receipt['route']))
    conn.execute('UPDATE state_meta SET value=? WHERE key=?', (_sqlite_payload_json(receipt), POLICY_PREFIX + receipt['session_id']))
    conn.execute('UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=?', (receipt['session_id'],))


def advance_local_target(conn, parent_session_id, child_session_id, *, entry=None):
    parent = conn.execute('SELECT * FROM sessions WHERE id=?', (parent_session_id,)).fetchone()
    logical_id = parent['chat_id'] if parent else None
    if not logical_id:
        return
    key = POLICY_PREFIX + logical_id
    raw = conn.execute('SELECT value FROM state_meta WHERE key=?', (key,)).fetchone()
    if raw is None:
        from persistence.sqlite.conversation._store.local_migration import LEGACY_PREFIX
        legacy = conn.execute('SELECT 1 FROM state_meta WHERE key=?', (LEGACY_PREFIX + logical_id,)).fetchone()
        if logical_id.startswith('local-') or legacy:
            raise AuthorityRefusal('storage_unavailable')
        return
    try:
        receipt = json.loads(raw[0])
        if (receipt['session_id'] != logical_id or receipt['entry']['session_id'] != parent_session_id
                or receipt['principal_id'] != parent['user_id'] or receipt['route'] != parent['session_key']):
            raise AuthorityRefusal('storage_unavailable')
        routed = _routed_entry(conn, receipt['route'], parent_session_id)
        if routed is None:
            raise AuthorityRefusal('admission_conflict')
        candidate = dict(entry or routed, session_id=child_session_id)
        receipt['entry'] = candidate
        receipt['lineage'] = [*receipt.get('lineage', [logical_id]), child_session_id]
        validate_local_lineage(conn, receipt)
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, AuthorityRefusal):
            raise
        raise AuthorityRefusal('storage_unavailable') from exc
    _commit_local_target(conn, receipt, candidate)
