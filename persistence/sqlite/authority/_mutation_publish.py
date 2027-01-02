"""The mutation commands that publish a new physical target or route inside the receipt write: compress commits a
prepared summary, branch an independent local route with its copied transcript and frozen policy, reset a fresh
target for a local conversation."""

import json
import time
import uuid

from persistence.authority.bindings import local_session_id
from persistence.core.errors import AuthorityRefusal
from session_rules.route_entries import Platform, SessionEntry, SessionSource, _now, build_session_key

from .._schema import TITLE_SOURCE_DERIVED, TITLE_SOURCE_USER
from ._runtime import _json, _sqlite_payload_json
from ._runtime_guards import (active_turn_transcript_mark, has_active_branch_turn, require_branchable,
                              require_target_advanceable)
from ._runtime_picks import validate_prepared


def _profile_from_session_key(session_key):
    """Profile namespace encoded in an ``agent:<ns>:...`` gateway session key, else None: ``"default"`` for
    ``main``, ``"main"`` for the marked ``main~``, else the slot is the profile id."""
    if not session_key:
        return None
    parts = str(session_key).split(":")
    if len(parts) < 2 or parts[0] != "agent":
        return None
    namespace = parts[1] or "main"
    if namespace == "main":
        return "default"
    return "main" if namespace == "main~" else namespace


def _retired_thinking_patch(conn, target, prepared):
    """The model_config patch adding the prepared ``retired_thinking`` fingerprints to the target's stored
    rejected-thinking set, read on this receipt's connection so a concurrent 400 recovery is never lost."""
    retired = prepared.get('retired_thinking') or ()
    if not retired:
        return None
    from persistence.workers.vocabulary import ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY as key
    from ..conversation._store.sessions import _parse_model_config
    row = conn.execute('SELECT model_config FROM sessions WHERE id=?', (target,)).fetchone()
    stored = _parse_model_config(row[0] if row else None).get(key)
    known = {v for v in stored if isinstance(v, str) and v} if isinstance(stored, list) else set()
    return {key: sorted(known | set(retired))}


def compress_in_transaction(holder, conn, session_id, payload, prepared, display_check=None):
    snapshot = validate_prepared(holder, conn, session_id, prepared)
    target = snapshot['target']
    from ..workers._compression import archive_on_connection
    # No worker/turn/compactor can be active: validate_prepared checks those
    # obligations on this exact connection. No separate transaction runs. Compaction is always in place.
    archive_on_connection(holder, conn, target, prepared['messages'], display_check=display_check,
                          model_config_patch=_retired_thinking_patch(conn, target, prepared))
    conn.execute('UPDATE sessions SET runtime_generation=runtime_generation+1 WHERE id=?', (session_id,))
    generation = conn.execute('SELECT runtime_generation FROM sessions WHERE id=?', (session_id,)).fetchone()[0]
    return {session_id, target}, {'target_session_id': target, 'previous_target_session_id': target,
                   'execution_generation': generation, 'message_count': len(prepared['messages']),
                   'summary': prepared.get('summary')}


# A turn in flight without a recorded claim mark (a bare lease: the legacy TUI/CLI path) rolls the
# branch back to the last row that completed a turn: an assistant reply no longer being written, or a
# standalone compaction summary (``role='user'``, hidden, no live merged user turn) that IS the whole
# transcript after a compression. Mid-turn flushes never qualify: hidden/held rows, the interim answers
# the stop gates stamp with the reason that made them interim, and tool-call rows.
_ROLLBACK_BOUNDARY_SQL = (
    "SELECT COALESCE(MAX(id), 0) FROM messages WHERE session_id=? AND active=1 AND ("
    "(role='assistant' AND (tool_calls IS NULL OR tool_calls IN ('', '[]')) "
    "AND COALESCE(display_kind, '') != 'hidden' "
    "AND COALESCE(finish_reason, '') NOT IN ('incomplete', 'verification_required', "
    "'background_completion_pending', 'verify_hook_continue', 'kanban_terminal_required')) "
    "OR (role='user' AND _compressed_summary=1 AND display_kind='hidden'))"
)


def _active_turn_ceiling(conn, target, watermark):
    """The highest row id a branch may copy while a turn is in flight on *target*.

    With a claim mark (``watermark``) every row the turn writes is above it, so ``MAX(id) <=
    watermark`` is the pre-turn transcript exactly. MID-TURN compression is the exception that has
    no row at or below the mark any more: it archives those rows (in place) or starts a continuation
    whose only pre-turn row is the summary it inserted above the mark. Either way the local probe is
    empty, so fall back to the last completed row — the summary included — rather than copying an
    empty turn. A genuinely fresh turn (Turn 1, no compression involved) has no such row and copies
    nothing. Without a mark (a bare lease: the legacy TUI/CLI path) the boundary is the last
    completed row."""
    if watermark is None:
        return conn.execute(_ROLLBACK_BOUNDARY_SQL, (target,)).fetchone()[0]
    row = conn.execute('SELECT COALESCE(MAX(id), 0) FROM messages WHERE session_id=? AND active=1 AND id<=?',
                       (target, watermark)).fetchone()[0]
    if row > 0:
        return row
    moved = conn.execute(
        'SELECT 1 FROM sessions child JOIN sessions parent ON parent.id=child.parent_session_id '
        "WHERE child.id=? AND parent.end_reason='compression' LIMIT 1", (target,)).fetchone()
    if moved is None:
        moved = conn.execute('SELECT 1 FROM messages WHERE session_id=? AND compacted=1 AND id<=? LIMIT 1',
                             (target, watermark)).fetchone()
    return conn.execute(_ROLLBACK_BOUNDARY_SQL, (target,)).fetchone()[0] if moved is not None else 0


def _branch_boundary(conn, target, through, *, replies=(), rollback_active_turn=False, watermark=None):
    """Whole-session branch boundary: the highest row id the branch copies, or ``0`` for an empty prefix.

    Without ``through`` the child copies the parent's active transcript; while a turn is in flight
    (``rollback_active_turn``) it stops at ``_active_turn_ceiling``, so that turn's prompt, partial
    tool calls/results and anything queued behind it stay out of the child — a mid-turn compression
    summary (the continuation's whole pre-turn transcript) included.
    ``through`` must name an active row of the physical target (after compression that is the
    continuation, whose ids the viewer was shown); rows appended later, even in this same commit
    window, have larger ids and stay out. ``replies``: the archived replies shown in place of a live
    join (``joined_replies``), which a viewer can pick too. While a turn is in flight a boundary above the
    ceiling names that turn's own rows, which are unanswered (in-flight ``tool_calls``, partial interim
    rows): refused as ``session_busy``, never copied. The tool results that directly follow an
    assistant boundary answer its calls, so they belong to it — bounded by the ceiling, so the
    attachment can never cross into the running turn."""
    if through is None:
        if not rollback_active_turn:
            return conn.execute('SELECT COALESCE(MAX(id), 0) FROM messages WHERE session_id=? AND active=1',
                                (target,)).fetchone()[0]
        return _active_turn_ceiling(conn, target, watermark)
    row = conn.execute('SELECT role FROM messages WHERE id=? AND session_id=? AND active=1',
                       (through, target)).fetchone()
    if row is None and through not in replies:
        raise AuthorityRefusal('invalid_params')
    ceiling = _active_turn_ceiling(conn, target, watermark) if rollback_active_turn else None
    if ceiling is not None and through > ceiling:
        raise AuthorityRefusal('session_busy')
    if row is not None and row['role'] == 'assistant':
        # Tool results attach only up to the ceiling: the running turn's rows are never pulled in.
        following = conn.execute(
            'SELECT id, role FROM messages WHERE session_id=? AND active=1 AND id>? '
            + ('' if ceiling is None else 'AND id<=? ') + 'ORDER BY id',
            (target, through) if ceiling is None else (target, through, ceiling))
        for later in following:
            if later['role'] != 'tool':
                break
            through = later['id']
    return through


def _child_policy(policy, child, prepared):
    """The parent's frozen policy, except editor MCP servers: the gateway prepared the child's own
    selection under the child's own scope (gateway/session_local_mcp.py ``prepare_branch_editor``).
    Copying the parent's would share its scope, borrowed credentials and live connections.
    A branch starts at Default (``ask``), as main's ACP ``fork_session`` did."""
    if 'edit_approval_policy' in policy:
        policy = {**policy, 'edit_approval_policy': 'ask'}
    if prepared is None:
        if policy.get('editor_mcp_json'):
            raise AuthorityRefusal('runtime_coordination_required')
        return policy
    # Prepared against the parent's selection and the child id this commit derives; anything else moved.
    if child != prepared['child'] or policy.get('editor_mcp_json') != prepared['parent_editor_mcp_json']:
        raise AuthorityRefusal('revision_conflict')
    return {**policy, 'editor_mcp_json': prepared['editor_mcp_json'], 'toolsets': prepared['toolsets'],
            'config_secret_ref': prepared['config_secret_ref']}


def branch_in_transaction(holder, conn, session_id, payload, prepared=None):
    from ..conversation._store.local import POLICY_PREFIX
    from ..conversation._store.local_lineage import validate_local_lineage
    row = conn.execute('SELECT value FROM state_meta WHERE key=?',
                       (POLICY_PREFIX + session_id,)).fetchone()
    if row is None:
        raise AuthorityRefusal('runtime_coordination_required')
    saved = json.loads(row[0])
    target = validate_local_lineage(conn, saved)
    session_ids = list({session_id, target})
    require_branchable(holder, conn, session_ids)
    rollback_active_turn = has_active_branch_turn(holder, conn, session_ids)
    watermark = active_turn_transcript_mark(conn, session_ids) if rollback_active_turn else None
    request_id = prepared['request_id'] if prepared else 'branch:' + uuid.uuid4().hex
    child = local_session_id(saved['profile_id'], saved['principal_id'], request_id)
    policy = _child_policy(saved['policy'], child, prepared)
    # The child keeps the parent's owning profile: a served secondary's origin names it
    # (``local_source``), and restore compares the stored origin against that exactly.
    source = SessionSource(Platform.LOCAL, child, user_id=saved['principal_id'], chat_type='dm',
                           profile=saved['entry']['origin'].get('profile'))
    route = build_session_key(source, profile=_profile_from_session_key(saved['route']))
    now = _now()
    entry = SessionEntry(route, child, now, now, origin=source, platform=Platform.LOCAL)
    parent = conn.execute('SELECT * FROM sessions WHERE id=?', (target,)).fetchone()
    from ..conversation._store.compression import _publish_child_session_row
    _publish_child_session_row(holder, conn, parent, parent_session_id=target,
        child_session_id=child, source=policy['source'], model=policy['model'],
        model_config={'_branched_from': target}, system_prompt=None,
        cwd=policy['cwd'], profile_name=parent['profile_name'])
    conn.execute('UPDATE sessions SET session_key=?,chat_id=?,origin_json=?,system_prompt_hash=? WHERE id=?',
                 (route, child, _json(source.to_dict()), parent['system_prompt_hash'], child))
    from ..conversation._store.titles import _set_session_title_in_transaction
    # The branch mutation's row copy (boundary, clone, counters, child-space marker) is shared with
    # fork_from_turn_in_transaction below.
    ids, _tools, _fork_after_row_id = copy_branch_prefix(
        holder, conn, target=target, child=child, through=payload.get('through_message_id'),
        rollback_active_turn=rollback_active_turn, watermark=watermark)
    if payload.get('title'):
        _set_session_title_in_transaction(holder, conn, child, payload['title'], source=TITLE_SOURCE_USER)
    else:
        from .._schema import next_title_in_lineage
        # Untitled branch: the next name in the parent's lineage ("my session" → "my session #2"),
        # same rule as the legacy TUI /branch, so the child is its own titled sidebar row.
        _set_session_title_in_transaction(holder, conn, child, next_title_in_lineage(conn, parent['title'] or 'branch'),
                                          source=TITLE_SOURCE_DERIVED)
    receipt = dict(profile_id=saved['profile_id'], principal_id=saved['principal_id'],
                   request_id=request_id, session_id=child, route=route, entry=entry.to_dict(), policy=policy)
    # The copied policy holds the parent's picks; the child's refresh must keep them as picks, not defaults.
    # Always written: a receipt without it predates the field, and picks_on reads that one's lineage.
    from ._runtime_picks import picks_on
    receipt['picks'] = sorted(picks_on(conn, session_id))
    conn.execute("INSERT INTO gateway_routing(scope,session_key,entry_json,updated_at) VALUES('',?,?,?)",
                 (route, _json(entry.to_dict()), now.timestamp()))
    conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)', (POLICY_PREFIX + child, _sqlite_payload_json(receipt)))
    return {session_id}, {'branched_session_id': child, 'copied_messages': len(ids)}


def copy_branch_prefix(holder, conn, *, target, child, through, rollback_active_turn=False, watermark=None):
    """The row copy of a branch child, shared by the authority ``branch`` mutation and
    ``fork_from_turn_in_transaction``: the boundary, the column clone, and the child's counters with its
    child-space ``_fork_after_row_id`` marker. Returns ``(copied parent row ids, tool calls, fork_after_row_id)``."""
    from ..conversation._store.compaction_display import joined_replies
    from ..conversation._store.messages import _clone_message_rows, _tail_rows_after_watermark
    # The child gets the separate replies themselves: display skips the join, and its own replay joins them again.
    joins = joined_replies(conn, target)
    replies = [reply for ids in joins.values() for reply in ids]
    ids, tools = _tail_rows_after_watermark(holder, conn,
        'SELECT id,tool_calls FROM messages WHERE session_id=? AND id<=? '
        'AND (active=1 OR id IN (SELECT value FROM json_each(?))) '
        'AND id NOT IN (SELECT value FROM json_each(?)) ORDER BY id',
        [target, _branch_boundary(conn, target, through, replies=replies,
                                  rollback_active_turn=rollback_active_turn, watermark=watermark),
         json.dumps(replies), json.dumps(list(joins))])
    _clone_message_rows(holder, conn, ids, session_id=child)
    max_copied = conn.execute('SELECT MAX(id) FROM messages WHERE session_id=?', (child,)).fetchone()
    fork_after_row_id = int(max_copied[0]) if (max_copied and max_copied[0] is not None) else 0
    # Keeps what the child row was published with (the marker and the parent's inherited keys).
    conn.execute("UPDATE sessions SET message_count=?,tool_call_count=?,"
                 "model_config=json_set(COALESCE(model_config,'{}'),'$._fork_after_row_id',?) WHERE id=?",
                 (len(ids), tools, fork_after_row_id, child))
    return ids, tools, fork_after_row_id


_CLOSURE_FORBIDDEN = ("tool_calls", "tool_call_id", "tool_name", "reasoning_content", "reasoning_details",
                      "codex_reasoning_items", "codex_message_items")


def _require_closure_shape(closure_rows):
    """The whole-row closure shape ``close_forked_prefix`` produces, EXACTLY ONE row, validated before any copy:
    role assistant, display_kind hidden, finish_reason interrupted, display_metadata {"interrupted": True},
    api_content equal to ``_INTERRUPTED_PLACEHOLDER``, content empty or None, and no tool-call, tool-result or
    sidecar key. Anything else is refused on ``closure_rows`` with nothing written."""
    from agent.agent_runtime_helpers_placeholders import _INTERRUPTED_PLACEHOLDER
    rows = tuple(closure_rows)
    if len(rows) != 1:
        raise AuthorityRefusal('invalid_params', field='closure_rows', detail='exactly one interrupted closure row is required')
    row = rows[0]
    metadata = getattr(row, 'display_metadata', None) or {}
    shape = (getattr(row, 'role', None) == 'assistant' and getattr(row, 'display_kind', None) == 'hidden'
             and getattr(row, 'finish_reason', None) == 'interrupted' and metadata.get('interrupted') is True
             and getattr(row, 'api_content', None) == _INTERRUPTED_PLACEHOLDER
             and getattr(row, 'content', None) in (None, '')
             and all(not getattr(row, key, None) for key in _CLOSURE_FORBIDDEN))   # None or empty: no payload
    if not shape:
        raise AuthorityRefusal('invalid_params', field='closure_rows',
                               detail='closure rows must be the single interrupted closure shape close_forked_prefix produces, with no other payload')


def fork_from_turn_in_transaction(holder, conn, session_id, child_session_id, *, through_row_id=None, title=None,
                                  closure_rows=()):
    """``SessionRepository.fork_from_turn``: the authority ``branch`` mutation's child row and row copy for a
    caller with no gateway runtime policy (``hermes sessions fork``). No routing entry or receipt is published;
    the child inherits the parent's routing and origin columns the way a compression child does, and keeps the
    parent's tools pin and prompt so its first turn replays the same request prefix."""
    from persistence import SessionId
    from persistence.conversation.sessions import ForkResult
    from persistence.core.errors import NotFound
    require_branchable(holder, conn, [session_id])
    parent = conn.execute('SELECT * FROM sessions WHERE id=?', (session_id,)).fetchone()
    if parent is None:
        raise NotFound('session', session_id)
    from ..conversation._store.retirement import create_conflict
    conflict = create_conflict(conn, child_session_id)      # a live row OR a retired id: never resurrect either
    if conflict is not None:
        raise AuthorityRefusal('invalid_params', field='child_session_id', detail=conflict[1])
    if closure_rows:
        _require_closure_shape(closure_rows)               # before any row is copied (F01)
    from persistence.conversation.sessions import MAX_TITLE_LENGTH, sanitize_title
    cleaned_title = sanitize_title(title)
    if cleaned_title:                                       # the uniqueness rule compares the stored (sanitized) form
        holder_row = conn.execute('SELECT id FROM sessions WHERE title=? AND id<>?', (cleaned_title, child_session_id)).fetchone()
        if holder_row is not None:                          # a user title never frees or transfers another session's
            raise AuthorityRefusal('invalid_params', field='title',
                                   detail=f"title {title!r} is held by session '{holder_row[0]}'")
    else:
        from .._schema import next_title_in_lineage
        cleaned_title = None
    # The effective title (the cleaned user title, else the next name in the lineage) is capped BEFORE any row is
    # written, so an over-cap derived title leaves no child.
    from .._schema import next_title_in_lineage as _next_title
    effective_title = cleaned_title or _next_title(conn, parent['title'] or 'branch')
    if len(effective_title) > MAX_TITLE_LENGTH:
        raise AuthorityRefusal('invalid_params', field='title',
                               detail=f'title too long ({len(effective_title)} chars, max {MAX_TITLE_LENGTH})')
    rollback_active_turn = has_active_branch_turn(holder, conn, [session_id])
    watermark = active_turn_transcript_mark(conn, [session_id]) if rollback_active_turn else None
    from ..conversation._store.compression import _publish_child_session_row
    _publish_child_session_row(holder, conn, parent, parent_session_id=session_id, child_session_id=child_session_id,
        source=parent['source'], model=parent['model'], model_config={'_branched_from': session_id},
        system_prompt=parent['system_prompt'], cwd=parent['cwd'], profile_name=parent['profile_name'])
    if parent['system_prompt_hash']:
        conn.execute('UPDATE sessions SET system_prompt_hash=? WHERE id=? AND system_prompt_hash IS NULL',
                     (parent['system_prompt_hash'], child_session_id))
    ids, _tools, fork_after_row_id = copy_branch_prefix(
        holder, conn, target=session_id, child=child_session_id, through=through_row_id,
        rollback_active_turn=rollback_active_turn, watermark=watermark)
    # The store never yields a child whose transcript ends on an unanswered tool result: a raw ``tool`` tail
    # needs its closure rows, a finished prefix takes none. Both refusals roll the whole write back.
    closure_row_ids: tuple = ()
    last = conn.execute('SELECT role FROM messages WHERE session_id=? ORDER BY id DESC LIMIT 1', (child_session_id,)).fetchone()
    if last is not None and last[0] == 'tool':
        if not closure_rows:
            raise AuthorityRefusal('invalid_params', field='closure_rows',
                                   detail='the copied prefix ends on an unfinished tool turn; pass its closure row')
        from persistence import MessageId
        from ..conversation._store.messages import _append_messages_in_transaction
        from ..conversation.messages import _message_dict
        closure_dicts = [_message_dict(row) for row in closure_rows]
        _append_messages_in_transaction(holder, conn, child_session_id, closure_dicts)
        closure_row_ids = tuple(MessageId(int(row['_row_id'])) for row in closure_dicts)
    elif closure_rows:
        raise AuthorityRefusal('invalid_params', field='closure_rows', detail='the copied prefix does not end on a tool row')
    from ..conversation._store.titles import _set_session_title_in_transaction
    if cleaned_title:
        _set_session_title_in_transaction(holder, conn, child_session_id, cleaned_title, source=TITLE_SOURCE_USER)
    else:
        # Untitled fork: the next name in the parent's lineage, the authority branch's rule.
        _set_session_title_in_transaction(holder, conn, child_session_id, effective_title, source=TITLE_SOURCE_DERIVED)
    return ForkResult(SessionId(child_session_id), len(ids), fork_after_row_id, closure_row_ids)


def reset_in_transaction(holder, conn, session_id, payload):
    from ..conversation._store.local import POLICY_PREFIX
    from ..conversation._store.local_lineage import advance_local_target, validate_local_lineage
    saved = conn.execute('SELECT value FROM state_meta WHERE key=?',
                         (POLICY_PREFIX + session_id,)).fetchone()
    if saved is None:
        raise AuthorityRefusal('runtime_coordination_required')
    receipt = json.loads(saved[0])
    target = validate_local_lineage(conn, receipt)
    from ..workers._runtime_workers import discard_orphan_workers_on_reset, runtime_lineage
    discard_orphan_workers_on_reset(conn, runtime_lineage(conn, session_id))
    require_target_advanceable(holder, conn, list({session_id, target}))
    parent = conn.execute('SELECT * FROM sessions WHERE id=?', (target,)).fetchone()
    policy = receipt['policy']
    previous = SessionEntry.from_dict(receipt['entry'])
    now = _now()
    child_id = uuid.uuid4().hex
    entry = SessionEntry(previous.session_key, child_id, now, now,
        origin=previous.origin, platform=previous.platform, chat_type=previous.chat_type,
        display_name=previous.display_name, is_fresh_reset=True)
    from ..conversation._store.compression import _publish_child_session_row
    from ..conversation._store.messages import _bump_conversation_generation
    _publish_child_session_row(holder, conn, parent, parent_session_id=target,
        child_session_id=child_id, source=policy['source'], model=policy['model'],
        model_config={'_reset_from': target}, system_prompt=None,
        cwd=policy['cwd'], profile_name=parent['profile_name'])
    conn.execute("UPDATE sessions SET ended_at=?,end_reason='session_reset' WHERE id=?", (time.time(), target))
    _bump_conversation_generation(holder, conn, target, 'session_reset')
    advance_local_target(conn, target, child_id, entry=entry.to_dict())
    conn.execute('UPDATE sessions SET runtime_generation=runtime_generation+1 WHERE id=?', (session_id,))
    generation = conn.execute('SELECT runtime_generation FROM sessions WHERE id=?', (session_id,)).fetchone()[0]
    # advance_local_target already advances the logical owner's revision.
    return set(), {'target_session_id': child_id, 'previous_target_session_id': target,
                   'execution_generation': generation}
