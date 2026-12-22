"""Ink's session utilities on the shared owner: ``/save`` (``session.save``), ``/reload``
(``reload.env``), ``/agents pause|resume`` (``delegation.pause``) and ``/rollback``
(``rollback.list`` / ``rollback.diff`` / ``rollback.restore``), plus the classic CLI's ``/diff session``
(``rollback.session_diff``).

Main's per-TUI sidecar served these from its own session table, which never holds a shared-gateway
session, so the canonical TUI refused them. Each verb reuses main's helpers rather than re-deriving
them. ``dispatch`` already runs every handler under the owning profile's scope (``owner_scope``) and
``asyncio.to_thread`` carries that context into the worker thread.
"""
import asyncio
from datetime import datetime
import json
import re
import uuid
from functools import partial
from pathlib import Path

from gateway.session_busy_controls import authorize
from gateway.session_tui_reads import context_breakdown
from persistence.core.errors import AuthorityRefusal
from hermes_cli.profile_env import invalidate_env_file_cache


def handlers(connection):
    return {'session.save': partial(save_session, connection),
            'session.export': partial(export_session, connection),
            'reload.env': partial(reload_env, connection),
            'delegation.pause': partial(pause_delegation, connection),
            'rollback.list': partial(rollback, connection, kind='list'),
            'rollback.diff': partial(rollback, connection, kind='diff'),
            'rollback.restore': partial(rollback, connection, kind='restore'),
            'rollback.session_diff': partial(rollback, connection, kind='session_diff'),
            'session.context_breakdown': partial(context_breakdown, connection),
            'session.history': partial(session_history, connection)}


def _profile_home(authority):
    """The owning profile's home (a symbolic test-peer id falls back to the scoped home)."""
    home = Path(str(authority.profile_id))
    if home.is_absolute() and home.is_dir():
        return home
    from hermes_constants import get_hermes_home
    return get_hermes_home()


def _multiplexed(authority):
    """Every turn runs under a per-profile secret scope (``owner_scope``'s own predicate)."""
    return bool(getattr(getattr(authority.runner, 'config', None), 'multiplex_profiles', False))


def _live_ref(connection, ref, params, fields, capability):
    if set(params) - fields or not isinstance(ref.session_id, str) or not ref.session_id:
        raise AuthorityRefusal('invalid_params')
    from gateway.session_local_migration import local_segment_owner
    ref = local_segment_owner(connection.authority, connection.actor, ref)
    authorize(connection, ref, params, capability)
    return connection.authority.sessions[ref.session_id], ref


async def save_session(connection, ref, params):
    """``/save``: main's ``session.save`` — the stored transcript as a ``/save json`` snapshot in the
    profile's ``sessions/saved/``. Reads the conversation's CURRENT physical row (a local session's
    reset/compression child), like main's ``_submit_row_target_key``."""
    _, ref = _live_ref(connection, ref, params, {'session_id', 'profile'}, 'session:read')
    authority = connection.authority
    from gateway.session_ancillary import physical_target
    target = physical_target(authority, ref)

    def write():
        from hermes_cli.session_export import load_save_snapshot, render_session_for_save
        from gateway.session_persistence import authority_persistence
        from persistence.core.errors import ExportTooLarge
        try:
            store = authority_persistence(authority)
            data = load_save_snapshot(store, target, 'json', persistence=store)
        except ExportTooLarge as exc:
            raise AuthorityRefusal('export_too_large') from exc
        if not data:
            raise AuthorityRefusal('not_found')
        path = (_profile_home(authority) / 'sessions' / 'saved'
                / f'hermes_conversation_{datetime.now():%Y%m%d_%H%M%S}.json')
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(render_session_for_save(data, 'json'), encoding='utf-8')
        except OSError as exc:
            raise AuthorityRefusal('storage_unavailable') from exc
        return {'file': str(path)}
    return await asyncio.to_thread(write)


async def export_session(connection, ref, params):
    """``session.export``: the ``/save`` transcript rendered for the CLIENT to write (json/md/html,
    optional force-redaction). Nothing is written on the gateway host, so a remote Desktop and a
    local Ink both save to the user's own disk (T10/T11)."""
    _, ref = _live_ref(connection, ref, params, {'session_id', 'profile', 'format', 'redact'}, 'session:read')
    fmt, redact = params.get('format', 'json'), params.get('redact', False)
    if not isinstance(fmt, str) or not isinstance(redact, bool):
        raise AuthorityRefusal('invalid_params')
    from hermes_cli.session_export import default_save_filename, normalize_save_format
    try:
        fmt = normalize_save_format(fmt)
    except ValueError:
        raise AuthorityRefusal('invalid_params') from None
    authority = connection.authority
    from gateway.session_ancillary import physical_target
    target = physical_target(authority, ref)

    def render():
        from hermes_cli.session_export import load_save_snapshot, render_session_for_save
        from gateway.session_persistence import authority_persistence
        from persistence.core.errors import ExportTooLarge
        try:
            store = authority_persistence(authority)
            data = load_save_snapshot(store, target, fmt, persistence=store)
        except ExportTooLarge as exc:
            raise AuthorityRefusal('export_too_large') from exc
        if not data:
            raise AuthorityRefusal('not_found')
        if redact:
            from hermes_cli.session_export_md import redact_session_data
            data = redact_session_data(data)
        return render_session_for_save(data, fmt)
    content = await asyncio.to_thread(render)
    return {'format': fmt, 'filename': default_save_filename(target, fmt), 'content': content}


async def session_history(connection, ref, params):
    """Main's ``session.history``: the display transcript of the conversation's current physical row (compression tip or local receipt entry), ancestors included, each row with its durable ``row_id``; Desktop's edit resolves its turn by it. Rows outside the live set (ancestors, and the rows an in-place compaction archived) carry ``archived: true``: shown, never live. The rows follow the display lineage, as ``session.attach``'s do: every live row stays, and so does every row main returned that the display lineage shows; the rows main never returned fill what those leave of ``RESUME_HISTORY_BYTES`` (``session.attach``'s budget), newest first, and the first message carries ``archived_truncated: true`` when older ones were left out."""
    _, ref = _live_ref(connection, ref, params, {'session_id', 'profile'}, 'session:read')
    authority = connection.authority
    from gateway.session_local_recovery import transcript_target
    # On the loop, as ``attach`` resolves it: a local restore publishes the live entry.
    target = transcript_target(authority, ref)

    def read():
        from gateway.session_controls import display_projection
        from gateway.session_local_recovery import _fit_archive, _live_rows, _merge_live_in_stored_order
        from gateway.session_persistence import authority_persistence
        from persistence.conversation.messages import ConversationRequest, ResumeTooLarge, TranscriptView
        from storage_limits import resolved_max_resume_messages
        store = authority_persistence(authority)

        def lineage(view):
            return [row.as_openai_message() for row in store.messages.read_conversation(
                target, ConversationRequest(view=view, include_lineage=True, include_row_ids=True))]
        try:
            store.messages.assert_resume_safe(target, max_messages=resolved_max_resume_messages())
        except ResumeTooLarge:  # over the resume cap ``display_rows`` keeps: the rows main returned, no archive
            rows = display_projection(lineage(TranscriptView.ACTIVE), authority.profile_id)
            return {'count': len(rows), 'messages': rows}
        # A lineage row the live read no longer holds that was live before the reads, or born during them, was
        # retired in between (a rewind or compaction): read once more, as ``local_history`` re-reads after its prepare.
        # With no live row before the reads, every such row counts as born: that rare state always reads twice.
        before = set(store.messages.active_message_ids(target))
        newest = max(before, default=0)
        for _ in range(2):
            shown, live = lineage(TranscriptView.DISPLAY), _live_rows(store, target)
            live_ids = {row['_row_id'] for row in live}
            if not any(row['_row_id'] not in live_ids and (row['_row_id'] in before or row['_row_id'] > newest)
                       for row in shown):
                break
        truncated = False
        if any(row['_row_id'] not in live_ids for row in shown):  # ancestors, or rows a compaction archived
            # Rows main returned (the active lineage: the live rows when there is no ancestor) are never budgeted;
            # the others fill what those leave of the resume byte budget.
            returned = lineage(TranscriptView.ACTIVE) if len(store.lineage.resume_lineage_ids(target)) > 1 else live
            shown, truncated = _fit_archive(returned, shown)
        messages = display_projection(_merge_live_in_stored_order(shown, live), authority.profile_id)
        if truncated and messages:
            messages[0]['archived_truncated'] = True  # older archived rows were left out (the byte budget)
        return {'count': len(messages), 'messages': messages}
    return await asyncio.to_thread(read)


async def reload_env(connection, ref, params):
    """``/reload``: re-read the profile's ``.env`` (main's ``reload.env`` / CLI ``/reload``).

    Single-profile owner: main's ``hermes_cli.config.reload_env()`` verbatim — the owner's
    ``os.environ`` is what its turns read, exactly as the TUI's own sidecar process was. Built agents
    keep their credential pool until ``/new`` (main's documented behaviour).

    Multiplexed owner: ``os.environ`` is shared by every served profile and turns never read profile
    secrets from it, so it is left alone. Each turn already re-reads ``.env`` into its own scope; what
    can be stale is the profile's external secret-source snapshot, which is re-pulled here. The count
    is the number of keys whose value in this profile's secret scope changed.
    """
    # Addressed at one session the caller controls: a sessionless frame stays refused, as it was
    # before this verb existed (a bare grant must not rewrite the owner's environment).
    _live_ref(connection, ref, params, {'session_id', 'profile'}, 'session:control')
    authority = connection.authority

    def reload():
        if not _multiplexed(authority):
            from hermes_cli.config import reload_env as reload_process_env
            return reload_process_env()
        from hermes_cli.env_loader import hydrate_profile_secret_sources, reset_secret_source_cache
        home = _profile_home(authority)
        from agent.secret_scope import build_profile_secret_scope  # health: allow PLC0415 -- importing agent preloads jiter; this module imports without it
        before = build_profile_secret_scope(home)
        invalidate_env_file_cache(home / '.env')
        reset_secret_source_cache(home)
        hydrate_profile_secret_sources(home)
        after = build_profile_secret_scope(home)
        return sum(before.get(key) != after.get(key) for key in before.keys() | after.keys())
    return {'updated': int(await asyncio.to_thread(reload))}


async def pause_delegation(connection, ref, params):
    """``/agents pause|resume`` and the overlay's ``p``: main's ``delegation.pause`` — block or
    unblock NEW ``delegate_task`` spawns; running children keep going.

    The gate (``agent.subagents.registry``) is process-wide, as it was in main's sidecar (a
    TUI's sidecar served one TUI, but its gate covered every agent in that process). On the shared
    owner it therefore covers every chat this gateway runs, which is what an operator's kill switch
    is for; ``delegation.status`` reports the same flag to every client."""
    paused = params.get('paused', True)
    if set(params) - {'paused', 'profile', 'session_id'} or type(paused) is not bool:
        raise AuthorityRefusal('invalid_params')
    if ref.session_id:
        authorize(connection, ref, params, 'session:control')
    else:
        if 'session:control' not in connection.actor.capabilities:
            raise AuthorityRefusal('permission_denied')
        profile = params.get('profile')
        if profile is not None and not isinstance(profile, str):
            raise AuthorityRefusal('invalid_params')
        if profile:
            from hermes_cli.profiles import profile_matches_home
            if not profile_matches_home(profile, Path(connection.authority.profile_id)):
                raise AuthorityRefusal('profile_mismatch')
    from agent.subagents.registry import set_spawn_paused
    return {'paused': set_spawn_paused(paused)}


_ROLLBACK_FIELDS = {'list': {'session_id', 'profile', 'undo_since', 'undo_message_id'}, 'diff': {'session_id', 'profile', 'hash'},
                    'restore': {'session_id', 'profile', 'hash', 'file_path', 'all'},
                    'session_diff': {'session_id', 'profile'}}
# ``rollback.session_diff`` stat + body bound, in bytes on the wire: half the 8 MiB frame every client
# accepts (``hermes_cli/gateway_client.py``). Counted JSON-escaped, since a control character is one
# character but six bytes (``\u0001``); the classic CLI shows 400 lines either way.
_SESSION_DIFF_BYTES = 4 * 1024 * 1024


async def rollback(connection, ref, params, *, kind):
    """``/rollback [list] | diff <n|hash> | <n|hash> [file]`` and ``/diff session``: main's ``rollback.*`` over this
    session's checkpoints (the shared ``<profile>/checkpoints`` store, keyed by the frozen launch cwd).

    The manager is built from the session's frozen ``checkpoints`` policy rather than read off the
    resident agent (main's ``agent._checkpoint_mgr``, built from the same config): it carries no
    per-session state these reads need, and a restarted owner or a just-rewound session has no
    resident agent. A whole-tree restore also rewinds the transcript to before the newest user turn
    (main's ``_rewind_active_session_history``) through the owner's fenced ``rewind`` mutation."""
    fields = _ROLLBACK_FIELDS[kind]
    if any(key in params and (not isinstance(params[key], str) or (key == 'hash' and not params[key]))
           for key in ('hash', 'file_path')) or (kind in ('diff', 'restore') and 'hash' not in params) or (
               params.get('all') is not None and not isinstance(params['all'], bool)) or (  # nullable: null is omitted
               params.get('undo_since') is not None and (isinstance(params['undo_since'], bool)
                                                         or not isinstance(params['undo_since'], (int, float)))) or (
               params.get('undo_message_id') is not None and type(params['undo_message_id']) is not int):
        raise AuthorityRefusal('invalid_params')
    live, ref = _live_ref(connection, ref, params, fields, 'session:read' if kind != 'restore' else 'session:control')
    authority = connection.authority
    from gateway.session_policy import policy_for_source
    policy = policy_for_source(authority.runner, live.source)
    if policy is None:
        raise AuthorityRefusal('permission_denied')
    file_path = params.get('file_path') or ''
    if kind == 'restore' and not file_path and authority._handle(ref).execution_state != 'idle':
        # Main refuses a full-history rollback mid-turn; a file-scoped restore only touches disk.
        raise AuthorityRefusal('session_busy')
    from gateway.session_ancillary import physical_target
    task_id = physical_target(authority, ref)
    from gateway.run import _checkpoint_agent_kwargs
    kwargs = _checkpoint_agent_kwargs(policy.config(authority, secrets=False))
    terminal = json.loads(policy.terminal_json)

    def run() -> dict:
        from agent.checkpoints.manager import CheckpointManager
        from tui_gateway.checkpoints import _resolve_checkpoint_hash
        mgr = CheckpointManager(enabled=bool(kwargs['checkpoints_enabled']), **{
            key[len('checkpoint_'):]: value for key, value in kwargs.items() if key.startswith('checkpoint_')})
        cwd = policy.cwd
        if not mgr.enabled and kind in ('list', 'session_diff'):
            return {'enabled': False, 'checkpoints': []} if kind == 'list' else {'enabled': False}
        # Host checkpoints are not a container-backed session's tree (main's _container_checkpoint_refusal),
        # classified under the session's frozen terminal policy, not the owner's ambient one.
        from agent.runtime_scope import bind_terminal_policy
        from terminal_backends.terminal_scope import reset_terminal_scope
        token = bind_terminal_policy(terminal, profile_home=authority.profile_id)
        try:
            refusal = mgr.unsupported_backend_reason(task_id)
        finally:
            reset_terminal_scope(token)
        if kind == 'list':
            # The TUI renders ``message``; the manager calls it ``reason``.
            listed = {'enabled': True, 'checkpoints': [
                {'hash': c.get('hash', ''), 'timestamp': c.get('timestamp', ''), 'message': c.get('reason', '')}
                for c in mgr.list_checkpoints(cwd)]}
            if params.get('undo_since') is not None and not refusal:
                # An /undo's /rollback line. ``undo_message_id`` (the rewound user row) fixes the kept prefix
                # whose newest row bounds the span from below, so a turn started since cannot move it;
                # without it ``undo_since`` is already bounded by the client (the rewired classic CLI).
                from gateway.session_local_recovery import transcript_target
                from gateway.session_persistence import authority_persistence
                from persistence.conversation.messages import ConversationRequest
                from agent.checkpoints.undo_hint import undo_hint_payload, undo_span_start
                kept, transcript = [], transcript_target(authority, ref)
                if (cut := params.get('undo_message_id')) is not None:
                    kept = [m for m in (row.as_openai_message() for row in authority_persistence(
                        authority).messages.read_conversation(transcript, ConversationRequest(include_row_ids=True)))
                            if m.get('_row_id', cut) < cut]
                if hint := undo_hint_payload(mgr, cwd, undo_span_start(params['undo_since'], kept), task_id=None):
                    listed['undo_hint'] = hint
            return listed
        if kind == 'session_diff':
            return _session_diff(mgr, cwd, refusal)
        try:
            target = _resolve_checkpoint_hash(mgr, cwd, params['hash'])
        except ValueError as exc:
            if kind == 'diff':
                raise AuthorityRefusal('invalid_checkpoint') from exc
            return {'success': False, 'error': str(exc)}
        if kind == 'diff':
            if refusal:
                raise AuthorityRefusal('unsupported_terminal_backend')
            from tui_gateway.render import render_diff
            result = mgr.diff(cwd, target)
            raw = result.get('diff', '')[:4000]
            payload = {'stat': result.get('stat', ''), 'diff': raw}
            if rendered := render_diff(raw, 80):
                payload['rendered'] = rendered
            return payload
        if refusal:
            return {'success': False, 'error': refusal}
        # Main's whole-tree /rollback keeps the user's hand-edits unless ``--all`` (``all``) says otherwise.
        from agent.checkpoints.undo_hint import checkpoint_taken_at
        taken.append(checkpoint_taken_at(cwd, target))
        return mgr.restore(cwd, target, file_path=file_path or None,
                           safe=not file_path and not params.get('all'))
    taken = []
    result = await asyncio.to_thread(run)
    if kind == 'restore' and result.get('success') and not file_path:
        result['history_removed'] = await _rewind_last_turn(connection, ref, taken[0] if taken else None)
    return result


def _session_diff(mgr, cwd, refusal):
    """``/diff session``: main's ``session_diff`` (earliest retained checkpoint vs the tree) as data,
    so the classic CLI renders it with its own terminal renderer instead of chat-sized text."""
    if refusal:
        return {'enabled': True, 'success': False, 'error': refusal}
    result = mgr.session_diff(cwd)
    if not result.get('success'):
        return {'enabled': True, 'success': False, 'error': str(result.get('error') or '')}
    diff = result.get('diff', '')
    stat = _fit_frame(result.get('stat', ''), _SESSION_DIFF_BYTES)
    body = _fit_frame(diff, _SESSION_DIFF_BYTES - _wire_bytes(stat))
    return {'enabled': True, 'success': True, 'stat': stat, 'diff': body,
            'diff_lines': len(diff.splitlines()), 'empty': bool(result.get('empty'))}


def _wire_bytes(text):
    """Bytes ``text`` takes inside a frame: JSON-escaped as ``serialize_frame`` writes it, then UTF-8."""
    return len(json.dumps(text, ensure_ascii=False).encode('utf-8', 'surrogatepass')) - 2


def _fit_frame(text, budget):
    """The longest whole-line prefix of ``text`` whose wire size fits ``budget`` bytes. The caller
    reports the uncut line count, so the client names the cut instead of the frame dropping the socket."""
    if len(text) * 6 <= budget or (len(text) <= budget and _wire_bytes(text) <= budget):
        return text
    kept, used = [], 0
    # Lines end at ``\n`` only (``splitlines`` would also cut at ``\r``, ``\f``, U+2028 inside a diff line).
    for line in re.split(r'(?<=\n)', text[:budget + 1]):  # chars cost >= 1 byte; +1 keeps a cut line over
        used += _wire_bytes(line)
        if used > budget:
            break
        kept.append(line)
    return ''.join(kept).removesuffix('\n')


async def _rewind_last_turn(connection, ref, taken=None):
    """Drop the newest user turn and everything after it (main's full ``/rollback`` restore) via the
    owner's revision-fenced ``rewind`` mutation; 0 when the transcript has no user turn, or when that turn
    ended before the checkpoint taken at ``taken`` (``/undo`` already removed the turn that made it)."""
    authority = connection.authority
    from session_rules.turns import user_originated_turn_view
    from gateway.session_local_recovery import local_history
    from agent.checkpoints.undo_hint import rollback_rewinds_newest_turn
    rows = [row for row in await asyncio.to_thread(local_history, authority, ref) if not row.get('archived')]
    users = [i for i, row in enumerate(rows) if isinstance(row.get('row_id'), int)
             and user_originated_turn_view(row) is not None]
    if not users or not rollback_rewinds_newest_turn(rows, users, taken):
        return 0
    target = rows[users[-1]]['row_id']
    from gateway.session_mutations import mutate_session
    from persistence.core.errors import MUTATION_GUARD_REFUSALS
    handle = authority._handle(ref)
    try:
        result = await mutate_session(authority, connection.actor, ref, {
            'session_id': ref.session_id, 'request_id': f'rollback:{uuid.uuid4().hex}',
            'expected_revision': handle.revision, 'expected_generation': handle.execution_generation,
            'operation': 'rewind', 'payload': {'target_message_id': target}})
    except MUTATION_GUARD_REFUSALS as exc:
        raise AuthorityRefusal('session_busy') from exc
    return int(result.get('rewound_count') or 0)
