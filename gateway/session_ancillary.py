"""Desktop/Ink projections of existing owner state, plus the session-scoped process verbs.

No legacy server, manager construction, process recovery, or execution on reads. ``process.stop``
and ``process.kill`` stop only processes ``process.list`` projects for the session; ``reload.mcp``
reconciles only the requesting profile's MCP servers; ``file.attach`` stages for one owned session.
"""
from copy import deepcopy
import asyncio
from functools import partial
import logging
from pathlib import Path
import sys

from gateway.session_busy_controls import authorize
from gateway.session_contract import SUBSCRIPTION_REQUIRED
from persistence.core.answering import answers_client, to_thread
from persistence.core.errors import AuthorityRefusal
from terminal_backends.process_owner import profile_record, started_in_profile


_SUBAGENT_FIELDS = (
    'subagent_id', 'parent_id', 'depth', 'goal', 'delegation_id', 'task_index', 'model',
    'started_at', 'status', 'tool_count', 'last_tool', 'accepting_steer',
)
_TAIL_BYTES = 16384
_PROCESS_TAIL_CHARS = 32768  # main's dock tail view (cli_process_dock.process_tail)


def handlers(connection):
    return {**{name: partial(read, connection, kind=kind) for name, kind in {
        'session.control.read': 'control', 'process.list': 'processes',
        'subagent.list': 'subagents', 'subagent.tail': 'tail',
    }.items()}, 'approval.pending': partial(approvals, connection),
        'approval.received': partial(approvals, connection, ack=True),
        'process.stop': partial(stop_processes, connection),
        'process.kill': partial(kill_process, connection), 'reload.mcp': partial(reload_mcp, connection),
        'file.attach': partial(attach_file, connection), 'tools.show': partial(show_tools, connection),
        'skills.reload': partial(reload_skills, connection),
        **{name: partial(subagent_control, connection, steer=name == 'subagent.steer')
           for name in ('subagent.steer', 'subagent.interrupt')}}


async def subagent_control(connection, ref, params, *, steer):
    """Desktop's per-child Steer / Stop: only a child of THIS session's live agent (the
    ``subagent.list`` rule). The sidecar handler never held an authority session."""
    fields = {'session_id', 'profile', 'subagent_id'} | ({'text'} if steer else set())
    if (set(params) - fields or not ref.session_id or any(not isinstance(params.get(k), str) or not params[k]
                                                           for k in fields - {'profile'})):
        raise AuthorityRefusal('invalid_params')
    if ref.session_id not in connection.authority.sessions:
        raise AuthorityRefusal('not_found')
    authorize(connection, ref, params, 'session:control')
    live, sub = connection.authority.sessions[ref.session_id], params['subagent_id']
    target = physical_target(connection.authority, ref)  # reads storage: before the event lock
    with live.event_stream.lock:
        _require_current_route(connection.authority, ref, target=target)
        parent, records = _owner_objects(connection.authority, ref)
        child = next((r['agent'] for r in records if r.get('subagent_id') == sub), None)
    if not steer and child is None:  # not live yet: this session's own continue may hold it before its start
        from agent.subagents.auto_resume import stop_unregistered_continue
        recorded = await asyncio.to_thread(stop_unregistered_continue, parent, sub)
        with live.event_stream.lock:  # it attached meanwhile: stop the running child itself
            if connection.authority.sessions.get(ref.session_id) is not live:
                raise AuthorityRefusal('stale_generation')
            _require_current_route(connection.authority, ref, target=target)
            owner, records = _owner_objects(connection.authority, ref)
            if owner is not parent:
                raise AuthorityRefusal('stale_generation')
            if recorded:
                return {'found': True, 'subagent_id': sub}
            child = next((r['agent'] for r in records if r.get('subagent_id') == sub), None)
        if child is None and recorded is None:
            raise AuthorityRefusal('storage_unavailable')
    if not steer:
        from agent.subagents.registry import interrupt_child
        return {'found': interrupt_child(child, sub, source='Desktop'),
                'subagent_id': sub}
    from agent.subagents import registry
    with registry._active_subagents_lock:  # linearized with the child's final steer drain
        record = registry._active_subagents.get(sub)
        queued = bool(child is not None and record and record.get('agent') is child and record.get('accepting_steer')
                      and child.steer(params['text']))
    return {'status': 'queued' if queued else 'rejected', 'subagent_id': sub, 'text': params['text']}


async def show_tools(connection, ref, params):
    """``/tools``: the session's catalog as main's CLI listed it (``get_tool_definitions`` with the
    session's toolsets, pre tool_search assembly), resolved in the owner, where the MCP and plugin
    tools live. Rows carry the first description sentence, grouped by toolset."""
    if set(params) - {'session_id', 'profile'} or not isinstance(ref.session_id, str) or not ref.session_id:
        raise AuthorityRefusal('invalid_params')
    authority = connection.authority
    if ref.session_id not in authority.sessions:
        raise AuthorityRefusal('not_found')
    authorize(connection, ref, params, 'session:read')
    from gateway.session_authorities import owner_scope
    from gateway.session_policy import policy_for_source
    policy = policy_for_source(authority.runner, authority.sessions[ref.session_id].source)
    agent = authority.agent(ref)

    def build():
        from tools import schemas as tool_schemas
        from agent.skill_utils import parse_config_string_list
        from tools.toolsets import session_disabled_toolsets
        with owner_scope(authority):
            if agent is not None:
                enabled, disabled = getattr(agent, 'enabled_toolsets', None), getattr(agent, 'disabled_toolsets', None)
            else:
                config = policy.config(authority, secrets=False) if policy is not None else {}
                enabled = list(policy.current_toolsets(config)) if policy is not None else None
                disabled = session_disabled_toolsets(parse_config_string_list(
                    (config.get('agent') or {}).get('disabled_toolsets')) or None,
                    policy.platform if policy is not None else 'cli',
                    oneshot=policy is not None and policy.source == 'oneshot')
            tools = tool_schemas.get_tool_definitions(enabled_toolsets=enabled, disabled_toolsets=disabled,
                                                     quiet_mode=True, skip_tool_search_assembly=True)
            sections = {}
            for tool in sorted(tools or [], key=lambda item: item['function']['name']):
                name = tool['function']['name']
                desc = str(tool['function'].get('description', '') or '').split('\n')[0]
                if '. ' in desc:
                    desc = desc[:desc.index('. ') + 1]
                sections.setdefault(tool_schemas.get_toolset_for_tool(name) or 'unknown', []).append(
                    {'name': name, 'description': desc})
        return {'sections': [{'name': n, 'tools': rows} for n, rows in sorted(sections.items())],
                'total': len(tools or [])}
    return await asyncio.to_thread(build)


async def reload_skills(connection, ref, params):
    """``/reload skills`` (and the CLI's ``/skills install``): rescan the skill dirs in the owner,
    whose skill-command map serves this session's skill and bundle invocations. The CLI renders
    main's lines from ``result`` and queues main's next-turn note itself."""
    if set(params) - {'session_id', 'profile'} or not isinstance(ref.session_id, str) or not ref.session_id:
        raise AuthorityRefusal('invalid_params')
    authority = connection.authority
    if ref.session_id not in authority.sessions:
        raise AuthorityRefusal('not_found')
    authorize(connection, ref, params, 'session:control')
    from gateway.session_authorities import owner_scope
    from gateway.session_policy import policy_for_source, policy_scope
    policy = policy_for_source(authority.runner, authority.sessions[ref.session_id].source)

    def rescan():
        from agent.skill_commands import reload_skills as rescan_skills
        with owner_scope(authority), policy_scope(policy, authority=authority):
            return rescan_skills()
    result = await asyncio.to_thread(rescan)
    added, removed = result.get('added') or [], result.get('removed') or []
    lines = ['Reloading skills...'] + ([] if added or removed else ['No new skills detected.'])
    for label, items in (('Added skills:', added), ('Removed skills:', removed)):
        if items:
            lines.append(label)
            lines.extend(f"  - {item.get('name', '')}" for item in items)
    lines.append(f"{int(result.get('total') or 0)} skill(s) available")
    return {'output': '\n'.join(lines), 'result': result}


async def attach_file(connection, ref, params):
    """Desktop's non-image attachment: stage the file for this session (its frozen launch cwd and
    the owner profile's ``attachments/``) and hand back the ``@file:`` ref its next submit carries.
    The sidecar handler looked the session up in its own table, which never holds an authority
    session, so every file drop failed with ``session not found``.

    A browser pick arrives as ``staged_upload`` (the Webapp upload route's receipt,
    ``hermes_cli/staged_uploads.py``): it is copied out of the profile it was uploaded to, which must
    be one this connection may reach."""
    staged_upload = params.get('staged_upload')
    if (set(params) - {'session_id', 'profile', 'path', 'data_url', 'name', 'staged_upload'} or not ref.session_id
            or any(not isinstance(value, str) for key, value in params.items() if key != 'staged_upload')
            or (staged_upload is not None and not isinstance(staged_upload, dict))):
        raise AuthorityRefusal('invalid_params')
    if ref.session_id not in connection.subscriptions:
        raise AuthorityRefusal('permission_denied', **SUBSCRIPTION_REQUIRED)
    authorize(connection, ref, params, 'session:submit')
    if staged_upload is not None and not _reachable_upload_home(connection, staged_upload.get('profile_home')):
        raise AuthorityRefusal('permission_denied')
    from gateway.session_policy import policy_for_source
    authority = connection.authority
    source = authority.sessions[ref.session_id].source
    policy = policy_for_source(authority.runner, source)
    # The staging helpers are bound onto the sidecar module's globals (method_ctx.bind_module).
    from tui_gateway import server

    def stage():
        if policy is None:
            from tools.session_search_tool import _cross_profile_reads_confined
            if _cross_profile_reads_confined(None):
                session['attachment_own_home'] = Path(authority.profile_id)
        if staged_upload is not None:
            # Only the receipt is read: a supplied path/data_url never stands in for a missing upload.
            return server._stage_browser_file_attachment(session, staged_upload, params.get('name', ''))
        return server._stage_session_file_attachment(
            session, raw_path=params.get('path', ''), data_url=params.get('data_url', ''),
            name=params.get('name', ''))
    from tui_gateway.prompt_attachments import AttachmentReadPermissionError
    try:
        cwd = policy.cwd if policy is not None else await asyncio.to_thread(_messaging_attachment_cwd, authority, source)
        session = {'cwd': cwd, 'profile_home': authority.profile_id}
        stored, uploaded = await asyncio.to_thread(stage)
    except AuthorityRefusal:
        raise
    except (ValueError, OverflowError) as exc:
        raise AuthorityRefusal('invalid_params') from exc
    except AttachmentReadPermissionError as exc:
        raise AuthorityRefusal(
            'permission_denied',
            field='path',
            detail='gateway cannot read the attached file (permission denied)',
        ) from exc
    except OSError as exc:
        raise AuthorityRefusal('storage_unavailable') from exc
    # A lane's workspace is its live terminal cwd, not a frozen launch cwd: a relative ref names
    # another file once that moves, an absolute one is refused by the expansion instead.
    ref_path = server._attachment_ref_path(session, stored) if policy is not None else str(stored)
    return {'attached': True, 'name': stored.name, 'path': str(stored), 'ref_path': ref_path,
            'ref_text': f'@file:{server._format_ref_value(ref_path)}', 'uploaded': uploaded}


def _messaging_attachment_cwd(authority, source) -> str:
    """Use the same workspace as inbound references, never a client-supplied cwd.

    Messaging sessions have no local launch receipt. Their workspace is the root the lane's turn
    expands ``@file:`` in, read in the dispatch's owner scope (this worker inherits it) as that
    turn reads it: the profile's policy under multiplex, the gateway's own ``TERMINAL_CWD`` on a
    single profile. A file referenced in place against any other root is not the turn's file. A
    root that is not a directory on this host (a sandbox or ssh cwd, a removed folder) holds
    nothing to reference in place, so the file is copied into the owner's ``attachments/``. A
    missing owner or an empty root must not borrow the daemon's working directory. Local sessions
    still require their restored launch policy.
    """
    from gateway.profile_routing import ProfileRouteRejected
    from gateway.run_profile_home import resolve_profile_home_for_source
    from gateway.session_context_refs import _inbound_cwd
    from gateway.session_route_recovery import _messaging_platform
    from terminal_backends.terminal_scope import TerminalPolicyUnavailable

    if source is None or _messaging_platform(source.platform.value) is None:
        raise AuthorityRefusal('permission_denied')
    home = Path(authority.profile_id).resolve()
    try:
        routed = resolve_profile_home_for_source(authority.runner, source).resolve()
    except ProfileRouteRejected as exc:
        raise AuthorityRefusal('profile_mismatch') from exc
    if routed != home:
        raise AuthorityRefusal('profile_mismatch')
    if not home.is_dir():
        raise AuthorityRefusal('storage_unavailable')
    try:
        cwd = _inbound_cwd(authority.runner, source)
    except TerminalPolicyUnavailable as exc:
        raise AuthorityRefusal('storage_unavailable', field='terminal',
                               detail='the profile terminal policy cannot be read') from exc
    if not cwd:
        raise AuthorityRefusal('storage_unavailable')
    try:
        # Spelled as the expansion spells it (agent/context_references.py): a ``~`` or relative root
        # read any other way is a second directory.
        return str(Path(cwd).expanduser().resolve())
    except (RuntimeError, OSError) as exc:  # ``~user`` of no account: the turn expands nothing there either
        raise AuthorityRefusal('storage_unavailable', field='terminal',
                               detail='the workspace cannot be resolved') from exc


def _reachable_upload_home(connection, raw_home) -> bool:
    """A staged upload's source profile: this authority's own home or, for a host-scoped grant, a
    sibling this process serves (an owner-routed tile can receive a foreground browser pick). Never
    any other profile on disk, whatever its descriptor names."""
    from pathlib import Path
    if not isinstance(raw_home, str) or not raw_home:
        return False
    homes = {connection.authority.profile_id}
    if connection.host_scoped:
        registry = getattr(getattr(connection.authority, 'runner', None), 'session_authorities', None)
        homes |= {sibling.profile_id for sibling in (registry or ())}
    try:
        target = Path(raw_home).resolve()
        return any(Path(home).resolve() == target for home in homes)
    except (OSError, ValueError):
        return False


async def approvals(connection, ref, params, *, ack=False):
    """The Desktop's approval replay (``approval.pending``) and card ack (``approval.received``)
    over the owner's generation-bound prompt projection. Left to the legacy sidecar they answered
    ``session not found`` for every authority session, which the renderer reads as a reaped
    runtime and answers with a mid-turn re-resume."""
    fields = {'session_id', 'profile'} | ({'request_id'} if ack else set())
    if (set(params) - fields or not isinstance(ref.session_id, str) or not ref.session_id
            or (ack and (not isinstance(params.get('request_id'), str) or not params['request_id']))):
        raise AuthorityRefusal('invalid_params')
    authority = connection.authority
    if ref.session_id not in authority.sessions:
        raise AuthorityRefusal('not_found')
    authorize(connection, ref, params, 'session:read')
    live = authority.sessions[ref.session_id]
    with live.event_stream.lock:
        pending = [(route, prompt) for route, prompt in live.controls.pending.values() if prompt['kind'] == 'approval']
    if ack:
        from approval.gate import ack_gateway_approval
        route = next((route for route, prompt in pending if prompt['prompt_id'] == params['request_id']), None)
        return {'acknowledged': route is not None and ack_gateway_approval(route, params['request_id'])}
    # The replay redraws the card in place: without its kind a schedule card comes back as a command card.
    return {'approvals': [{'request_id': prompt['prompt_id'], 'command': prompt['command'],
                           'description': prompt['description'], 'choices': list(prompt['choices']),
                           'allow_permanent': 'always' in prompt['choices'],
                           **({'kind': prompt['approval_kind']} if 'approval_kind' in prompt else {}),
                           **({'jobs': deepcopy(prompt['jobs'])} if 'jobs' in prompt else {})}
                          for _, prompt in pending]}


@answers_client
async def read(connection, ref, params, *, kind):
    fields = {'session_id', 'profile'} | ({'subagent_id'} if kind == 'tail' else set())
    if (set(params) - fields or not isinstance(ref.session_id, str) or not ref.session_id
            or (kind == 'tail' and (not isinstance(params.get('subagent_id'), str)
                                   or not params['subagent_id']))):
        raise AuthorityRefusal('invalid_params')
    authority = connection.authority
    # Cold adoption belongs to session.resume, never an ancillary poll.
    if ref.session_id not in authority.sessions:
        raise AuthorityRefusal('not_found')
    authorize(connection, ref, params, 'session:read')
    # In a worker thread (it inherits the dispatch's owner scope): the projection takes the session's
    # event lock, which every streamed token takes too, reads state.db (compression lineage, local
    # receipt, control meta) and the process registry under its lock. Clients poll these every 1-5 s per
    # open session, so on the loop they were a large share of loop time with many sessions running.
    live = authority.sessions[ref.session_id]

    def project():
        if kind == 'control':  # persisted state only: no live object to read under the event lock
            return locked_projection(authority, live, ref, partial(_project, authority, ref, params, kind), lock=False)

        def run():
            # The receipt and lineage reads touch state.db, so they run BEFORE the event lock (no storage
            # I/O under it: persistence.core.io_guard): ``approval.pending`` takes that lock on the loop.
            target = physical_target(authority, ref)
            if kind == 'tail':
                # Transcript file I/O runs AFTER releasing live.event_stream.lock so streamed tokens never stall on disk.
                path = locked_projection(
                    authority, live, ref, partial(_project_tail_path, authority, ref, params['subagent_id'], target))
                return _read_tail_file(params['subagent_id'], path)
            lineage = _process_lineage(authority, ref, live) if kind == 'processes' else frozenset()
            stored = _compression_lineage(getattr(authority, 'persistence', None), target) if kind == 'subagents' else None
            finished = _finished_delegations(target, stored) if kind == 'subagents' else None
            return locked_projection(authority, live, ref,
                                     partial(_project, authority, ref, params, kind, lineage, stored, target, finished))

        return _while_live(authority, live, ref, run)
    return await to_thread(project)


def _while_live(authority, live, ref, fn):
    """Run *fn()*; a ``KeyError`` after delete/prune popped *live* from ``authority.sessions`` is
    ``not_found``, not a dispatch crash."""
    try:
        return fn()
    except KeyError:
        if authority.sessions.get(ref.session_id) is not live:
            raise AuthorityRefusal('not_found') from None
        raise


def locked_projection(authority, live, ref, project, *, lock=True):
    """``project()`` under the session's event lock (``lock=False``: without it), off the loop
    (``session.transcript`` reads a ``subagent_id``'s roster here)."""
    from contextlib import nullcontext
    with live.event_stream.lock if lock else nullcontext():
        return _while_live(authority, live, ref, project)


def _project_tail_path(authority, ref, subagent_id, target=None):
    _require_current_route(authority, ref, target=target)
    _, records = _owner_objects(authority, ref)
    return _subagent_tail_path(records, subagent_id)


def _project(authority, ref, params, kind, lineage=frozenset(), stored=None, target=None, finished=None):
    if kind == 'control':
        # Persisted per session id, never the route's live objects: readable after a messaging
        # route moved on to another conversation.
        return {'control': control_snapshot(authority, ref)}
    _require_current_route(authority, ref, target=target)
    agent, records = _owner_objects(authority, ref, include_fallback_evicted=kind == 'subagents', stored=stored)
    if kind == 'subagents':
        failed, outcomes = finished or ([], [])
        return {'subagents': [subagent_row(record) for record in records], 'delegations': failed,
                'outcomes': outcomes}
    if kind == 'tail':
        return subagent_tail(records, params['subagent_id'])
    return {'processes': process_snapshot(authority, ref, agent, records, lineage)}


async def _owned_targets(connection, ref, params, *, select):
    """``(registry, ids)``: the session's own processes (what ``process.list`` shows) that
    ``select(process)`` keeps; ``(None, [])`` when no process was ever registered here. Off the loop
    like ``read``, with the state.db lineage walk outside the session's event lock."""
    authority = connection.authority
    if ref.session_id not in authority.sessions:
        raise AuthorityRefusal('not_found')
    authorize(connection, ref, params, 'session:control')

    live = authority.sessions[ref.session_id]

    def targets(lineage, target):
        _require_current_route(authority, ref, target=target)
        agent, records = _owner_objects(authority, ref)
        module = sys.modules.get('terminal_backends.process_registry')
        if module is None:
            return None, []
        registry = module.process_registry
        keys, owners = _ownership(authority, ref, agent, records, lineage)
        home = profile_record(authority.profile_id)
        with registry._lock:
            return registry, [p.id for p in _owned_locked(registry, keys, owners, home) if select(p)]

    def lookup():
        return _while_live(
            authority, live, ref,
            lambda: locked_projection(authority, live, ref, partial(
                targets, _process_lineage(authority, ref, live), physical_target(authority, ref))))
    return await asyncio.to_thread(lookup)


async def kill_process(connection, ref, params):
    """Desktop's per-process Stop: one process THIS session owns (the ``process.list`` rule); any
    other id, another chat's included, is ``process_not_found``. The legacy sidecar handler looked the
    session up in its own table, which never holds an authority session."""
    if (set(params) - {'session_id', 'process_id', 'profile'} or not ref.session_id
            or not isinstance(params.get('process_id'), str) or not params['process_id']):
        raise AuthorityRefusal('invalid_params')
    registry, ids = await _owned_targets(connection, ref, params, select=lambda p: p.id == params['process_id'])
    if not ids:
        # Never ``not_found``: Desktop reads that reason as "this chat is gone" (dokterdok N64).
        raise AuthorityRefusal('process_not_found')
    return await asyncio.to_thread(registry.kill_process, ids[0])


async def reload_mcp(connection, ref, params):
    """Desktop's MCP add / toggle / repair: bring THIS profile's live MCP servers in step with its
    config (the owner's housekeeping reconcile, run now) and refresh this profile's cached agents.
    Never the sidecar's teardown of every server, which cut every chat's in-flight MCP calls. The calling
    session's MCP servers then change as a new policy generation when it is idle (``session``: applied,
    unchanged or busy); other sessions take theirs when next attached. A configured server that did not
    connect is named: a refusal when nothing took effect (no server registered or removed, no session
    generation), else ``unavailable`` beside the success. A call naming ``rev``, the revision the session
    already holds, is that same nothing-left-to-load, answered as success with ``loaded_rev``."""
    if set(params) - {'session_id', 'confirm', 'always', 'answer', 'rev', 'profile'}:
        raise AuthorityRefusal('invalid_params')
    if 'session:control' not in connection.actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    from approval.slash_confirm import mcp_reload_choice, mcp_reload_opt_out, mcp_reload_refusal
    home = Path(connection.authority.profile_id)

    def decide():
        consent = mcp_reload_choice(params)
        return consent, mcp_reload_refusal(consent)
    consent, refusal = await asyncio.to_thread(_in_profile_scope, home, decide)
    if refusal is not None:
        return refusal
    from tools.mcp.auth import suppress_interactive_oauth
    from tools.mcp import manager as discovery

    def reconcile():
        with suppress_interactive_oauth():
            # A ``rev`` call is the TUI config watcher, which re-polls a refusal on its own timer:
            # only a user's reload skips the connect backoff, or the watcher would bypass it.
            if 'rev' not in params:
                discovery.retry_mcp_connections_now()
            reconciled = discovery.reconcile_mcp_servers_with_config()
            if 'rev' not in params:
                from tools.mcp.runtime import wake_disconnected_mcp_servers  # health: allow PLC0415 -- keep mcp lazy
                wake_disconnected_mcp_servers()
            return reconciled, *discovery.mcp_reload_outcome()
    result, ready, failed = await asyncio.to_thread(reconcile)

    # In the profile's scope: its config takes the opt-out, its language words the notes.
    def settle():
        opted, line = mcp_reload_opt_out(consent)
        return opted, discovery.mcp_reload_notes(bool(ready), failed, "" if opted else line)
    opted_out, notes = await asyncio.to_thread(_in_profile_scope, home, settle)
    # ``added`` is what reconcile attempted: only those now registered (live or lazy) changed anything.
    result = {**result, 'added': [name for name in result.get('added', []) if name not in failed]}
    from gateway.session_authorities import served_profile_name
    runner = connection.authority.runner
    multiplex = bool(getattr(runner.config, 'multiplex_profiles', False))
    runner._mcp_reload_refresh_cached_agents(multiplex, served_profile_name(connection.authority.profile_id))
    session = await _commit_session_mcp(connection, ref, params)
    held_rev = await _held_mcp_rev(connection, ref) if params.get('rev') else ''
    # Refuse only a reload whose own work did not take effect: a call that names the revision the session
    # already holds has nothing left to load, and refusing it leaves a client that acknowledges on
    # ``reloaded`` retrying a parked server at poll rate with no way to close the handshake (#141769).
    if (failed and session != 'applied' and not (result.get('removed') or result['added'])
            and params.get('rev') != held_rev):
        raise AuthorityRefusal('mcp_servers_unavailable', field='mcp_servers',
                               detail=f'{_OPT_OUT_DETAIL.get((consent, opted_out), "")}did not connect: {", ".join(failed)}')
    changed = ', '.join(f'{k}: {", ".join(v)}' for k, v in result.items() if v) or 'no server changes'
    note = {'applied': '; this chat\'s tools changed for its next turn',
            'busy': '; this chat is busy: its new tools apply once the turn finishes and reload runs again '
                    'or the chat is reopened'}.get(session or '', '')
    selected = {'session_servers': await asyncio.to_thread(_session_servers, connection.authority, ref.session_id,
                                                           ready)} if session else {}
    return {'status': 'reloaded', 'message': '\n'.join([f'MCP servers reconciled ({changed}){note}', *notes]),
            **({'opted_out': True} if opted_out else {}), **({'loaded_rev': held_rev} if held_rev else {}),
            **({'session': session} if session else {}), **({'unavailable': failed} if failed else {}), **selected}


async def _held_mcp_rev(connection, ref):
    """The ``mcp_rev`` this session's committed policy already holds — the value ``config.get mtime`` shipped
    the client — or ``''`` when the call names no live local session. The policy is read on the loop (it
    walks ``authority.sessions`` and the adapter's maps, which only the loop mutates); only the config read
    and hash go to a worker thread."""
    sid = getattr(ref, 'session_id', None)
    live = connection.authority.sessions.get(sid) if sid else None
    if live is None or live.source is None:
        return ''
    from gateway.session_policy import policy_for_source
    policy = policy_for_source(connection.authority.runner, live.source)
    return await asyncio.to_thread(_in_profile_scope, Path(connection.authority.profile_id), _mcp_revision, policy)


def _mcp_revision(policy):
    from gateway.session_config import mcp_revision
    from hermes_cli.config import load_config
    return mcp_revision(policy, load_config())


# A refusal has no ``opted_out`` for the client to render, and its detail is one wire line cut at 160 characters:
# the opt-out state leads so a long server list cannot cut it off.
_OPT_OUT_DETAIL = {('always', True): 'confirm prompt now off; ',
                   ('always', False): 'confirm prompt still on (opt-out not saved); '}


def _in_profile_scope(home, fn, *args):
    """``fn(*args)`` inside *home*'s profile runtime scope (config, secrets, terminal policy) on a worker thread."""
    from gateway.run import _profile_runtime_scope
    with _profile_runtime_scope(home):
        return fn(*args)


def _session_servers(authority, sid, ready):
    """The profile MCP servers the session's committed policy runs (its toolsets name them) that are *ready*
    (live or lazy): a server connected for the profile is not one a chat with ``no_mcp``, an explicit pick or
    a platform allowlist enabled, and one the policy names but that parked serves the chat nothing."""
    import json
    from gateway.session_policy import restore_policy
    from gateway.session_persistence import authority_persistence
    from tools.toolsets import enabled_mcp_server_names
    policy = restore_policy(authority_persistence(authority).bindings.receipt(sid).policy)
    return sorted(set(policy.toolsets) & enabled_mcp_server_names(json.loads(policy.config_json)) & set(ready))


@answers_client
async def _commit_session_mcp(connection, ref, params):
    """The calling local session's MCP servers as a gateway-committed generation (``commit_refresh``):
    never a running or queued turn's, never another session's."""
    from gateway.config import Platform
    authority, sid = connection.authority, getattr(ref, 'session_id', None)
    live = authority.sessions.get(sid) if sid else None
    if live is None or live.source is None or live.source.platform != Platform.LOCAL:
        return None
    authorize(connection, ref, params, 'session:control')
    from gateway.session_policy_refresh import commit_refresh
    try:
        return 'applied' if await commit_refresh(authority, ref, mcp_only=True) else 'unchanged'
    except AuthorityRefusal as exc:
        if exc.reason not in {'session_busy', 'unknown_execution', 'revision_conflict'}:
            raise
        return 'busy'


async def stop_processes(connection, ref, params):
    """Ink ``/stop``: kill the background processes this session owns (what ``process.list``
    shows), never the registry-wide ``kill_all`` the legacy sidecar ran, which on the shared owner
    reached every chat, Desktop window and served profile (dokterdok N2). An explicit stop, so a
    ``persist_on_release`` job of THIS session is still reached (#41225)."""
    if set(params) - {'session_id', 'profile'} or not isinstance(ref.session_id, str) or not ref.session_id:
        raise AuthorityRefusal('invalid_params')
    registry, targets = await _owned_targets(connection, ref, params,
                                       select=lambda p: not p.exited or p._scope_stop_pending)

    def kill():
        results = [registry.kill_process(pid, source='process.stop', consume_output=False) for pid in targets]
        return sum(r.get('status') in {'killed', 'already_exited'} and 'scope_stop_failed' not in r
                   for r in results)
    killed = await asyncio.to_thread(kill) if targets else 0
    return {'killed': killed, 'delegations': await asyncio.to_thread(_interrupt_delegations, connection.authority, ref)}


def _interrupt_delegations(authority, ref):
    """Main's ``/stop`` also interrupted the background (async) delegations; here only the ones this
    session dispatched (its route or its durable id), never another chat's."""
    module = sys.modules.get('agent.subagents.background')
    if module is None:
        return 0
    return module.interrupt_for_session(session_key=authority.sessions[ref.session_id].route,
                                        parent_session_id=physical_target(authority, ref), reason='/stop')


def _finished_delegations(target, lineage=frozenset()):
    """``(failed, outcomes)`` of the async delegations this conversation dispatched, from the durable
    store (``delegation_outcomes_for_session``, tui_gateway's ``subagent.list`` reader): the live roster
    forgets ended children and dies with a process reload. A gateway turn stamps no UI session id, so the
    selectors are the stored ids its agent ran under: *target* and its compression *lineage*
    (``_compression_lineage``, walked from *target* in state.db), since a rotating compression moves the
    conversation to a new id while calls dispatched before it stay stamped with the old one. Read in the
    dispatch's owner scope (this worker inherits it), so only the owning profile's store; a store error
    degrades to no rows."""
    from agent.subagents.background import delegation_outcomes_for_session
    try:
        return delegation_outcomes_for_session(parent_session_id=target, parent_session_ids=lineage or ())
    except Exception:
        logging.getLogger(__name__).debug('subagent.list: finished-delegation read failed', exc_info=True)
        return [], []


def _require_current_route(authority, ref, *, target=None):
    """The route still serves this conversation (a reused route must not lend its objects)."""
    live = authority.sessions[ref.session_id]
    target = physical_target(authority, ref) if target is None else target
    store = authority.runner.session_store
    with store._lock:
        entry = store._entries.get(live.route)
        if entry is None or entry.session_id != target:
            raise AuthorityRefusal('stale_generation')


def _owner_objects(authority, ref, *, include_fallback_evicted=False, stored=None):
    """``(agent, subagent records)`` of this in-process session. Process-local registries cannot
    describe (or stop) another interpreter's live objects: a managed worker is refused rather than
    answered with an empty success."""
    from gateway.session_managed_worker import managed_policy
    if managed_policy(authority, ref) is not None:
        raise AuthorityRefusal('unsupported_projection')
    agent = authority.agent(ref)
    session_id = (ref.session_id if stored is not None else physical_target(authority, ref)) if include_fallback_evicted else None
    route = authority.sessions[ref.session_id].route if include_fallback_evicted else None
    session_db = getattr(authority, 'persistence', None) if include_fallback_evicted else None
    return agent, subagent_records(
        agent, session_id=session_id, session_db=session_db, route=route, target_sids=stored,
        include_fallback_evicted=include_fallback_evicted)


def physical_target(authority, ref):
    from gateway.config import Platform
    source = authority.sessions[ref.session_id].source  # None: a history mount
    if source is not None and source.platform == Platform.LOCAL:
        from gateway.session_persistence import authority_persistence
        return authority_persistence(authority).bindings.receipt(ref.session_id).current_target
    return ref.session_id


def control_snapshot(authority, ref):
    from hermes_cli.goals import GoalState
    from hermes_cli.loops import LoopState
    from hermes_cli.heartbeat import HeartbeatState
    # These pure serializers don't bind/import the legacy server. In particular
    # do not reuse _snapshot_control: its manager loader can write on a read.
    from tui_gateway.methods_session_control import (
        _safe_goal_snapshot, _safe_loop_snapshot, _safe_heartbeat_snapshot,
        _snapshot_revision, _snapshot_updated_at,
    )
    from gateway.session_persistence import authority_persistence
    store = authority_persistence(authority)
    # Compression carries goal/loop/heartbeat to the continuation: read the current segment.
    target = store.lineage.tip(physical_target(authority, ref))
    states = []
    keys = tuple(kind + ':' + target for kind in ('goal', 'loop', 'heartbeat'))
    for raw, cls in zip(store.state_meta.get_many(keys), (GoalState, LoopState, HeartbeatState)):
        try:
            states.append(cls.from_json(raw) if raw else None)
        except (ValueError, TypeError, AttributeError) as exc:
            raise AuthorityRefusal('storage_unavailable') from exc
    goal_state, loop_state, heartbeat_state = states
    goal = _safe_goal_snapshot(goal_state)
    # Project the persisted barrier, not GoalManager.is_waiting(), which clears
    # satisfied barriers and can query unrelated processes during a UI refresh.
    deferred = bool(goal and goal['status'] == 'active' and not goal.get('wait_barrier'))
    loop = _safe_loop_snapshot(loop_state, deferred_by_goal=bool(
        deferred and loop_state and loop_state.status == 'active'))
    heartbeat = _safe_heartbeat_snapshot(heartbeat_state)
    return {'goal': goal, 'loop': loop, 'heartbeat': heartbeat,
            'revision': _snapshot_revision(goal, loop, heartbeat),
            'updated_at': _snapshot_updated_at(*states)}


def _has_fallback_evicted_ancestor(agent, target_sids, expected_db, route, registry):
    if not target_sids:
        return False
    for current in registry.ancestors(agent):
        marker = getattr(current, '_evicted_on_fallback', False)
        if not (marker is True or (isinstance(marker, str) and bool(marker))):
            continue
        if getattr(current, 'session_id', None) not in target_sids:
            continue
        if (expected_db is not None or getattr(current, '_session_db', None) is not None) and getattr(current, '_session_db', None) is not expected_db:
            continue
        if route is not None and marker != route:
            continue
        if route is None and isinstance(marker, str) and getattr(current, 'gateway_session_key', None) not in (None, marker):
            continue
        return True
    return False


def subagent_records(parent, session_id=None, *, session_db=None, route=None, include_fallback_evicted=True,
                     target_sids=None):
    registry = sys.modules.get('agent.subagents.registry')
    target_sid = (session_id or getattr(parent, 'session_id', None)) if include_fallback_evicted else None
    if registry is None or (parent is None and not target_sid):
        return []
    expected_db = session_db if session_db is not None else getattr(parent, '_session_db', None)
    effective_route = route if route is not None else getattr(parent, 'gateway_session_key', None)
    # A rotating /compress moves the conversation to a new stored id; an evicted parent keeps its earlier one.
    # *target_sids*: that walk, read by a caller that holds the event lock (no storage I/O under it).
    target_sids = _compression_lineage(expected_db, target_sid) if target_sids is None else target_sids
    with registry._active_subagents_lock:
        records = list(registry._active_subagents.values())
        owned = {id(record): record for record in records
                 if (parent is not None and registry._is_descendant_of(record.get('agent'), parent))
                 or _has_fallback_evicted_ancestor(record.get('agent'), target_sids, expected_db, effective_route, registry)
                 or _owned_by_lineage(record, target_sids, expected_db)}
        return [dict(record) for record in records
                if id(record) in owned or _below_owned(record, owned.values(), expected_db, registry)]


def _below_owned(record, owned, expected_db, registry):
    """A worker of a child this roster already owns, in the same profile's store. After a parent
    rebuild or eviction the orchestrator is found by its durable owner id, but its worker's owner id names the
    orchestrator and its spawn ancestry runs through the old parent, so only the orchestrator links it."""
    from persistence_assembly import store_home_key

    expected = store_home_key(expected_db)
    if expected is None or store_home_key(getattr(record.get('agent'), '_session_db', None)) != expected:
        return False
    return any(registry._is_descendant_of(record.get('agent'), r.get('agent')) for r in owned)


def _owned_by_lineage(record, target_sids, expected_db):
    """The read-only roster follows the conversation, as ``delegate_task(action="list")`` does: a
    child whose durable owner id is in this session's compression lineage, written to the same
    profile's store. Without it every cached-agent rebuild (``/reasoning``, ``/model``, a
    policy refresh, idle eviction) hid still-running children from the dock while the status bar
    kept counting them. Control and tail stay pinned to the resident parent."""
    if not target_sids or record.get('owner_agent_session_id') not in target_sids:
        return False
    from persistence_assembly import store_home_key

    expected = store_home_key(expected_db)
    return expected is not None and store_home_key(getattr(record.get('agent'), '_session_db', None)) == expected


def _compression_lineage(db, session_id):
    """*session_id* plus the sessions it continues by compression, walked backward so a closed sibling under a compressed parent cannot divert the walk."""
    if not session_id:
        return frozenset()
    from persistence_assembly import Persistence
    ids, current = {session_id}, session_id
    if isinstance(db, Persistence):
        row = db.sessions.get(current)
        while row and db.lineage.is_compression_child(row) and row.parent_session_id not in ids and len(ids) < 200:
            current = row.parent_session_id
            ids.add(current)
            row = db.sessions.get(current)
        return frozenset(ids)
    is_child, get = getattr(db, '_is_compression_child_row', None), getattr(db, 'get_session', None)
    if callable(is_child) and callable(get):
        row = get(current)
        while row and is_child(row) and row['parent_session_id'] not in ids and len(ids) < 200:
            current = row['parent_session_id']
            ids.add(current)
            row = get(current)
        return frozenset(ids)
    lineage = getattr(db, 'get_compression_lineage', None)
    found = lineage(session_id) if callable(lineage) else None
    return frozenset(found if isinstance(found, (list, tuple)) else ()) | ids


def subagent_row(record):
    """One ``subagent.list`` row; ``child_session_id`` is the child's own stored session, the one
    ``session.transcript`` reads for its ``subagent_id``."""
    from agent.subagents.registry import snapshot_started_at
    child = getattr(record.get('agent'), 'session_id', None)
    return {**{key: record.get(key) for key in _SUBAGENT_FIELDS}, 'started_at': snapshot_started_at(record),
            'child_session_id': child if isinstance(child, str) and child else None}


def _subagent_tail_path(records, subagent_id):
    record = next((r for r in records if r.get('subagent_id') == subagent_id), None)
    return getattr(record.get('agent'), '_live_transcript_path', None) if record else None


def _read_tail_file(subagent_id, path):
    result = {'subagent_id': subagent_id, 'available': False, 'text': '', 'truncated': False}
    if not path:
        return result
    try:
        with open(path, 'rb') as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - _TAIL_BYTES))
            text = stream.read(_TAIL_BYTES).decode('utf-8', errors='ignore')
    except OSError:
        return result
    return {**result, 'available': True, 'text': text, 'truncated': size > _TAIL_BYTES}


def subagent_tail(records, subagent_id):
    return _read_tail_file(subagent_id, _subagent_tail_path(records, subagent_id))


def plugin_activity_counts(home, route):
    """No cold adoption, admission, process recovery or fall back to the launch profile."""
    from gateway.config import Platform
    from gateway.run import _gateway_runner_ref
    from gateway.session_authorities import authority_for_home, owner_scope, require_serving
    from gateway.session_contract import SessionRef

    runner = _gateway_runner_ref()
    if not runner or not home or not isinstance(route, str) or not route:
        return None
    authority = authority_for_home(runner, home)
    if authority is None:
        return None
    try:
        with owner_scope(authority):
            require_serving(authority)
            entry = runner.session_store.lookup_by_session_key(route)
            if entry is None or entry.origin is None or entry.origin.platform == Platform.LOCAL:
                return None
            sid = authority.logical_owner(entry.session_id)
            live = authority.sessions.get(sid)
            if live is None or live.detached or live.route != route or live.source is None:
                return None
            if not runner._is_user_authorized_for_source(live.source, allow_adapter_delegation=False):
                return None
            ref = SessionRef(authority.profile_id, sid)
            # Read persistent state before taking the event lock; recheck the route under it.
            state = authority._handle(ref).execution_state
            lineage = _process_lineage(authority, ref, live)

            def counts():
                if authority.sessions[sid] is not live or live.detached or live.route != route:
                    return None
                _require_current_route(authority, ref, target=sid)
                agent, records = _owner_objects(authority, ref, include_fallback_evicted=True, stored=lineage)
                return {'main': {'running': 1, 'idle': 0}.get(state), 'workers': len(records),
                        'processes': _running_process_count(authority, ref, agent, records, lineage)}
            return locked_projection(authority, live, ref, counts)
    except AuthorityRefusal:
        return None


def _running_process_count(authority, ref, agent, records, lineage):
    module = sys.modules.get('terminal_backends.process_registry')
    if module is None:
        return 0  # the in-process owner has never created a registry
    registry = module.process_registry
    keys, owners = _ownership(authority, ref, agent, records, lineage)
    route = authority.sessions[ref.session_id].route
    with registry._lock:
        count = 0
        for p in registry._running.values():
            if p.exited or p.session_key not in keys:
                continue
            if p.owner_task_id not in owners and p.parent_session_id not in lineage:
                continue
            # Handoff can replace the route with a physical id, which is not profile-namespaced.
            if p.session_key != route and authority.runner.config.multiplex_profiles:
                return None
            if p.detached:
                return None  # recovered process: no liveness refresh on a read
            count += 1
        return count


def _process_lineage(authority, ref, live):
    """The session's compression lineage (``_compression_lineage``, as ``subagent.list`` reads it): a
    process names the stored id it was spawned under, so a rotating compression would otherwise hide every
    process started before it. Read without the event lock; a session popped meanwhile is not_found."""
    from gateway.session_persistence import authority_persistence
    try:
        target = physical_target(authority, ref)
    except KeyError:
        if authority.sessions.get(ref.session_id) is not live:
            raise AuthorityRefusal('not_found') from None
        raise
    return _compression_lineage(authority_persistence(authority), target)


def _ownership(authority, ref, agent, records, lineage):
    """``(routing keys, owners)`` a registry process must match to belong to this session: its
    routing key AND an owner among the session's compression *lineage*, its agent and its subagents."""
    keys, owners = {authority.sessions[ref.session_id].route, *lineage}, set(lineage)
    if agent is not None:
        owners.add(getattr(agent, 'session_id', None))
    owners.update(r.get('subagent_id') for r in records)
    owners.discard(None)
    owners.discard('')
    return keys, owners


def _owned_locked(registry, keys, owners, home):
    """Matching process objects started in the profile *home* records (a handed-over job is keyed by the
    parent's bare session id, which an API client can have used in two profiles); the caller holds
    ``registry._lock``. Read directly: ``list_sessions`` refreshes recovered processes and writes checkpoints."""
    return [p for p in (*registry._running.values(), *registry._finished.values())
            if p.session_key in keys and (p.owner_task_id or p.task_id) in owners and started_in_profile(p, home)]


def process_snapshot(authority, ref, agent, records, lineage):
    module = sys.modules.get('terminal_backends.process_registry')
    if module is None:
        return []
    registry = module.process_registry
    keys, owners = _ownership(authority, ref, agent, records, lineage)
    home = profile_record(authority.profile_id)
    # Keep ownership and output together.
    with registry._lock:
        return [{'session_id': p.id, 'command': p.command[:200],
                 'status': 'exited' if p.exited else 'running', 'exit_code': p.exit_code,
                 # The classic CLI dock's elapsed / exit-age / verdict and its 32k tail view.
                 'started_epoch': p.started_at, 'exited_at': p.exited_at or None,
                 'completion_reason': p.completion_reason if p.exited else None,
                 'output_tail': p.output_buffer[-_PROCESS_TAIL_CHARS:]} for p in _owned_locked(registry, keys, owners, home)]
