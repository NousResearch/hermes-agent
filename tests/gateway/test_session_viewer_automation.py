"""``session.automation``: the classic CLI's /goal, /subgoal, /loop, /heartbeat managers run by the owner.

Real authority + SQLite: every mutation lands in the owner's ``state_meta`` row for the session's physical
target, the goal judge runs here (patched), a manager refusal comes back as main's exception text, and a
session driven this way is skipped by the gateway's own post-turn goal hook (never judged twice).
"""
import json
from types import SimpleNamespace

import pytest
import pytest_asyncio


@pytest_asyncio.fixture
async def owner(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session
    from hermes_cli.goals import manager as goals
    from persistence_assembly import open_persistence

    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path / 'fixture'), instance_id='owner')
    owner_store = open_persistence(authority.persistence.scope)
    monkeypatch.setattr(goals, '_get_session_db', lambda: owner_store)  # the owner's own store
    viewer = AuthorityConnection(authority, object(), {'user_id': 'human', 'profile_id': str(tmp_path / 'fixture')})
    ref = create_local_session(authority, viewer.actor, {'request_id': 'r', 'source': 'cli',
                                                         'cwd': str(tmp_path), 'model': 'm', 'toolsets': []})
    target = authority.persistence.bindings.receipt(ref.session_id).current_target

    async def call(kind, name, *args, **kwargs):
        reply = await viewer.dispatch({'id': 1, 'method': 'session.automation', 'params': {
            'session_id': ref.session_id, 'kind': kind, 'call': name, 'args': list(args), 'kwargs': kwargs}})
        return reply.get('result', reply.get('error'))
    try:
        yield SimpleNamespace(call=call, db=authority.persistence, target=target, authority=authority, ref=ref, viewer=viewer)
    finally:
        owner_store.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_goal_mutations_land_in_the_owners_row(owner):
    reply = await owner.call('goal', 'set', 'ship it', max_turns=5)
    state = json.loads(reply['state'])
    assert (state['goal'], state['status'], state['max_turns']) == ('ship it', 'active', 5)
    assert json.loads(owner.db.state_meta.get('goal:' + owner.target))['goal'] == 'ship it'
    reply = await owner.call('goal', 'add_subgoal', 'and test it')
    assert reply['value'] == 'and test it'
    assert json.loads(owner.db.state_meta.get('goal:' + owner.target))['subgoals'] == ['and test it']
    reply = await owner.call('goal', 'remove_subgoal', 9)
    assert reply['error'] == {'type': 'IndexError', 'message': 'index out of range (1..1)'}
    await owner.call('goal', 'pause', reason='user-paused')
    assert json.loads(owner.db.state_meta.get('goal:' + owner.target))['status'] == 'paused'
    await owner.call('goal', 'clear')
    assert json.loads(owner.db.state_meta.get('goal:' + owner.target))['status'] == 'cleared'


@pytest.mark.asyncio
async def test_the_goal_judge_runs_on_the_owner(owner, monkeypatch):
    from hermes_cli.goals import manager as goals
    seen = []

    def judge(goal, response, **kw):
        seen.append((goal, response))
        return 'continue', 'only the outline exists', False, None, False
    monkeypatch.setattr(goals, 'judge_goal', judge)
    await owner.call('goal', 'set', 'write the report')
    reply = await owner.call('goal', 'evaluate_after_turn', 'drafted the outline')
    decision = reply['value']
    assert seen == [('write the report', 'drafted the outline')]
    assert decision['should_continue'] is True
    assert decision['message'] == '↻ Continuing toward goal (1/250): only the outline exists'
    assert decision['continuation_prompt'].startswith('[Continuing toward your standing goal]')
    assert json.loads(owner.db.state_meta.get('goal:' + owner.target))['turns_used'] == 1

    from gateway.session_viewer_automation import viewer_driven
    assert not viewer_driven(owner.authority, owner.ref.session_id), 'no subscription: the gateway hooks run'
    owner.viewer.subscriptions[owner.ref.session_id] = 'sub-1'
    assert viewer_driven(owner.authority, owner.ref.session_id), 'the attached CLI judges; the gateway hook skips'


@pytest.mark.asyncio
async def test_loop_and_heartbeat_ticks_are_claimed_on_the_owner(owner):
    await owner.call('loop', 'set', 'check the queue', interval_seconds=60, times=1)
    wake = (await owner.call('loop', 'fire_tick'))['value']
    assert wake.startswith('[/loop wakeup #1')
    reply = await owner.call('loop', 'complete_tick', 'nothing new')
    assert reply['value']['message'] == '✓ Loop finished — ran 1/1 times.'
    assert json.loads(owner.db.state_meta.get('loop:' + owner.target))['status'] == 'done'
    reply = await owner.call('heartbeat', 'set', 'pulse', 60)
    assert json.loads(reply['state'])['interval_seconds'] == 60
    assert (await owner.call('heartbeat', 'clear'))['value'] is True
    assert json.loads(owner.db.state_meta.get('heartbeat:' + owner.target))['status'] == 'cleared'


@pytest.mark.asyncio
async def test_unknown_calls_are_refused(owner):
    assert (await owner.call('goal', '_save'))['message'] == 'invalid_params'
    assert (await owner.call('cron', 'state'))['message'] == 'invalid_params'


@pytest.mark.asyncio
async def test_cli_driven_loop_changes_repaint_the_other_viewers(owner):
    """A classic-CLI viewer drives its /loop through this verb; an Ink or Desktop viewer of the same
    session paints the loop bar from ``session.control.update``, so every mutation publishes it (reads don't)."""
    updates = []
    owner.authority.sessions[owner.ref.session_id].event_stream.observers.add(
        lambda frame: frame['params']['type'] == 'session.control.update' and updates.append(frame['params']['payload']))
    await owner.call('loop', 'set', 'check the queue', interval_seconds=60)
    await owner.call('loop', 'fire_tick')
    assert [u['control']['loop']['awaiting_response'] for u in updates] == [False, True]
    await owner.call('loop', 'state')
    await owner.call('loop', 'goal_blocks_tick')
    assert len(updates) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize('kind, call', [('goal', 'is_waiting'), ('loop', 'goal_blocks_tick')])
async def test_a_read_that_clears_a_goal_barrier_repaints_the_other_viewers(owner, kind, call):
    """``is_waiting`` / ``goal_blocks_tick`` drop a satisfied barrier (the goal resumes, the loop defers to
    it): that write must reach the other viewers even though an unchanged poll stays quiet."""
    import asyncio
    import sys
    child = await asyncio.create_subprocess_exec(sys.executable, '-c', 'import sys; sys.stdin.read()',
                                                 stdin=asyncio.subprocess.PIPE)
    try:
        await owner.call('goal', 'set', 'wait for the child')
        await owner.call('goal', 'wait_on', child.pid)
        await owner.call('loop', 'set', 'check the queue', interval_seconds=60)
        updates = []
        owner.authority.sessions[owner.ref.session_id].event_stream.observers.add(
            lambda frame: frame['params']['type'] == 'session.control.update'
            and updates.append(frame['params']['payload']))
        await owner.call(kind, call)
        assert updates == []  # barrier still holds: nothing changed, nothing published
    finally:
        child.stdin.close()
        await asyncio.wait_for(child.wait(), 10)
    await owner.call(kind, call)
    assert len(updates) == 1 and 'wait_barrier' not in updates[0]['control']['goal']
    assert updates[0]['control']['loop']['deferred_by_goal'] is True


@pytest.mark.asyncio
async def test_a_tool_that_moves_the_goal_mid_turn_repaints_the_viewers_once(owner):
    """A plugin tool writes goal criteria mid-turn: the turn's tool-completion callback republishes the new
    snapshot once, and a tool that changed nothing publishes nothing."""
    import asyncio
    from gateway.config import Platform
    from hermes_cli.goals import GoalManager
    from tests.gateway.test_local_viewer_events_turn import _turn
    await owner.call('goal', 'set', 'ship it')
    updates = []
    owner.authority.sessions[owner.ref.session_id].event_stream.observers.add(
        lambda frame: frame['params']['type'] == 'session.control.update' and updates.append(frame['params']['payload']))
    turn = _turn(Platform.LOCAL, [])
    turn._approval_owner = (owner.authority, owner.ref.session_id, 1)
    scheduled = []
    turn._schedule = lambda coro, _message: scheduled.append(asyncio.ensure_future(coro))

    async def tool_completes(write=None):
        if write:
            GoalManager(session_id=owner.target).add_subgoal(write)  # the plugin tool's own write
        turn.combined_tool_complete_callback('call', 'probe', {}, 'ok')
        await asyncio.gather(*scheduled)  # the republish reads its snapshot in a worker thread
        scheduled.clear()
    await tool_completes()
    assert updates == []
    await tool_completes('tests pass')
    await tool_completes()
    assert [u['control']['goal']['subgoals'] for u in updates] == [['tests pass']]


@pytest.mark.asyncio
@pytest.mark.parametrize('driver', ['viewer', 'gateway_hook'])
async def test_gates_run_in_the_backend_the_session_was_created_with(owner, monkeypatch, driver):
    """The session froze a Docker backend mounting its folder; the gateway process itself is local. Both
    post-turn drivers run the gate in that session's sandbox, also when no turn bound this session id yet."""
    from dataclasses import replace
    from gateway.run import GatewayRunner
    from hermes_cli.goals import manager as goals
    from tools import terminal_tool

    built, ran = [], []

    class Sandbox:
        env_type = 'docker'

        def __init__(self, host_cwd):
            self.host_cwd, self.host_cwd_mount, self.cwd = host_cwd, '/workspace', '/workspace'

        def execute(self, command, cwd='', **_):
            ran.append(cwd)
            return {'output': '', 'returncode': 0}

        def cleanup(self):
            pass

    def create(config, env_type, *, task_id, host_cwd, **_):
        built.append((env_type, task_id, host_cwd))
        return Sandbox(host_cwd)
    monkeypatch.setenv('TERMINAL_ENV', 'local')
    monkeypatch.setattr(terminal_tool, '_create_configured_env', create)
    monkeypatch.setattr(terminal_tool, '_start_cleanup_thread', lambda: None)
    monkeypatch.setattr(terminal_tool, '_active_environments', {})
    monkeypatch.setattr(goals, 'judge_goal', lambda *a, **k: ('done', 'ok', False, None, False))

    live = owner.authority.sessions[owner.ref.session_id]
    policies = owner.authority.runner._adapter_for_source(live.source).policies
    policy = policies[live.source.chat_id]
    terminal = {**json.loads(policy.terminal_json), 'TERMINAL_ENV': 'docker',
                'TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE': 'true', 'TERMINAL_CWD': policy.cwd}
    policies[live.source.chat_id] = replace(policy, terminal_json=json.dumps(terminal))
    await owner.call('goal', 'set', 'ship it')
    await owner.call('goal', 'add_gate', 'touch ran-on-host')

    if driver == 'viewer':
        assert (await owner.call('goal', 'evaluate_after_turn', 'finished'))['value']['verdict'] == 'done'
    else:
        runner = object.__new__(GatewayRunner)
        runner.__dict__.update(vars(owner.authority.runner))
        entry = SimpleNamespace(session_id=owner.target, session_key=live.route)
        await runner._post_turn_goal_continuation(session_entry=entry, source=live.source, final_response='finished')
    assert json.loads(owner.db.state_meta.get('goal:' + owner.target))['status'] == 'done'
    assert ran == ['/workspace']
    [(backend, key, mounted)] = built
    assert (backend, mounted) == ('docker', policy.cwd)
    assert ':ws:' in key, "the session's own workspace container, not the profile's shared one"


def _docker(monkeypatch, *, persistent='true'):
    """Docker stand-ins for ``terminal_tool``; returns the ``(key, host_cwd, docker_env)`` of each one created."""
    from hermes_cli.goals import manager as goals
    from tools import terminal_tool
    built = []

    def create(config, env_type, *, task_id, host_cwd, **_):
        built.append((task_id, host_cwd, config['docker_env']))
        return SimpleNamespace(env_type='docker', cwd='/workspace', host_cwd=host_cwd,
                               host_cwd_mount='/workspace' if host_cwd else None,
                               execute=lambda *a, **k: {'output': '', 'returncode': 0}, cleanup=lambda: None)
    monkeypatch.setattr(terminal_tool, '_create_configured_env', create)
    monkeypatch.setattr(terminal_tool, '_start_cleanup_thread', lambda: None)
    monkeypatch.setattr(terminal_tool, '_active_environments', {})
    monkeypatch.setattr(terminal_tool, '_task_env_overrides', {})
    monkeypatch.setattr(goals, 'judge_goal', lambda *a, **k: ('done', 'ok', False, None, False))
    return built


def _freeze_docker_policy(owner, **changes):
    """The session was created with Docker mounting its folder, whatever this process is set to."""
    from dataclasses import replace
    live = owner.authority.sessions[owner.ref.session_id]
    policies = owner.authority.runner._adapter_for_source(live.source).policies
    policy = policies[live.source.chat_id]
    terminal = {**json.loads(policy.terminal_json), 'TERMINAL_ENV': 'docker', 'TERMINAL_CWD': policy.cwd,
                'TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE': 'true', **changes.pop('terminal', {})}
    policies[live.source.chat_id] = replace(policy, terminal_json=json.dumps(terminal), **changes)
    return live


@pytest.mark.asyncio
async def test_a_sandbox_a_gate_starts_has_the_sessions_private_settings(owner, monkeypatch):
    """``docker_env`` is stored outside the policy; a turn restores it, so a gate that starts the sandbox does too."""
    built = _docker(monkeypatch)
    _freeze_docker_policy(owner, config_secret_ref='held')
    owner.authority._local_config_secrets = {'held': {(None, 'TERMINAL_DOCKER_ENV'): '{"APP_MODE": "ci"}'}}
    await owner.call('goal', 'set', 'ship it')
    await owner.call('goal', 'add_gate', 'true')
    assert (await owner.call('goal', 'evaluate_after_turn', 'finished'))['value']['verdict'] == 'done'
    assert [env for _, _, env in built] == [{'APP_MODE': 'ci'}]

    # Where the turn itself is refused, the check pauses with the reason, and other goal calls still work.
    built.clear()
    owner.authority._local_config_secrets = {}
    await owner.call('goal', 'set', 'ship it again')
    await owner.call('goal', 'add_gate', 'true')
    from tools import terminal_tool
    terminal_tool._active_environments.clear()
    value = (await owner.call('goal', 'evaluate_after_turn', 'finished'))['value']
    assert value['status'] == 'paused' and 'launch_credentials_unavailable' in value['message']
    assert 'error' not in await owner.call('goal', 'clear')
    assert built == []


@pytest.mark.asyncio
async def test_goal_command_can_freeze_before_the_first_docker_turn(owner, monkeypatch, tmp_path):
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from hermes_cli.goals import GoalManager
    _docker(monkeypatch)
    live = _freeze_docker_policy(owner, terminal={'TERMINAL_CONTAINER_PERSISTENT': 'false'})
    (tmp_path / 'check.sh').write_text('true\n', encoding='utf-8')
    await owner.call('goal', 'set', 'ship it')
    from tools import terminal_tool
    terminal_tool._task_env_overrides.clear()  # no turn and no viewer call bound this session's folder yet
    runner = object.__new__(GatewayRunner)
    runner.__dict__.update(vars(owner.authority.runner))

    async def manager(event):
        return GoalManager(session_id=owner.target), None
    runner._get_goal_manager_for_event = manager
    reply = await runner._handle_goal_command(
        MessageEvent(text='/goal gate add --freeze check.sh sh check.sh', source=live.source))
    assert 'Frozen: check.sh' in reply


def _restart_without_private_settings(monkeypatch, owner):
    """A restarted gateway that cannot restore ``docker_env``: no session folder is registered yet."""
    from tools import terminal_tool
    built = _docker(monkeypatch)
    live = _freeze_docker_policy(owner, config_secret_ref='held')
    owner.authority._local_config_secrets = {}
    terminal_tool._task_env_overrides.clear()
    return built, live


@pytest.mark.asyncio
@pytest.mark.parametrize('command, state', [
    ('/goal status', 'active'), ('/goal pause', 'paused'), ('/goal clear', 'cleared'), ('/goal gate list', 'active'),
    ('/goal gate remove 1', 'active'), ('/goal gate add --freeze check.sh sh check.sh', 'active')])
async def test_goal_commands_work_when_private_settings_are_lost_in_a_restart(owner, monkeypatch, tmp_path,
                                                                              command, state):
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from hermes_cli.goals import GoalManager
    (tmp_path / 'check.sh').write_text('true\n', encoding='utf-8')
    mgr = GoalManager(session_id=owner.target)
    mgr.set('ship it')
    mgr.add_gate('true')
    built, live = _restart_without_private_settings(monkeypatch, owner)
    runner = object.__new__(GatewayRunner)
    runner.__dict__.update(vars(owner.authority.runner))

    async def manager(event):
        return mgr, None
    runner._get_goal_manager_for_event = manager
    reply = await runner._handle_goal_command(MessageEvent(text=command, source=live.source))
    assert reply and ('Frozen: check.sh' in reply) is ('--freeze' in command)
    assert json.loads(owner.db.state_meta.get('goal:' + owner.target))['status'] == state
    assert built == []


@pytest.mark.asyncio
@pytest.mark.parametrize('gated', [False, True])
async def test_only_a_gate_needs_private_settings_lost_in_a_restart(owner, monkeypatch, tmp_path, gated):
    from hermes_cli.goals import GoalManager
    mgr = GoalManager(session_id=owner.target)
    mgr.set('ship it')
    if gated:
        mgr.add_gate(f'touch {tmp_path}/ran-on-the-host')
    built, _live = _restart_without_private_settings(monkeypatch, owner)
    value = (await owner.call('goal', 'evaluate_after_turn', 'finished'))['value']
    if gated:
        assert value['status'] == 'paused' and 'launch_credentials_unavailable' in value['message']
    else:
        assert value['verdict'] == 'done'
    assert built == [] and not (tmp_path / 'ran-on-the-host').exists()


@pytest.mark.asyncio
async def test_viewer_can_freeze_when_private_settings_are_lost_in_a_restart(owner, monkeypatch, tmp_path):
    (tmp_path / 'check.sh').write_text('true\n', encoding='utf-8')
    await owner.call('goal', 'set', 'ship it')
    _restart_without_private_settings(monkeypatch, owner)
    reply = await owner.call('goal', 'command', 'gate add --freeze check.sh sh check.sh')
    assert 'error' not in reply and list(json.loads(reply['state'])['gates'][0]['frozen']) == ['check.sh']


@pytest.mark.asyncio
@pytest.mark.parametrize('lost', [False, True])
async def test_the_post_turn_check_starts_a_sandbox_only_with_its_private_settings(owner, monkeypatch, lost):
    from gateway.run import GatewayRunner
    from hermes_cli.goals import GoalManager
    built, live = _restart_without_private_settings(monkeypatch, owner)
    if not lost:
        owner.authority._local_config_secrets = {'held': {(None, 'TERMINAL_DOCKER_ENV'): '{"APP_MODE": "ci"}'}}
    runner = object.__new__(GatewayRunner)
    runner.__dict__.update(vars(owner.authority.runner))

    async def quiet(*_a, **_k):
        return None
    runner._defer_goal_status_notice_after_delivery = quiet
    mgr = GoalManager(session_id=owner.target)
    mgr.set('ship it')
    mgr.add_gate('true')
    await runner._post_turn_goal_continuation(
        session_entry=SimpleNamespace(session_id=owner.target, session_key=live.route), source=live.source,
        final_response='finished')
    assert json.loads(owner.db.state_meta.get('goal:' + owner.target))['status'] == ('paused' if lost else 'done')
    assert [env for _, _, env in built] == ([] if lost else [{'APP_MODE': 'ci'}])


@pytest.mark.asyncio
@pytest.mark.parametrize('profile', [None, 'work'])
async def test_gate_uses_the_persistent_container_of_the_sessions_profile(owner, monkeypatch, profile):
    from gateway.config import Platform
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource
    from gateway.session_context import clear_session_vars
    from hermes_cli.goals import GoalManager
    from tools import terminal_tool
    built = _docker(monkeypatch)
    monkeypatch.setenv('TERMINAL_ENV', 'docker')
    monkeypatch.setattr(terminal_tool, '_terminal_config_bridge_attempted', True)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id='1', user_id='u', chat_type='dm', profile=profile)
    runner = object.__new__(GatewayRunner)
    runner.__dict__.update(vars(owner.authority.runner))
    route = runner._session_key_for_source(source)
    context = SimpleNamespace(source=source, session_key=route, session_id='s1', actor_user_id=None,
                              actor_user_name=None, turn_event=None)
    tokens = runner._set_session_env(context)
    turn_key = terminal_tool._resolve_container_task_id('s1')
    clear_session_vars(tokens)

    async def quiet(*_a, **_k):
        return None
    runner._defer_goal_status_notice_after_delivery = quiet
    mgr = GoalManager(session_id='s1')
    mgr.set('ship it')
    mgr.add_gate('true')
    await runner._post_turn_goal_continuation(session_entry=SimpleNamespace(session_id='s1', session_key=route),
                                              source=source, final_response='finished')
    assert [key for key, _, _ in built] == [turn_key]
    assert (turn_key == 'profile:work') is (profile == 'work')

    from gateway.session_commands import goal_workspace
    from gateway.session_context import get_session_env, scoped_session_key
    with scoped_session_key('caller', profile='caller'):
        with goal_workspace(runner, source, 's1'):
            assert get_session_env('HERMES_SESSION_PROFILE') == (profile or '')
        assert get_session_env('HERMES_SESSION_PROFILE') == 'caller'
