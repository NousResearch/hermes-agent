"""What decides ``agent.adaptive_reasoning`` for an owner-run turn: the session's policy (its config and
whether it chose its level), the turn's own level (one-turn pick, API request), and a Kanban attempt.
The daemon-level behaviour is in ``test_adaptive_reasoning_local_turn.py``."""
import json
from types import SimpleNamespace

from gateway.run_turn_runner import TurnRunner

ADAPTIVE = {'enabled': True, 'max_effort': 'high'}


def _policy(tmp_path, config=None, **params):
    from gateway.session_policy import build_policy
    return build_policy({'cwd': str(tmp_path), 'source': 'gui', **params}, config or {})


def test_reasoning_chosen_tracks_the_launch_level_a_session_pick_and_a_reset(tmp_path):
    from dataclasses import replace

    from gateway.session_policy import pin_reasoning_effort, unpin_reasoning
    inherited = _policy(tmp_path, {'agent': {'reasoning_effort': 'medium'}})
    assert inherited.reasoning_chosen() is False
    assert _policy(tmp_path, reasoning='low').reasoning_chosen() is True
    # A client sends a create-time level only for a pick, so one that equals the default is a choice too.
    assert _policy(tmp_path, {'agent': {'reasoning_effort': 'medium'}}, reasoning='medium').reasoning_chosen() is True
    config = inherited.config()
    pin_reasoning_effort(config, 'low', session=True)  # a committed session /reasoning low
    picked = replace(inherited, config_json=json.dumps(config))
    assert picked.reasoning_chosen() is True
    unpin_reasoning(config, {'agent': {'reasoning_effort': 'medium'}})  # /reasoning reset
    assert replace(inherited, config_json=json.dumps(config)).reasoning_chosen() is False
    # A reset also gives back a create-time level.
    launched = _policy(tmp_path, reasoning='low')
    config = launched.config()
    unpin_reasoning(config, {})
    assert replace(launched, config_json=json.dumps(config)).reasoning_chosen() is False


def test_following_session_reads_the_profiles_current_adaptive_policy(tmp_path, monkeypatch):
    """A Bot Chat (``follow_profile_config``) re-reads ``agent.*`` from its profile every turn: turning
    ``adaptive_reasoning`` on or off in config.yaml reaches its next turn, like ``reasoning_effort``."""
    from gateway import session_policy
    policy = _policy(tmp_path, {'agent': {'reasoning_effort': 'medium', 'adaptive_reasoning': ADAPTIVE}},
                     follow_profile_config=True)
    live = {'agent': {'reasoning_effort': 'medium'}}
    monkeypatch.setattr(session_policy, '_read_profile_config', lambda authority: live)
    authority = SimpleNamespace()
    assert 'adaptive_reasoning' not in policy.config(authority, secrets=False)['agent']
    live['agent']['adaptive_reasoning'] = {'enabled': True, 'max_effort': 'xhigh'}
    assert policy.config(authority, secrets=False)['agent']['adaptive_reasoning'] == {
        'enabled': True, 'max_effort': 'xhigh'}
    # A frozen session keeps its creation snapshot.
    frozen = _policy(tmp_path, {'agent': {'reasoning_effort': 'medium', 'adaptive_reasoning': ADAPTIVE}})
    assert frozen.config(authority, secrets=False)['agent']['adaptive_reasoning'] == ADAPTIVE


def _wire(user_config, runner_extra=None, agent=None, **kwargs):
    agent = SimpleNamespace() if agent is None else agent
    ctx = SimpleNamespace(
        progress_callback=None, native_tool_start_callback=None, voice_ack_callback=None, _voice_ack_guild=[None],
        voice_turn=False, _native_slack_task_cards=False, native_tool_complete_callback=None, _step_callback_sync=None,
        _hooks_ref=SimpleNamespace(loaded_hooks=[]), _status_callback_sync=None, _event_callback_sync=None,
        _status_adapter=None, session_key='route', user_config=user_config,
        source=SimpleNamespace(platform='local'), mute_notification_reply=False, _thinking_enabled=False,
        agent_holder=[None], tools_holder=[None], process_task_id=None, process_baseline=None, process_home='',
        run_generation=0)
    holder = SimpleNamespace(
        _ctx=ctx, _approval_owner=None,
        _runner=SimpleNamespace(_service_tier=None, _consume_pending_turn_sidecar_notes=lambda key: [],
                                _reply_will_be_spoken=lambda source, message_type: False, **(runner_extra or {})),
        _make_bg_review_callbacks=lambda: (lambda message: None, lambda: None),
        _merge_turn_request_overrides=TurnRunner._merge_turn_request_overrides,
        _clarify_callback_sync=lambda *a, **k: None, _notice_callback_sync=lambda *a, **k: None,
        _attach_session_title_callback=lambda agent, ctx: None)
    TurnRunner._wire_turn_agent_callbacks(holder, agent, {}, {'enabled': True, 'effort': 'medium'},
                                          None, None, False, **kwargs)
    return agent


def test_turn_wiring_arms_the_policy_and_an_explicit_turn_level_wins():
    config = {'agent': {'adaptive_reasoning': ADAPTIVE}}
    agent = _wire(config)  # a runner without the messaging override detector (local owner stubs)
    assert agent.adaptive_reasoning == ADAPTIVE and agent.reasoning_user_override is False
    assert _wire(config, reasoning_explicit=True).reasoning_user_override is True
    typed = _wire(config, {'_session_reasoning_override_active': lambda key: key == 'route'})
    assert typed.reasoning_user_override is True
    assert _wire({}).adaptive_reasoning is None


def test_a_turn_closed_mid_build_leaves_the_next_turn_its_own_adaptive_policy():
    """A turn closed while its agent builds never caches or wires that agent (gateway/session_execution.py),
    so an abandoned API turn's explicit level cannot reach the next turn: that turn arms its own policy on its
    own agent, and the closed turn never publishes an agent whose adaptive turn could start."""
    import threading

    from agent.adaptive_reasoning import init_adaptive_reasoning_state
    from gateway.run_turn_followup_ack import _cancel_abandoned_tasks
    from gateway.turn_context import TurnAbandoned, TurnContext
    from tests.gateway.test_agent_cache import _make_runner
    runner = _make_runner()
    runner._idle_compact_after_for_source = lambda *_: 0
    runner._release_evicted_agent_soft = lambda *_: None
    config, route = {'agent': {'adaptive_reasoning': ADAPTIVE}}, {'model': 'm', 'runtime': {}}

    def turn(generation):
        return TurnRunner(runner, TurnContext(session_key='route', session_id='s1', run_generation=generation,
                                              user_config=config, enabled_toolsets=[]))

    first, building, release, outcome = turn(1), threading.Event(), threading.Event(), {}
    late = SimpleNamespace(name='late')
    init_adaptive_reasoning_state(late, ADAPTIVE)
    late.reasoning_user_override = True  # the closed turn was an API request: its level is explicit

    def slow_build(*_):
        building.set()
        assert release.wait(5)
        return late

    def work():
        try:
            first._resolve_turn_agent(route, 'telegram', '', 10, None, {})
        except TurnAbandoned:
            outcome['abandoned'] = True

    first._build_fresh_agent = slow_build
    worker = threading.Thread(target=work)
    worker.start()
    assert building.wait(5)
    loop = SimpleNamespace(call_soon_threadsafe=lambda fn: fn())
    _cancel_abandoned_tasks(SimpleNamespace(get_loop=lambda: loop), [], first._ctx, runner)

    second = turn(2)
    second._build_fresh_agent = lambda *_: SimpleNamespace(name='second')
    agent, reused = second._resolve_turn_agent(route, 'telegram', '', 10, None, {})
    _wire(config, agent=agent)
    release.set()
    worker.join(5)
    assert outcome == {'abandoned': True} and first._ctx.agent_holder[0] is None
    assert not reused and runner._agent_cache['route'][0] is agent
    assert agent.adaptive_reasoning == ADAPTIVE and agent.reasoning_user_override is False


def test_managed_worker_arms_the_policy_except_for_a_kanban_attempt(tmp_path):
    from dataclasses import replace

    from gateway.session_worker_construct import arm_adaptive_reasoning
    config = {'agent': {'reasoning_effort': 'medium', 'adaptive_reasoning': ADAPTIVE}}
    agent = SimpleNamespace()
    arm_adaptive_reasoning(agent, _policy(tmp_path, config))
    assert agent.adaptive_reasoning == ADAPTIVE and agent.reasoning_user_override is False
    arm_adaptive_reasoning(agent, _policy(tmp_path, config, reasoning='low'))
    assert agent.reasoning_user_override is True
    arm_adaptive_reasoning(agent, replace(_policy(tmp_path, config), kanban_json=json.dumps({'task_id': 't'})))
    assert agent.adaptive_reasoning is None
