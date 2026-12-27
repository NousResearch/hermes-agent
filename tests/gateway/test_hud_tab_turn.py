"""Which admitted turns may be answered as a HUD tab switch, and what is saved for one."""
from types import SimpleNamespace

import pytest

from gateway.hud_tab_turn import _computer_use_call, hud_tab_result, hud_words_scope
from gateway.session_cli_turn import admit_cli_turn
from gateway.session_surface import admit_surface, surface_turn_scope

DESKTOP = admit_cli_turn({'clarify_batch': True})  # what Desktop really sends with every prompt
HUD, VOICE = {'surface': 'hud'}, {'surface': 'hud', 'voice_turn': True}


@pytest.fixture
def switched(monkeypatch):
    said = []

    class Switch:
        def __init__(self, command, *_a, **_k):
            said.append(command.step)

        def run(self):
            return 'On “Inbox”.'
    lease = SimpleNamespace(try_acquire_turn_lease=lambda **k: True, release_turn_lease=lambda **k: None)
    monkeypatch.setattr('agent.agent_init_session.agent_interface', lambda agent: SimpleNamespace(coordination=lease))
    monkeypatch.setattr('agent.turn_context._bind_interrupt_scope', lambda *a: None)
    monkeypatch.setattr('agent.turn_finalizer._settle_leftover_steer', lambda *a: None)
    monkeypatch.setattr('tools.computer_use.tab_switch.TabSwitch', Switch)
    monkeypatch.setattr('tools.computer_use.tab_switch.bound', lambda *a: {'pid': 1, 'window_id': 2})
    return said


def _agent(tools=('computer_use',), **fields):
    from gateway.session_surface import surface_turn_note
    agent = SimpleNamespace(session_id='s', platform='local', valid_tool_names=set(tools), enabled_toolsets=['computer_use'],
                            disabled_toolsets=None, _interrupt_requested=False, _pending_steer=None,
                            _tool_guardrails=SimpleNamespace(reset_for_turn=lambda: None),
                            _touch_activity=lambda *a: None, _persist_session=lambda messages, history: True)
    agent._gateway_turn_context_notes = surface_turn_note(agent)
    vars(agent).update(fields)
    return agent


def _turn(flags, *, agent=None, batch=(), **payload):
    row = {'payload': {'text': 'next tab', **DESKTOP, **admit_surface(flags), **payload}, 'batch_ids': batch}
    with surface_turn_scope(row['payload'].get('surface_v1')), hud_words_scope(row):
        agent = agent or _agent()
        first = hud_tab_result(agent, [], {'task_id': 's'})
        assert hud_tab_result(agent, [], {'task_id': 's'}) is None  # a follow-up inside the same admission
        return first


@pytest.mark.parametrize('flags', [HUD, VOICE])
def test_typed_and_spoken_hud_words_are_answered_alike_and_only_once(switched, flags):
    result = _turn(flags)
    assert result['api_calls'] == 0 and result['final_response'] == 'On “Inbox”.' and switched == [1]
    assert [(m['role'], m['content']) for m in result['messages']] == [('user', 'next tab'), ('assistant', 'On “Inbox”.')]


@pytest.mark.parametrize('flags, extra', [
    ({}, {}), ({'voice_turn': True}, {}), ({'surface': 'tui'}, {}), ({'surface': 'voice-live', 'voice_context': 'x'}, {}),
    ({**VOICE, 'voice_aside': {'spoken': True, 'mode': 'chained'}}, {}), ({**VOICE, 'interrupted': True}, {}),
    (HUD, {'attachments_v1': [{'path': 'a'}]}), (HUD, {'display_v1': {'reply_to': {'id': 1}}}), (HUD, {'batch': ('b',)}),
    (HUD, admit_cli_turn({'clarify_batch': True, 'api_text': 'x'})), (HUD, {'text': 'I am in the HUD, what is the next tab'})])
def test_every_other_turn_is_the_agents(switched, flags, extra):
    assert _turn(flags, **extra) is None and not switched


def test_a_turn_that_must_tell_the_model_something_else_runs_the_agent(switched):
    with surface_turn_scope(admit_surface(HUD)['surface_v1']):
        agent = _agent()
    agent._gateway_turn_context_notes += '\n\nThe model was changed.'
    assert _turn(HUD, agent=agent) is None and not switched


@pytest.fixture
def registered(monkeypatch):
    """The real tool registry with a desktop driver present, so only the user's settings decide."""
    import tools.computer_use_tool  # registers computer_use
    from tools.registry import registry
    monkeypatch.setattr(registry.get_entry('computer_use'), 'check_fn', lambda: True)


@pytest.mark.parametrize('flags', [HUD, VOICE])
@pytest.mark.parametrize('tools, enabled, disabled', [
    ((), [], None), (('terminal',), ['terminal'], None), (('terminal', 'tool_call'), ['terminal'], None),
    (('terminal', 'tool_call'), ['terminal', 'computer_use'], ['computer_use']),
    (('terminal',), ['terminal', 'computer_use'], None),  # deferred, but this agent has no tool_call to reach it
])
def test_a_window_left_from_before_computer_use_was_turned_off_is_not_used(switched, registered, monkeypatch, flags, tools, enabled, disabled):
    monkeypatch.setattr('tools.computer_use.tab_switch.bound', lambda *a: pytest.fail('looked at the old window'))
    with surface_turn_scope(admit_surface(flags)['surface_v1']):
        agent = _agent(tools, enabled_toolsets=enabled, disabled_toolsets=disabled)  # its note is this turn's own
    assert _turn(flags, agent=agent) is None and not switched


@pytest.mark.parametrize('flags', [HUD, VOICE])
def test_computer_use_behind_tool_search_still_counts(switched, registered, flags):
    with surface_turn_scope(admit_surface(flags)['surface_v1']):
        agent = _agent(('terminal', 'tool_call'), enabled_toolsets=['terminal', 'computer_use'])
    assert _turn(flags, agent=agent)['api_calls'] == 0 and switched == [1]


@pytest.fixture
def called(monkeypatch):
    """One call through the real executor, plugin manager and ``approvals.tools``; the callbacks are plain plugin functions."""
    from agent.tool_guardrails import ToolCallGuardrailController
    from hermes_cli.plugins import _delivery_manager
    manager, ran = _delivery_manager(), []
    agent = _agent(_tool_guardrails=ToolCallGuardrailController(), _current_tool=None, tool_progress_callback=None,
                   _current_turn_id='t', _session_db=None, clarify_callback=None)

    def call(hooks=None, middleware=None, rules=None):
        for kind, callback in (hooks or {}).items():
            monkeypatch.setitem(manager._hooks, kind, [callback])
        for kind, callback in (middleware or {}).items():
            monkeypatch.setitem(manager._middleware, kind, [callback])
        monkeypatch.setattr('approval.context._get_approval_config', lambda: {'tools': rules or {}})
        return _computer_use_call(agent, 's', {'action': 'click', 'app': 'Google-chrome', 'element': 3},
                                  lambda args: ran.append(args) or '{"ok": true}')
    return call, ran


def test_an_observer_plugin_does_not_stop_the_call_and_hears_it_once(called):
    call, ran = called
    heard = []
    assert call({'pre_tool_call': lambda **k: heard.append(('pre', k['tool_name'], k['args']['action'])),
                 'post_tool_call': lambda **k: heard.append(('post', k['tool_name'], k['status']))}) == '{"ok": true}'
    assert len(ran) == 1 and heard == [('pre', 'computer_use', 'click'), ('post', 'computer_use', 'ok')]


@pytest.mark.parametrize('refuse', [
    {'hooks': {'pre_tool_call': lambda **k: {'action': 'block', 'message': 'no'}}}, {'rules': {'computer_use': 'deny'}},
    {'rules': {'computer_use(app=*chrome*)': 'deny'}}, {'rules': {'computer_use': 'sometimes'}},
    {'middleware': {'tool_execution': lambda **k: '{"error": "no"}'}}])
def test_a_veto_from_a_plugin_or_rule_means_it_never_runs(called, refuse):
    call, ran = called
    assert '"error"' in call(**refuse) and not ran


def test_a_plugin_cannot_run_it_twice(called):
    call, ran = called

    def twice(next_call, args, **_):
        next_call(args)
        return next_call(args)
    try:
        call(middleware={'tool_execution': twice})
    except RuntimeError:
        pass
    assert len(ran) == 1
