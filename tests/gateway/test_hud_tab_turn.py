"""Which admitted turns may be answered as a HUD tab switch, and what is saved for one."""
from types import SimpleNamespace

import pytest

from gateway.hud_tab_turn import hud_tab_result, hud_words_scope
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
    monkeypatch.setattr('tools.computer_use.tab_switch.bound', lambda *a: True)
    return said


def _agent(tools=('computer_use',), **fields):
    from gateway.session_surface import surface_turn_note
    agent = SimpleNamespace(session_id='s', platform='local', valid_tool_names=set(tools), enabled_toolsets=['computer_use'],
                            disabled_toolsets=None, _interrupt_requested=False, _pending_steer=None,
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


@pytest.mark.parametrize('rules, answered', [
    ({'computer_use': 'deny'}, False), ({'computer_*': 'ask'}, False), ({'computer_use(app=*chrome*)': 'deny'}, False),
    ({'computer_use': 'sometimes'}, False), ('deny', False), ({'computer_use': 'allow', 'terminal': 'deny'}, True)])
def test_a_per_tool_rule_is_left_to_the_agents_own_check(switched, monkeypatch, rules, answered):
    monkeypatch.setattr('approval.context._get_approval_config', lambda: {'tools': rules})
    assert bool(_turn(HUD)) is answered and bool(switched) is answered


@pytest.mark.parametrize('kind, name', [('has_hook', 'pre_tool_call'), ('has_middleware', 'tool_request'), ('has_middleware', 'tool_execution')])
def test_a_plugin_that_can_veto_tools_is_asked_through_the_agent(switched, monkeypatch, kind, name):
    monkeypatch.setattr(f'hermes_cli.plugins.{kind}', lambda asked: asked == name)
    assert _turn(HUD) is None and not switched
