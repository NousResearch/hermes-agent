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


def _agent(**fields):
    from gateway.session_surface import surface_turn_note
    agent = SimpleNamespace(session_id='s', platform='local', valid_tool_names=set(), _interrupt_requested=False, _pending_steer=None,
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
