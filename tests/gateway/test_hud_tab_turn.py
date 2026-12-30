"""Which admitted turns may be answered as a HUD tab switch, and what is saved for one."""
import threading
import time
from types import SimpleNamespace

import pytest

from gateway.hud_tab_turn import _computer_use_call, hud_tab_result, hud_words_scope
from gateway.session_cli_turn import admit_cli_turn
from gateway.session_surface import admit_surface, surface_turn_scope
from tests.waiting import wait_until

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
    lease = SimpleNamespace(try_acquire_turn_lease=lambda **k: True, release_turn_lease=lambda **k: None,
                            turn_lease_expires_at=lambda **k: None)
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
                            _liveness_activity_lock=threading.Lock, _reset_activity_labels_after_turn=lambda: None,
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


def test_a_tab_switch_is_not_refused_for_an_earlier_request_without_tools(switched, monkeypatch):
    from agent.tool_guardrails import ToolCallGuardrailController

    class Switch:
        def __init__(self, *_a, call, **_k):
            self.call = call

        def run(self):
            return self.call({'action': 'click'}, lambda args: 'clicked')
    monkeypatch.setattr('tools.computer_use.tab_switch.TabSwitch', Switch)
    monkeypatch.setattr('approval.context._get_approval_config', dict)
    with surface_turn_scope(admit_surface(HUD)['surface_v1']):
        agent = _agent(_tool_guardrails=ToolCallGuardrailController(), _current_tool=None, tool_progress_callback=None,
                       _session_db=None, clarify_callback=None)
    agent._turn_tools_disabled = True  # the reused agent's last turn was an API request with tool_choice: none
    assert _turn(HUD, agent=agent)['final_response'] == 'clicked'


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


@pytest.fixture
def held(switched, monkeypatch, tmp_path):
    """A turn whose approval card stays open while *during(halted, coordination, holder)* runs, on a real store."""
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session
    store = open_persistence(profile_scope(home=tmp_path))
    seed_session(store, 's', 'test')
    monkeypatch.setattr('agent.agent_init_session.agent_interface', lambda agent: store)

    def turn(ttl, interval, during):
        monkeypatch.setattr('agent.turn_facade_lease.LEASE_TTL_SECONDS', ttl)
        monkeypatch.setattr('agent.turn_facade_lease._REFRESH_EXPIRY_MARGIN_S', 0.1)
        with surface_turn_scope(admit_surface(HUD)['surface_v1']):
            agent = _agent(_session_turn_lease_refresh_interval=interval, _session_db=None, _interrupt_message=None,
                           _execution_thread_id=None)

        def interrupt(message, **_):
            agent._interrupt_requested, agent._interrupt_message = True, message
        agent.interrupt = interrupt

        class Card:
            def __init__(self, *_a, halted, **_k):
                self.halted = halted

            def run(self):
                during(self.halted, store.coordination, agent._active_session_turn_lease_holder)
                return 'Stopped.' if self.halted() else 'Clicked.'
        monkeypatch.setattr('tools.computer_use.tab_switch.TabSwitch', Card)
        return _turn(HUD, agent=agent), agent, store.coordination
    return turn


def test_a_card_open_for_longer_than_the_lease_keeps_the_chat(held):
    taken = []

    def during(halted, coordination, holder):
        first = coordination.turn_lease_expires_at(session_id='s', holder=holder)
        wait_until(lambda: time.time() > first + 0.1, timeout=15)
        taken.append(coordination.try_acquire_turn_lease(session_id='s', holder='other'))
    result, _, coordination = held(3.0, 0.2, during)
    assert taken == [False] and result['final_response'] == 'Clicked.' and not result['interrupted']
    assert coordination.try_acquire_turn_lease(session_id='s', holder='other')  # and lets go of it afterwards


def test_a_chat_another_process_took_over_gets_no_click(held):
    def during(halted, coordination, holder):
        assert not halted()
        coordination.refresh_turn_lease(session_id='s', holder=holder, ttl_seconds=0.1)
        wait_until(lambda: coordination.try_acquire_turn_lease(session_id='s', holder='other'), timeout=1.5)
        wait_until(halted, timeout=15)
    result, agent, coordination = held(60.0, 2.0, during)  # the first renewal comes after the takeover
    assert result['final_response'] == 'Stopped.' and result['interrupted'] and not agent._interrupt_requested
    assert coordination.turn_lease_expires_at(session_id='s', holder='other')  # the new owner's row is left alone


def test_a_lease_that_ran_out_before_any_renewal_counts_as_lost(held):
    """The computer slept with the card open: the answer can arrive before the next renewal notices."""
    result, *_ = held(0.3, 60.0, lambda halted, *_: wait_until(halted, timeout=5))
    assert result['final_response'] == 'Stopped.' and result['interrupted']
