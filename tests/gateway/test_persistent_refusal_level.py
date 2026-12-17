"""After a refused Persistent turn the chat's stored level becomes its ordinary effort (never the config file)."""
from types import SimpleNamespace

import pytest

from gateway import session_setting_commands as ssc

REFUSED = {'failed': True, 'failure_reason': 'persistent_rejected'}
SOURCE = SimpleNamespace(chat_id='s1')
PERSISTENT = {'enabled': True, 'effort': 'persistent'}  # the chat's own level when the turn started
PROVIDER_TEXT = 'HTTP 400: level "disabled" not supported, valid levels: low, medium, high, xhigh, max'


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv('HOME', str(tmp_path))  # fake HOME: no real profile is read or written


class _Runner:
    def __init__(self):
        self.overrides, self.evicted = [], []

    def _set_session_reasoning_override(self, session_key, config):
        self.overrides.append((session_key, config))

    def _evict_cached_agent(self, session_key):
        self.evicted.append(session_key)


def _local(monkeypatch, profile, pending=None):
    import gateway.session_persistence as persistence
    import gateway.session_policy as policy
    live = SimpleNamespace(pending_reasoning=pending)
    monkeypatch.setattr(ssc, 'local_authority_live', lambda runner, source: ('authority', live))
    monkeypatch.setattr(policy, 'profile_config', lambda authority: profile)
    store = SimpleNamespace(bindings=SimpleNamespace(receipt=lambda sid: SimpleNamespace(principal_id='owner:' + sid)))
    monkeypatch.setattr(persistence, 'authority_persistence', lambda authority: store)
    return live


def _messaging(monkeypatch, profile):
    import gateway.run as run
    monkeypatch.setattr(ssc, 'local_authority_live', lambda runner, source: (None, None))
    monkeypatch.setattr(run, '_load_gateway_config', lambda *a, **k: profile)


def test_local_chat_gives_the_level_back_to_the_profile_at_the_turn_boundary(monkeypatch):
    live = _local(monkeypatch, {'agent': {'reasoning_effort': 'high'}})
    runner = _Runner()
    ssc.leave_rejected_persistent(runner, SOURCE, 'route', 'gpt-6.3-astra', REFUSED, PERSISTENT)
    # The drain commits this as the owner's ``reasoning`` mutation (None: the profile's level again).
    assert live.pending_reasoning == ('owner:s1', None)
    assert runner.overrides == [] and runner.evicted == []


def test_local_chat_under_a_persistent_profile_is_set_to_the_default_level(monkeypatch):
    live = _local(monkeypatch, {'agent': {'reasoning_effort': 'persistent'}})
    ssc.leave_rejected_persistent(_Runner(), SOURCE, 'route', 'gpt-6.3-astra', REFUSED, PERSISTENT)
    assert live.pending_reasoning == ('owner:s1', 'medium')


def test_a_level_typed_during_the_refused_turn_wins(monkeypatch):
    live = _local(monkeypatch, {'agent': {'reasoning_effort': 'high'}}, pending=('someone', 'low'))
    ssc.leave_rejected_persistent(_Runner(), SOURCE, 'route', 'gpt-6.3-astra', REFUSED, PERSISTENT)
    assert live.pending_reasoning == ('someone', 'low')


def test_messaging_chat_drops_its_session_level_and_its_cached_agent(monkeypatch):
    _messaging(monkeypatch, {'agent': {'reasoning_effort': 'high'}})
    runner = _Runner()
    ssc.leave_rejected_persistent(runner, SOURCE, 'route', 'gpt-6.3-astra', REFUSED, PERSISTENT)
    assert runner.overrides == [('route', None)] and runner.evicted == ['route']


def test_messaging_chat_under_a_persistent_profile_holds_the_default_level(monkeypatch):
    _messaging(monkeypatch, {'agent': {'reasoning_effort': 'persistent'}})
    runner = _Runner()
    ssc.leave_rejected_persistent(runner, SOURCE, 'route', 'gpt-6.3-astra', REFUSED, PERSISTENT)
    assert runner.overrides == [('route', {'enabled': True, 'effort': 'medium'})] and runner.evicted == ['route']


@pytest.mark.parametrize('result', [
    {'failed': True, 'failure_reason': 'format_error'}, {'failed': True, 'failure_reason': 'timeout'},
    {'failed': True, 'failure_reason': 'server_error'}, {'failed': False}, None,
])
def test_any_other_outcome_keeps_the_level(monkeypatch, result):
    live = _local(monkeypatch, {'agent': {'reasoning_effort': 'high'}})
    runner = _Runner()
    ssc.leave_rejected_persistent(runner, SOURCE, 'route', 'gpt-6.3-astra', result, PERSISTENT)
    assert live.pending_reasoning is None and runner.overrides == [] and runner.evicted == []


@pytest.mark.parametrize('own', [{'enabled': True, 'effort': 'low'}, {'enabled': False, 'effort': 'persistent'}, None])
def test_a_refused_one_turn_level_changes_no_stored_level(monkeypatch, own):
    """Persistent that came from a one-turn pick or a request option, on a chat whose own level is
    another one: the turn ended with the notice, and the chat keeps the level it had."""
    live = _local(monkeypatch, {'agent': {'reasoning_effort': 'high'}})
    runner = _Runner()
    ssc.leave_rejected_persistent(runner, SOURCE, 'route', 'gpt-6.3-astra', REFUSED, own)
    assert live.pending_reasoning is None
    _messaging(monkeypatch, {'agent': {'reasoning_effort': 'high'}})
    ssc.leave_rejected_persistent(runner, SOURCE, 'route', 'gpt-6.3-astra', REFUSED, own)
    assert runner.overrides == [] and runner.evicted == []


def _refused_turn(monkeypatch, own, one_turn=None):
    """One refused turn through the gateway's turn runner on a messaging chat whose own level is ``own``
    (``one_turn``: the level a ``/model X --once --reasoning`` pick carries): ``(runner, built agent)``."""
    from unittest.mock import patch

    from gateway.config import Platform
    from gateway.run_turn_runner import TurnRunner
    from gateway.session import SessionSource
    from gateway.session_cli_turn import cli_turn_scope
    from gateway.turn_context import TurnContext
    from hermes_cli.model_switch import ModelSwitchResult
    from tests.gateway.test_local_viewer_events_submit import _gateway_runner, _RecordingAgent

    class _RefusedAgent(_RecordingAgent):
        def run_conversation(self, message, **kwargs):
            # What the agent's loop returns for the refusal (``handle_api_error``).
            from agent import codex_persistent_turn as cpt
            error = RuntimeError(PROVIDER_TEXT)
            error.status_code = 400
            stub = SimpleNamespace(model='gpt-6.3-astra', reasoning_config=dict(PERSISTENT), session_id='sid')
            refused = cpt.leave_refused_persistent(stub, error, {'reasoning': {'effort': 'disabled'}})
            return cpt.refused_persistent_result(refused, [], 1)

    _messaging(monkeypatch, {'agent': {'reasoning_effort': 'high'}})
    _RefusedAgent.built = []
    runner = _gateway_runner()
    runner._resolve_session_reasoning_config.return_value = own
    ctx = TurnContext(
        source=SessionSource(platform=Platform.TELEGRAM, chat_id='c', user_id='u'),
        message='hi', history=[], session_id='sid', session_key='key', user_config={},
        inbound_message_id='adm-1', AIAgent=_RefusedAgent, resolve_display_setting=lambda *_a: False,
        _run_still_current=lambda: True, _hooks_ref=SimpleNamespace(loaded_hooks=False))
    committed = {'model_override': {'model': 'gpt-6.3-astra', 'reasoning': one_turn}} if one_turn else {}
    switched = ModelSwitchResult(success=True, new_model='gpt-6.3-astra', target_provider='custom', api_key='k1',
                                 base_url='http://session', api_mode='codex_responses')
    with patch('hermes_cli.model_switch.switch_model', return_value=switched), cli_turn_scope('adm-1', committed):
        delivered = TurnRunner(runner, ctx).run_sync()
    assert delivered['failure_reason'] == 'persistent_rejected'
    runner.delivered = delivered
    return runner, _RefusedAgent.built[-1]


def test_the_turn_runner_resets_a_chat_whose_own_level_is_persistent(monkeypatch):
    runner, built = _refused_turn(monkeypatch, PERSISTENT)
    assert built['reasoning_config'] == PERSISTENT
    runner._set_session_reasoning_override.assert_called_once_with('key', None)
    runner._evict_cached_agent.assert_called_with('key')


def test_the_turn_runner_keeps_the_level_of_a_chat_that_asked_for_one_persistent_turn(monkeypatch):
    low = {'enabled': True, 'effort': 'low'}
    runner, built = _refused_turn(monkeypatch, low, one_turn='persistent')
    assert built['reasoning_config'] == PERSISTENT  # the turn itself did run Persistent, and was refused
    runner._set_session_reasoning_override.assert_not_called()


def test_a_messaging_chat_is_told_the_notice_alone_and_its_stored_level_is_reset(monkeypatch):
    """The refused turn from the agent's result, through the turn runner and the reply path of a messaging
    platform, to the chat's stored level: the reply is the notice, without the endpoint's own text."""
    from agent.codex_persistent_turn import PERSISTENT_REJECTED_NOTICE
    from gateway.config import Platform
    from gateway.run import _normalize_empty_agent_response, _sanitize_gateway_final_response
    runner, _built = _refused_turn(monkeypatch, PERSISTENT)
    delivered = runner.delivered
    reply = _normalize_empty_agent_response(delivered, delivered['final_response'], history_len=0)
    reply = _sanitize_gateway_final_response(Platform.TELEGRAM, reply)
    assert reply == PERSISTENT_REJECTED_NOTICE
    assert 'HTTP 400' not in reply and 'valid levels' not in reply
    assert PROVIDER_TEXT in delivered['error']  # the detail is kept for the log and the apps' error card
    runner._set_session_reasoning_override.assert_called_once_with('key', None)
    runner._evict_cached_agent.assert_called_with('key')
