"""Managed workers use the session's toolset exclusions when building their agent."""
import json

import pytest

from tests.gateway.test_managed_worker_route_key import _execute
from tests.gateway.test_managed_turn_contract import assignment
from tools.toolsets import _select_tool_names


def _worker_tools(tmp_path, monkeypatch, disabled, *, card=False, enabled=('terminal', 'web')):
    """The tool names a worker of a profile with *disabled* offers its model."""
    frame, _ = assignment(tmp_path, monkeypatch)
    config = json.loads(frame['policy']['config_json'])
    config.setdefault('agent', {})['disabled_toolsets'] = disabled
    frame['policy'].update(config_json=json.dumps(config), toolsets=list(enabled))
    if card:
        frame['policy'].update(source='kanban', kanban_json=json.dumps({'task_id': 't_card'}))
        monkeypatch.setattr('gateway.session_kanban.bind_worker_context',
                            lambda _frame: monkeypatch.setenv('HERMES_KANBAN_TASK', 't_card'))
        monkeypatch.setattr('gateway.session_kanban.run_worker_turns',
                            lambda agent, _frame, _history: agent.run_conversation(''))
    built = _execute(frame, monkeypatch)
    return _select_tool_names(built['enabled_toolsets'], built.get('disabled_toolsets'), quiet_mode=True)


@pytest.mark.parametrize('card', [False, True])
def test_a_disabled_toolset_stays_off_when_another_toolset_carries_its_tool(tmp_path, monkeypatch, card):
    assert 'web_search' in _worker_tools(tmp_path, monkeypatch, [], card=card)
    tools = _worker_tools(tmp_path, monkeypatch, ['search'], card=card)
    assert 'web_search' not in tools
    assert {'web_extract', 'terminal'} <= tools


@pytest.mark.parametrize('disabled', [['kanban'], ['search', 'kanban'], ['all']])
def test_a_cards_worker_can_always_report_its_result(tmp_path, monkeypatch, disabled):
    tools = _worker_tools(tmp_path, monkeypatch, disabled, card=True)
    assert {'kanban_complete', 'kanban_block', 'kanban_heartbeat'} <= tools
    assert ('web_search' in tools) is ('search' not in disabled)


def test_a_cards_worker_leaves_out_the_tools_of_a_disabled_platform_bundle(tmp_path, monkeypatch):
    enabled = ('terminal', 'discord', 'discord_admin')
    assert {'discord', 'discord_admin'} <= _worker_tools(tmp_path, monkeypatch, [], card=True, enabled=enabled)
    tools = _worker_tools(tmp_path, monkeypatch, ['hermes-discord'], card=True, enabled=enabled)
    assert not {'discord', 'discord_admin'} & tools
    assert {'terminal', 'kanban_complete', 'kanban_block', 'kanban_heartbeat'} <= tools


def test_a_chat_worker_gets_no_kanban_tools_from_a_profile_that_disables_them(tmp_path, monkeypatch):
    frame, _ = assignment(tmp_path, monkeypatch)
    config = json.loads(frame['policy']['config_json'])
    config.setdefault('agent', {})['disabled_toolsets'] = ['kanban', 'terminal']
    frame['policy']['config_json'] = json.dumps(config)
    assert _execute(frame, monkeypatch).get('disabled_toolsets') == ['kanban', 'terminal']
