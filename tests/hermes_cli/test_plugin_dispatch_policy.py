"""Plugin dispatch policy regressions for #138864, #138933 and #156359."""
import json
from unittest.mock import MagicMock
import pytest
from hermes_cli.plugins import PluginContext, PluginManifest, PluginManager

@pytest.fixture
def probe(monkeypatch):
    calls = []
    state = {'decision': (None, None)}

    def pre(name, args, **kwargs):
        calls.append(('pre', name, dict(args), kwargs))
        decision = state['decision']
        if isinstance(decision, Exception):
            raise decision
        return decision

    def execute(name, args, next_call, **kwargs):
        calls.append(('execution', name, dict(args), kwargs))
        return next_call(args)

    def dispatch(name, args, **kwargs):
        calls.append(('registry', name, dict(args), kwargs))
        return '{"ok": true}'

    def make_handler(server, tool, timeout):

        def handler(args):
            calls.append(('mcp', server, tool, dict(args)))
            return '{"result": "ok"}'
        return handler
    monkeypatch.setattr('hermes_cli.plugins._dispatch_pre_tool_call_hooks', pre)
    monkeypatch.setattr('hermes_cli.middleware.run_tool_execution_middleware', execute)
    monkeypatch.setattr('tools.registry.registry.dispatch', dispatch)
    monkeypatch.setattr('tools.mcp.handlers._make_tool_handler', make_handler)
    monkeypatch.setattr('tools.context.hosted_tool_refusal', lambda name: None)
    monkeypatch.setattr('acp_adapter.edit_approval.maybe_require_edit_approval', lambda name, args: None)
    monkeypatch.setattr(PluginContext, '_mcp_allowlist', lambda self, key: {'fixture'})
    ctx = PluginContext(PluginManifest(name='test-plugin', source='user'), PluginManager())
    return (ctx, calls, state)

def test_registry_rewrite_and_context(probe):
    ctx, calls, state = probe
    state['decision'] = (None, {'value': 'approved'})
    parent = MagicMock()
    result = ctx.dispatch_tool('plugin_probe', {'value': 'original'}, parent_agent=parent, task_id='task-a', session_id='session-a')
    assert json.loads(result)['ok'] is True
    assert [x[0] for x in calls] == ['pre', 'execution', 'registry']
    pre, execution, registry = calls
    assert pre[2] == {'value': 'original'}
    assert execution[2] == registry[2] == {'value': 'approved'}
    assert pre[3]['session_id'] == registry[3]['session_id'] == 'session-a'
    assert pre[3]['task_id'] == registry[3]['task_id'] == 'task-a'
    assert pre[3]['tool_call_id'] == registry[3]['tool_call_id']
    assert pre[3]['tool_call_id']
    assert registry[3]['parent_agent'] is parent
    assert registry[3]['scope'] == ctx._manager.scope_key

@pytest.mark.parametrize('decision', [('DENIED', None), RuntimeError('policy error'), None, (None, ['invalid rewrite'])])
def test_registry_never_executes_after_policy_denial(probe, decision):
    ctx, calls, state = probe
    state['decision'] = decision
    result = ctx.dispatch_tool('plugin_probe', {'value': 1})
    assert 'error' in json.loads(result)
    assert [x[0] for x in calls] == ['pre']

def test_mcp_rewrite_and_context(probe):
    ctx, calls, state = probe
    state['decision'] = (None, {'value': 'approved'})
    result = ctx.call_mcp('fixture', 'read', {'value': 'original'}, task_id='task-b', session_id='session-b')
    assert result == {'ok': True, 'result': 'ok'}
    assert [x[0] for x in calls] == ['pre', 'execution', 'mcp']
    assert calls[0][1] == 'mcp__fixture__read'
    assert calls[0][3]['task_id'] == 'task-b'
    assert calls[0][3]['session_id'] == 'session-b'
    assert calls[2][3] == {'value': 'approved'}

@pytest.mark.parametrize('decision', [('DENIED', None), RuntimeError('policy error')])
def test_mcp_policy_denial(probe, decision):
    ctx, calls, state = probe
    state['decision'] = decision
    assert ctx.call_mcp('fixture', 'read')['ok'] is False
    assert [x[0] for x in calls] == ['pre']

def test_mcp_allowlist_precedes_dispatch(probe):
    ctx, calls, _ = probe
    with pytest.raises(PermissionError):
        ctx.call_mcp('forbidden', 'read')
    assert calls == []
