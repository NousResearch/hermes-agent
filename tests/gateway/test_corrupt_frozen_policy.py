"""Regression for #181485, #181486 and #181490: a corrupt frozen session policy
must surface as a controlled refusal (or an empty server list), never a raw
JSONDecodeError/AttributeError escaping the gateway RPC handlers."""
from types import SimpleNamespace

import pytest

from persistence.core.errors import AuthorityRefusal


def test_cron_execute_refuses_corrupt_frozen_policy():
    import asyncio

    from gateway.session_cron import execute, refuses_input

    policy = SimpleNamespace(request_json='{bad', source='cron')
    row = {'payload': {'text': ''}, 'request_id': 'r1', 'principal_id': 'u1'}
    ref = SimpleNamespace(session_id='s1')
    assert refuses_input(SimpleNamespace(sessions={}), ref, row, policy) is True
    with pytest.raises(AuthorityRefusal):
        asyncio.run(execute(SimpleNamespace(), ref, row, policy))


def test_shell_exec_refuses_corrupt_terminal_policy(monkeypatch):
    import asyncio

    from gateway import session_shell

    monkeypatch.setattr('gateway.session_busy_controls.authorize', lambda *a, **k: None)
    monkeypatch.setattr('gateway.session_local.authorize_local_source', lambda *a, **k: True)
    policy = SimpleNamespace(terminal_json='[]', cwd='/tmp')
    monkeypatch.setattr('gateway.session_policy.policy_for_source', lambda *a, **k: policy)
    authority = SimpleNamespace(
        _require_admission_open=lambda: None,
        runner=SimpleNamespace(),
        sessions={'s1': SimpleNamespace(source=SimpleNamespace())},
    )
    connection = SimpleNamespace(authority=authority)
    ref = SimpleNamespace(session_id='s1')
    with pytest.raises(AuthorityRefusal):
        asyncio.run(session_shell.shell_exec(connection, ref, {'command': 'echo hi'}))


def test_session_servers_empty_on_corrupt_config(monkeypatch):
    from gateway import session_ancillary

    policy = SimpleNamespace(config_json='{bad', toolsets={'mcp'})
    monkeypatch.setattr('gateway.session_policy.restore_policy', lambda stored: policy)
    receipt = SimpleNamespace(policy=object())
    store = SimpleNamespace(bindings=SimpleNamespace(receipt=lambda sid: receipt))
    monkeypatch.setattr('gateway.session_persistence.authority_persistence', lambda authority: store)
    assert session_ancillary._session_servers(SimpleNamespace(), 's1', {'mcp'}) == []
