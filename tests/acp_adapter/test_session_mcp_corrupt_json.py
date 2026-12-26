"""Corrupt persisted policy.editor_mcp_json must raise AuthorityRefusal, never JSONDecodeError (#175056)."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, replace
import json
from types import SimpleNamespace

import pytest

from gateway import session_local_mcp as local_mcp
from gateway.session_policy import build_policy
from persistence.core.errors import AuthorityRefusal


@pytest.fixture(scope='module')
def base_policy(tmp_path_factory):
    cwd = tmp_path_factory.mktemp('editor-mcp-cwd')
    return build_policy(
        {'source': 'acp', 'cwd': str(cwd), 'model': 'local', 'toolsets': []},
        {},
    )


def _policy(base_policy, editor_mcp_json):
    return replace(base_policy, editor_mcp_json=editor_mcp_json)


def _authority(policy, *, borrowed=None):
    saved = SimpleNamespace(policy=asdict(policy), profile_id='owned-profile', principal_id='human')
    return SimpleNamespace(
        profile_id='owned-profile',
        instance_id='owned',
        epoch=1,
        _local_editor_mcp=dict(borrowed) if borrowed is not None else {},
        persistence=SimpleNamespace(bindings=SimpleNamespace(receipt=lambda sid: saved)),
    )


_CORRUPT_VALUES = [
    pytest.param('{bad', id='invalid-json'),
    pytest.param('[]', id='json-list'),
    pytest.param('"str"', id='json-string'),
    pytest.param('123', id='json-int'),
    pytest.param('null', id='json-null'),
]


@pytest.mark.parametrize('raw', _CORRUPT_VALUES)
def test_rebind_editor_mcp_refuses_corrupt_json(base_policy, raw):
    pol = _policy(base_policy, raw)
    auth = _authority(pol)
    with pytest.raises(AuthorityRefusal) as exc_info:
        local_mcp.rebind_editor_mcp(auth, 'sid-1', pol, [])
    assert exc_info.value.reason == 'storage_unavailable'
    assert exc_info.value.field == 'editor_mcp_json'


@pytest.mark.parametrize('raw', _CORRUPT_VALUES + [pytest.param('{"scope": "s"}', id='missing-fingerprint')])
def test_attach_editor_mcp_refuses_corrupt_json(base_policy, raw):
    pol = _policy(base_policy, raw)
    auth = _authority(pol)
    with pytest.raises(AuthorityRefusal) as exc_info:
        local_mcp.attach_editor_mcp(auth, pol, [])
    assert exc_info.value.reason == 'storage_unavailable'
    assert exc_info.value.field == 'editor_mcp_json'


@pytest.mark.parametrize('raw', _CORRUPT_VALUES + [pytest.param('{"scope": "s"}', id='missing-fingerprint')])
def test_install_editor_mcp_refuses_corrupt_json(base_policy, raw):
    pol = _policy(base_policy, raw)
    auth = _authority(pol)
    with pytest.raises(AuthorityRefusal) as exc_info:
        local_mcp.install_editor_mcp(auth, 'sid-1', [])
    assert exc_info.value.reason == 'storage_unavailable'
    assert exc_info.value.field == 'editor_mcp_json'


@pytest.mark.parametrize(
    'raw',
    _CORRUPT_VALUES + [
        pytest.param('{}', id='empty-object'),
        pytest.param('{"scope": "s"}', id='missing-schemas'),
        pytest.param('{"scope": 123, "schemas": {}}', id='non-str-scope'),
        pytest.param('{"scope": "s", "schemas": []}', id='non-dict-schemas'),
    ],
)
def test_refreeze_refuses_corrupt_json(base_policy, raw):
    pol = _policy(base_policy, raw)
    auth = _authority(pol)
    ref = SimpleNamespace(session_id='sid-1')
    with pytest.raises(AuthorityRefusal) as exc_info:
        asyncio.run(local_mcp._refreeze(auth, ref))
    assert exc_info.value.reason == 'storage_unavailable'
    assert exc_info.value.field == 'editor_mcp_json'


@pytest.mark.parametrize(
    'raw',
    _CORRUPT_VALUES + [
        pytest.param('{}', id='empty-object'),
        pytest.param('{"scope": 123}', id='non-str-scope'),
    ],
)
def test_prepare_branch_editor_refuses_corrupt_json(base_policy, raw):
    pol = _policy(base_policy, raw)
    auth = _authority(pol)
    ref = SimpleNamespace(session_id='sid-1')

    async def gate():
        return {'snapshot': {}}

    with pytest.raises(AuthorityRefusal) as exc_info:
        asyncio.run(local_mcp.prepare_branch_editor(auth, ref, None, gate))
    assert exc_info.value.reason == 'storage_unavailable'
    assert exc_info.value.field == 'editor_mcp_json'


@pytest.mark.parametrize(
    'raw',
    _CORRUPT_VALUES + [
        pytest.param('{}', id='empty-object'),
        pytest.param('{"scope": "s"}', id='missing-schemas'),
        pytest.param('{"scope": "s", "schemas": {}, "names": "bad"}', id='malformed-names'),
    ],
)
def test_editor_mcp_scope_refuses_corrupt_json(base_policy, raw):
    pol = _policy(base_policy, raw)
    auth = _authority(pol)
    with pytest.raises(AuthorityRefusal) as exc_info:
        with local_mcp.editor_mcp_scope(auth, pol):
            pass
    assert exc_info.value.reason == 'storage_unavailable'
    assert exc_info.value.field == 'editor_mcp_json'


def test_rebind_editor_mcp_refuses_corrupt_names_or_missing_scope(base_policy):
    bad_names = replace(_policy(base_policy, '{"names": "bad"}'), toolsets=('mcp-editor_x',))
    with pytest.raises(AuthorityRefusal) as exc_info:
        local_mcp.rebind_editor_mcp(_authority(bad_names), 'sid-1', bad_names, [])
    assert exc_info.value.reason == 'storage_unavailable'
    assert exc_info.value.field == 'editor_mcp_json'

    no_scope = replace(_policy(base_policy, '{"other": 1}'), toolsets=('mcp-editor_x',))
    with pytest.raises(AuthorityRefusal) as exc_info:
        local_mcp.rebind_editor_mcp(_authority(no_scope), 'sid-1', no_scope, [])
    assert exc_info.value.reason == 'storage_unavailable'
    assert exc_info.value.field == 'editor_mcp_json'


@pytest.mark.parametrize('operation', ['attach', 'install'])
def test_non_ascii_fingerprint_is_refused(base_policy, operation):
    pol = _policy(base_policy, json.dumps({'scope': 's', 'fingerprint': 'é'}))
    auth = _authority(pol)
    with pytest.raises(AuthorityRefusal) as exc_info:
        if operation == 'attach':
            local_mcp.attach_editor_mcp(auth, pol, [])
        else:
            local_mcp.install_editor_mcp(auth, 'sid-1', [])
    assert exc_info.value.reason == 'storage_unavailable'
    assert exc_info.value.field == 'editor_mcp_json'


def test_unencodable_scope_is_refused_on_rebind(base_policy):
    pol = replace(_policy(base_policy, json.dumps({'scope': '\ud800'})), toolsets=('mcp-editor_x',))
    with pytest.raises(AuthorityRefusal) as exc_info:
        local_mcp.rebind_editor_mcp(_authority(pol), 'sid-1', pol, [])
    assert exc_info.value.reason == 'storage_unavailable'
    assert exc_info.value.field == 'editor_mcp_json'


def test_valid_none_and_empty_paths_unchanged(base_policy):
    pol = _policy(base_policy, None)
    auth = _authority(pol)

    rebound, changed = local_mcp.rebind_editor_mcp(auth, 'sid-1', pol, [])
    assert rebound == pol and changed is False

    with pytest.raises(AuthorityRefusal, match='acp_mcp_policy_conflict'):
        local_mcp.attach_editor_mcp(auth, pol, [])

    local_mcp.install_editor_mcp(auth, 'sid-1', [])

    entered = []
    with local_mcp.editor_mcp_scope(auth, pol):
        entered.append(True)
    assert entered == [True]

    assert asyncio.run(local_mcp._refreeze(auth, SimpleNamespace(session_id='sid-1'))) is None

    async def gate():
        raise AssertionError('gate should not be called when parent has no editor MCP')

    assert asyncio.run(local_mcp.prepare_branch_editor(auth, SimpleNamespace(session_id='sid-1'), None, gate)) == (
        None,
        None,
    )

    # Valid manifest still attaches cleanly when fingerprint matches.
    scope = local_mcp.session_scope(auth, 'sid-1')
    valid_json = json.dumps({'scope': scope, 'fingerprint': local_mcp.fingerprint([]), 'schemas': {}, 'names': {}})
    valid_pol = _policy(base_policy, valid_json)
    local_mcp.attach_editor_mcp(auth, valid_pol, [])
    assert auth._local_editor_mcp[scope] == []
