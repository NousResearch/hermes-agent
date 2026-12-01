"""CANARY-1104 regressions: profile-scoped run lookup hints and actionable approval projection.

Failure 3 (``waiting_for_approval`` + ``approval: null``): the canonical projection reported the
status from ``pending_controls`` but never filled the legacy ``approval`` field clients poll.
Failure 1 (``run_not_found``): runs admitted on ``/p/<profile>/`` were polled on another prefix;
the 202 body now names the owning profile and exact ``status_url``.
"""
import json
from types import SimpleNamespace

import pytest

from gateway.platforms import api_server_authority_runs as authority_runs
from gateway.platforms import api_server_runs
from gateway.platforms.api_server import _api_request_profile, _openai_error


def _prompt(**extra):
    prompt = {'kind': 'approval', 'prompt_id': 'appr-1', 'execution_generation': 3,
              'command': 'Remove-Item C:/x', 'description': 'dangerous delete', 'choices': ['once', 'deny']}
    prompt.update(extra)
    return prompt


def test_approval_from_pending_is_actionable():
    approval = authority_runs.approval_from_pending('run_a', [_prompt(timeout_s=300)])
    assert approval['request_id'] == 'appr-1'
    assert approval['execution_generation'] == 3
    assert approval['operation'] == 'Remove-Item C:/x'
    assert approval['reason'] == 'dangerous delete'
    assert approval['choices'] == ['once', 'deny']
    assert approval['timeout_s'] == 300
    assert approval['respond']['path'] == '/v1/runs/run_a/approval'


def test_no_approval_is_fabricated_without_a_pending_prompt():
    assert authority_runs.approval_from_pending('run_a', []) is None
    clarify = {'kind': 'clarify', 'prompt_id': 'c1', 'execution_generation': 1}
    assert authority_runs.approval_from_pending('run_a', [clarify]) is None
    assert authority_runs.approval_from_pending('run_a', [_prompt(prompt_id='')]) is None


def _fake_projection(monkeypatch, *, pending, status='started', outcome=None):
    controls = SimpleNamespace(snapshot=lambda session_id, generation: tuple(pending))
    live = SimpleNamespace(controls=controls)
    authority = SimpleNamespace(sessions={'sess': live}, db=None)
    row = {'status': status, 'outcome': outcome, 'admission_id': 'adm', 'generation': 3,
           'target_session_id': 'sess'}
    monkeypatch.setattr(authority_runs, 'run_admission', lambda adapter, run_id: (authority, row))
    monkeypatch.setattr(authority_runs, 'admission_result', lambda db, admission_id: None)
    return authority_runs.run_projection(SimpleNamespace(), 'run_a')


def test_waiting_for_approval_always_carries_approval(monkeypatch):
    projection = _fake_projection(monkeypatch, pending=[_prompt()])
    assert projection['status'] == 'waiting_for_approval'
    assert projection['approval'] is not None
    assert projection['approval']['request_id'] == projection['pending_controls'][0]['prompt_id']


def test_settled_or_expired_approval_leaves_running_without_stale_approval(monkeypatch):
    # An expired/denied prompt is dropped from the controls snapshot by PendingControls.
    projection = _fake_projection(monkeypatch, pending=[])
    assert projection['status'] == 'running'
    assert 'approval' not in projection


def test_terminal_run_never_reports_waiting(monkeypatch):
    projection = _fake_projection(monkeypatch, pending=[_prompt()], status='terminal', outcome='completed')
    assert projection['status'] != 'waiting_for_approval'
    assert 'approval' not in projection


@pytest.mark.parametrize('profile,expected', [(None, '/v1/runs/run_x'), ('nova', '/p/nova/v1/runs/run_x')])
def test_accepted_response_names_owning_profile_and_status_url(profile, expected):
    token = _api_request_profile.set(profile)
    try:
        response = api_server_runs._accepted_response('run_x', 'started', None, replayed=False)
    finally:
        _api_request_profile.reset(token)
    body = json.loads(response.body)
    assert response.status == 202
    assert body['status_url'] == expected
    assert body['profile'] == (profile or 'default')
    assert body['run_id'] == 'run_x' and body['replayed'] is False


def test_run_not_found_explains_profile_scope():
    token = _api_request_profile.set('saint')
    try:
        response = api_server_runs._run_not_found(_openai_error, 'run_x')
    finally:
        _api_request_profile.reset(token)
    body = json.loads(response.body)
    assert response.status == 404
    assert body['error']['code'] == 'run_not_found'
    assert "'saint'" in body['error']['message'] and 'status_url' in body['error']['message']
