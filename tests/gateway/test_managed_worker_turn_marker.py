"""A managed worker's turn is marked as such, so the review can tell it from `chat -q`.

`finite_turn_required()` is the only flag the background review can see, and a kanban worker's
turn is finite exactly like a one-shot CLI turn - the difference is that a worker can wait for
its review before retiring its agent. `worker_turn_scope` binds the second flag, and it has one
caller (`gateway.session_kanban.run_worker_turns`), so `chat -q` / `-z` - which bind the finite
flag in process - are never marked.
"""
import json
import os
from dataclasses import replace
from types import SimpleNamespace

from gateway.session_finite import managed_worker_turn, finite_turn_scope


def assignment(tmp_path, monkeypatch, *, finite=True, unattended=False):
    """A real bootstrap frame, built the way a kanban worker's is."""
    from gateway.session_local import _bypass_policy
    from gateway.session_managed_worker import _bootstrap
    from tools.approval import clear_session
    clear_session('managed-contract')
    policy = _bypass_policy({'cwd': str(tmp_path), 'model': 'fixture', 'provider': 'custom',
                            'base_url': 'http://127.0.0.1:9/v1', 'ignore_user_config': True},
                           private_secrets={})
    monkeypatch.setattr('gateway.session_policy.launch_key', lambda *args: None)
    live = SimpleNamespace(source=SimpleNamespace(user_id='u', chat_id='c'), route='managed-contract')
    authority = SimpleNamespace(sessions={'sid': live}, runner=None, profile_id=str(tmp_path))
    ref = SimpleNamespace(session_id='sid')
    row = {'payload': {'text': 'hello', 'finite': finite, 'unattended': unattended}}
    scope = {'profile_id': str(tmp_path), 'session_id': 'sid', 'execution_id': 'x', 'generation': 1,
             'pid': os.getpid(), 'birth': 0, 'secret': 's', 'epoch': 1}
    return _bootstrap(authority, ref, row, policy, scope)


def test_a_worker_frame_marks_the_turn_and_clears_it_on_exit(tmp_path, monkeypatch):
    from gateway.session_managed_worker import worker_turn_scope
    frame = assignment(tmp_path, monkeypatch, finite=True)
    assert managed_worker_turn() is False
    with worker_turn_scope(frame):
        assert managed_worker_turn() is True
    assert managed_worker_turn() is False, "the marker outlived the turn's scope"


def test_an_unmarked_frame_binds_nothing(tmp_path, monkeypatch):
    """A frame without `turn_v1` is a bare worker spawn; it must not claim a managed turn."""
    from gateway.session_managed_worker import worker_turn_scope
    frame = assignment(tmp_path, monkeypatch)
    frame['policy']['request_json'] = json.dumps(
        {k: v for k, v in json.loads(frame['policy']['request_json']).items() if k != 'turn_v1'})
    with worker_turn_scope(frame):
        assert managed_worker_turn() is False


def test_a_finite_turn_outside_a_worker_is_not_marked():
    """`chat -q` / `-z` bind the finite flag in process, so the worker marker stays off."""
    with finite_turn_scope(True, False):
        assert managed_worker_turn() is False
