"""The retry budget distinguishes provably unstarted attempts from lost execution (#147629)."""

import io
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from agent import managed_worker
from gateway.session_kanban import record_worker_loss
from hermes_cli import gateway_client, kanban_db as kb, kanban_db_dispatch as kbd, kanban_worker_client
from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER
from tests.hermes_cli import test_kanban_managed_worker_loss as managed_loss_tests
from tools.mcp import manager as mcp_manager

board = managed_loss_tests.board


def _attempt(board):
    tid = 't_budget'
    run_id = board.running(tid, admission=('unknown', None))
    # One more charged attempt would trip the breaker.
    board.conn.execute('UPDATE tasks SET consecutive_failures=? WHERE id=?',
                       (kbd.DEFAULT_FAILURE_LIMIT - 1, tid))
    board.conn.commit()
    params: dict[str, Any] = dict(task_id=tid, run_id=run_id, claim_lock=board.state(tid)['claim_lock'])
    return params, str(kb.kanban_db_path())


def _book_exit(board, params, code, *, infrastructure):
    tid = params['task_id']
    pid = board.state(tid)['worker_pid']
    log = kb.worker_log_path(tid)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(f'{KANBAN_WORKER_EXIT_TRAILER}{code} pid={pid}\n', encoding='utf-8')
    board.tick()
    task = board.state(tid)
    run = board.run(params['run_id'])
    assert run['outcome'] == 'crashed'
    gave_up = board.conn.execute("SELECT 1 FROM task_events WHERE task_id=? AND kind='gave_up'", (tid,)).fetchone()
    if infrastructure:
        assert (task['status'], task['consecutive_failures']) == ('ready', kbd.DEFAULT_FAILURE_LIMIT - 1)
        assert gave_up is None
        assert json.loads(run['metadata'])['infrastructure'] is True
        assert kbd.check_respawn_guard(board.conn, tid) == 'infrastructure_cooldown'
        board.conn.execute('UPDATE task_runs SET ended_at=0 WHERE id=?', (params['run_id'],))
        board.conn.commit()
        assert kbd.check_respawn_guard(board.conn, tid) is None
    else:
        assert (task['status'], task['consecutive_failures']) == ('blocked', kbd.DEFAULT_FAILURE_LIMIT)
        assert gave_up is not None
        assert not json.loads(run['metadata']).get('infrastructure')


@pytest.mark.parametrize('phase', ['mcp-discovery', 'after-model', 'wrong-interpreter'])
def test_lost_managed_attempt_retry_budget(board, monkeypatch, phase):
    params, db = _attempt(board)
    policy = SimpleNamespace(toolsets=['mcp_peer'], kanban_json=json.dumps(dict(params, db=db)))
    pid = board.state(params['task_id'])['worker_pid'] + 10000
    with board.conn:
        kb._append_event(board.conn, params['task_id'], 'worker_bound',
                         {'pid': pid, 'claim_lock': params['claim_lock']}, run_id=params['run_id'])

    def discover(**_):
        raise TimeoutError('MCP call timed out after 300.1s')

    def execute(*_):
        if phase != 'after-model':
            managed_worker.discover_profile_mcp(policy)
        else:
            model_call()
            raise TimeoutError('owner did not acknowledge persistence after model return')

    model_call = Mock()
    channel = SimpleNamespace(stream=io.BytesIO(), send=Mock())
    monkeypatch.setattr(mcp_manager, 'discover_mcp_tools', discover)
    monkeypatch.setattr(managed_worker, 'WorkerChannel', lambda _: channel)
    monkeypatch.setattr(managed_worker, 'os', SimpleNamespace(fdopen=Mock(), dup=Mock(), dup2=Mock()))
    monkeypatch.setattr(managed_worker, 'logger', Mock())
    monkeypatch.setattr(managed_worker, '_claim_stdin_control', lambda: None)
    monkeypatch.setattr(managed_worker, 'hello', dict)
    monkeypatch.setattr(managed_worker, 'read_frame', lambda _: {})
    monkeypatch.setattr(managed_worker, 'validate_bootstrap', lambda frame: frame)
    monkeypatch.setattr(managed_worker, 'execute', execute)
    assert managed_worker.main() == 1
    args, fields = channel.send.call_args
    assert args == ('error',)
    reason = fields['reason']
    assert model_call.call_count == (phase == 'after-model')
    record_worker_loss(policy, reason, pid=pid + (phase == 'wrong-interpreter'), bound=True)
    with pytest.raises(gateway_client.GatewayClientError, match='execution unknown'):
        kanban_worker_client._exit_code({'status': 'unknown'}, params, db)
    _book_exit(board, params, 1, infrastructure=phase == 'mcp-discovery')
