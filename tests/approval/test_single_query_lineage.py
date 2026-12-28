"""A `hermes chat -q` (or `hermes -z`) that a Hermes turn ran is that turn's request, not a person's (#163453 follow-up).

The terminal tool stamps every command it runs; the `-q` CLI it starts tells the gateway so
(``hermes_launched``), and the admitted turn then refuses a remote repository write under
``approvals.single_query_mode: deny`` the way the Kanban wake that ran it would. A person's own
`-q` sends no flag and still merges and pushes as before.
"""
import asyncio
import json
from pathlib import Path
import subprocess
import sys

import pytest

from approval import context as approval_context
from approval.gate import check_all_command_guards, check_execute_code_guard
from tests.gateway.test_finite_unattended_wire_grant import _native, _rpc
from tests.gateway.test_session_follow_profile_config import _owner

pytestmark = pytest.mark.usefixtures('authority_cwd_in_tmp')  # symbolic profile_id: a relative home


@pytest.mark.asyncio
async def test_a_chat_q_a_hermes_turn_ran_cannot_push_main_but_a_persons_own_can(monkeypatch):
    from gateway import run
    from gateway.session_authority import admission_row
    from gateway.session_contract import SessionRef
    from gateway.session_finite import execute_finite_admission
    from hermes_constants import get_hermes_home
    for name in ('HERMES_CRON_SESSION', 'HERMES_GATEWAY_SESSION', 'HERMES_EXEC_ASK', 'HERMES_SESSION_PLATFORM',
                 'HERMES_YOLO_MODE', 'HERMES_SINGLE_QUERY_SESSION'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(approval_context, '_get_approval_mode', lambda: 'manual')
    monkeypatch.setattr(approval_context, '_get_single_query_approval_mode', lambda: 'deny')
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(run, '_hermes_home', home)
    (home / 'config.yaml').write_text(json.dumps({'model': {'provider': 'custom', 'default': 'm',
                                                            'base_url': 'http://127.0.0.1:1/v1'}}))
    store, _runner, authority, dashboard = _owner(home)
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    cli = _native(authority, 'me')
    verdicts = {}

    async def execute(_authority, _ref, row):
        verdicts[row['request_id']] = [check_all_command_guards(command, 'local')['approved']
                                       for command in ('git push origin main', 'gh pr merge 5 --squash')]

    monkeypatch.setattr('gateway.session_ingress.execute_admission', execute)
    try:
        created = await _rpc(cli, 'session.create', request_id='s', source='oneshot', cwd=str(home), toolsets=[])
        sid = created['result']['session_id']
        for request_id, flags in (('person', {}), ('launched', {'hermes_launched': True})):
            accepted = await _rpc(cli, 'prompt.submit', session_id=sid, input_id=request_id, text='merge PR 5',
                                  finite=True, **flags)
            assert accepted['result']['status'] == 'queued', accepted
        # The flag only takes trust away: `false` is its absence, and nothing sent with it asks for more.
        accepted = await _rpc(cli, 'prompt.submit', session_id=sid, input_id='false', text='merge PR 5', finite=True,
                              hermes_launched=False)
        assert accepted['result']['status'] == 'queued', accepted
        for request_id, flags in (('string', {'finite': True, 'hermes_launched': 'no'}),
                                  ('attended', {'hermes_launched': True})):
            refused = await _rpc(cli, 'prompt.submit', session_id=sid, input_id=request_id, text='x', **flags)
            assert refused.get('error', {}).get('message') == 'invalid_params', (request_id, refused)
        for record in authority.persistence.admissions.list(session_id=sid):
            row = admission_row(record)
            await execute_finite_admission(authority, SessionRef(authority.profile_id, sid), row)
        assert verdicts == {'person': [True, True], 'false': [True, True], 'launched': [False, False]}
    finally:
        await cli.close()
        await dashboard.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_hermes_z_a_hermes_turn_ran_follows_single_query_mode_but_a_persons_own_approves(monkeypatch):
    """``hermes -z`` approves flagged commands because a script asked for that run. One a Hermes turn ran would
    otherwise approve what the turn itself had to ask its user about."""
    from gateway import run
    from gateway.session_authority import admission_row
    from gateway.session_contract import SessionRef
    from gateway.session_finite import execute_finite_admission
    from hermes_constants import get_hermes_home
    for name in ('HERMES_CRON_SESSION', 'HERMES_GATEWAY_SESSION', 'HERMES_EXEC_ASK', 'HERMES_SESSION_PLATFORM',
                 'HERMES_YOLO_MODE', 'HERMES_SINGLE_QUERY_SESSION'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(approval_context, '_get_approval_mode', lambda: 'manual')
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(run, '_hermes_home', home)
    (home / 'config.yaml').write_text(json.dumps({'model': {'provider': 'custom', 'default': 'm',
                                                            'base_url': 'http://127.0.0.1:1/v1'}}))
    store, _runner, authority, dashboard = _owner(home)
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    cli = _native(authority, 'me')
    verdicts = {}

    async def execute(_authority, _ref, row):
        for mode in ('deny', 'approve'):
            monkeypatch.setattr(approval_context, '_get_single_query_approval_mode', lambda mode=mode: mode)
            verdicts[row['request_id'], mode] = [
                check_all_command_guards('rm -rf ./build', 'local')['approved'],
                check_execute_code_guard('import os', 'local')['approved'],
                check_all_command_guards('ls', 'local')['approved']]

    monkeypatch.setattr('gateway.session_ingress.execute_admission', execute)
    try:
        created = await _rpc(cli, 'session.create', request_id='s', source='oneshot', cwd=str(home), toolsets=[])
        sid = created['result']['session_id']
        for request_id, flags in (('person', {}), ('launched', {'hermes_launched': True})):
            accepted = await _rpc(cli, 'prompt.submit', session_id=sid, input_id=request_id, text='clean up',
                                  finite=True, unattended=True, **flags)
            assert accepted['result']['status'] == 'queued', accepted
        for record in authority.persistence.admissions.list(session_id=sid):
            await execute_finite_admission(authority, SessionRef(authority.profile_id, sid), admission_row(record))
        assert verdicts == {('person', 'deny'): [True] * 3, ('person', 'approve'): [True] * 3,
                            ('launched', 'deny'): [False, False, True], ('launched', 'approve'): [True] * 3}
    finally:
        await cli.close()
        await dashboard.close()
        store.close_all_db_handles()


@pytest.mark.platforms('posix')  # a bash parent
def test_only_the_processs_own_env_decides_never_an_ancestor():
    """A terminal command's `-q` is Hermes-launched; a process without the stamp is a person's own,
    even when a Hermes-stamped process is its parent (a person's shell in a Hermes-started tmux)."""
    from terminal_backends.local import _make_run_env
    probe = 'from agent.turn_lineage import launched_by_hermes_turn; print(launched_by_hermes_turn())'
    command = (f'{sys.executable} -c "{probe}"; '
               f'env -u HERMES_TURN_LINEAGE -u HERMES_DELEGATED_CHILD_CONTEXT -u HERMES_KANBAN_TASK '
               f'{sys.executable} -c "{probe}"')
    out = subprocess.run(['bash', '-c', command], env=_make_run_env({}), capture_output=True, text=True,
                         check=False, timeout=60, cwd=Path(__file__).resolve().parents[2])
    assert out.stdout.split() == ['True', 'False'], out.stderr


@pytest.fixture
def started_gateway_env(monkeypatch):
    """Run the real ``start_gateway`` up to the point where this process's environment is the gateway's own."""
    from gateway import run_bootstrap
    from hermes_cli import update_proxy_env

    class _Settled(BaseException):
        pass

    def settled():
        raise _Settled

    def start(**inherited):
        for name in ('HERMES_TURN_LINEAGE', 'HERMES_DELEGATED_CHILD_CONTEXT', 'HERMES_KANBAN_TASK'):
            monkeypatch.delenv(name, raising=False)
        for name, value in {'HERMES_EXEC_ASK': '1', **inherited}.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr(run_bootstrap, '_refuse_profile_run_elsewhere', lambda: None)
        monkeypatch.setattr(update_proxy_env, 'restore_user_proxy_env', settled)
        with pytest.raises(_Settled):
            asyncio.run(run_bootstrap.start_gateway())
    return start


def test_a_gateway_a_turn_started_runs_cron_scripts_as_the_users_own(started_gateway_env):
    """A gateway a turn's command restarted, updated or ran is not the turn's child: its cron script's own
    ``hermes -z`` keeps approving. Its terminal commands are still stamped."""
    from cron.scheduler_script import _run_job_script
    from hermes_constants import get_hermes_home
    from terminal_backends.local import _make_run_env
    script = get_hermes_home() / 'scripts' / 'probe.py'
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(f'import sys\nsys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})\n'
                      'from agent.turn_lineage import launched_by_hermes_turn\nprint(launched_by_hermes_turn())\n')
    started_gateway_env(HERMES_TURN_LINEAGE='1')
    assert _run_job_script('probe.py') == (True, 'False')
    assert _make_run_env({})['HERMES_TURN_LINEAGE'] == '1'


def test_a_gateway_a_delegate_runs_directly_keeps_the_board_write_fence(started_gateway_env, tmp_path):
    """The delegate's shell also carries its parent's board pin, so dropping only the delegate marker here would
    let a gateway the delegate runs on a scratch home write that board."""
    from agent.delegation_context import kanban_path_is_fenced
    from hermes_cli.kanban_db import kanban_db_path
    board = tmp_path / 'parent' / 'kanban.db'
    started_gateway_env(HERMES_DELEGATED_CHILD_CONTEXT=str(board.parent), HERMES_KANBAN_DB=str(board))
    assert kanban_db_path() == board
    assert kanban_path_is_fenced(board)
