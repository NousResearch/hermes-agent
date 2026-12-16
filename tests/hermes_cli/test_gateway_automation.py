"""The classic CLI's /goal, /loop, /heartbeat managers on a gateway session are proxies over
``session.automation``: no local GoalManager (so no read-write state.db in the CLI pid, no judge model
call), main's read helpers run on the mirrored state, and manager refusals keep main's exceptions."""
import json
from types import SimpleNamespace

import pytest


class _Conn:
    """A fake gateway: runs every call against main's in-process managers on a private store."""

    def __init__(self):
        self.calls = []
        self.closed = False

    def call(self, method, **params):
        from gateway.session_viewer_automation import invoke
        self.calls.append((params['kind'], params['call']))
        return invoke(SimpleNamespace(), params['kind'], params['session_id'], params['call'],
                      params['args'], params['kwargs'])


@pytest.fixture
def cli(tmp_path, monkeypatch):
    from hermes_cli.goals import manager as goals
    from hermes_cli.gateway_session_store import GatewaySessionStore
    from persistence_assembly import open_persistence, profile_scope
    store_handle = open_persistence(profile_scope(home=tmp_path))
    monkeypatch.setattr(goals, '_get_session_db', lambda: store_handle)  # the "gateway's" store
    conn = _Conn()
    store = GatewaySessionStore.__new__(GatewaySessionStore)
    store.connection = conn
    from hermes_cli.cli_loops_mixin import CLILoopsMixin
    obj = CLILoopsMixin.__new__(CLILoopsMixin)
    obj._session_db, obj._gateway_session_open, obj.session_id = store, True, 'sid-1'
    yield SimpleNamespace(cli=obj, conn=conn, db=store_handle)
    store_handle.close()


def test_goal_manager_is_the_gateways(cli):
    mgr = cli.cli._get_goal_manager()
    assert type(mgr).__name__ == 'GatewayGoalManager'
    assert cli.conn.calls == [('goal', 'state')]  # loaded from the gateway, not this process's store
    state = mgr.set('ship it')
    assert state.goal == 'ship it' and mgr.is_active()
    assert mgr.status_line() == '⊙ Goal (active, 0/250 turns): ship it'
    assert json.loads(cli.db.state_meta.get('goal:sid-1'))['goal'] == 'ship it'
    with pytest.raises(IndexError, match='index out of range'):
        mgr.remove_subgoal(4)
    assert cli.cli._get_goal_manager() is mgr  # cached per session id, like main


def test_no_manager_before_the_gateway_session_is_open(cli):
    cli.cli._gateway_session_open = False
    assert cli.cli._get_goal_manager() is None and cli.conn.calls == []


def test_judge_decision_comes_from_the_gateway(cli, monkeypatch):
    from hermes_cli.goals import manager as goals
    monkeypatch.setattr(goals, 'judge_goal', lambda *a, **k: ('done', 'the report is written', False, None, False))
    mgr = cli.cli._get_goal_manager()
    mgr.set('write the report')
    decision = mgr.evaluate_after_turn('the report is written', user_initiated=True)
    assert decision['message'] == '✓ Goal achieved: the report is written'
    assert ('goal', 'evaluate_after_turn') in cli.conn.calls
    assert mgr.state.status == 'done'


def test_idle_polls_cost_no_round_trip(cli):
    hb = cli.cli._get_heartbeat_manager()
    loop = cli.cli._get_loop_manager()
    goal = cli.cli._get_goal_manager()
    before = len(cli.conn.calls)
    assert hb.due_prompt() is None and not loop.is_due() and goal.is_waiting() is False
    assert len(cli.conn.calls) == before
    hb.set('pulse', 60)
    assert hb.is_active() and hb.status_line().startswith('♥ Heartbeat (every 1m')
    loop.set('check', interval_seconds=60, times=1)
    assert loop.is_due() and loop.fire_tick().startswith('[/loop wakeup #1')
    assert loop.complete_tick('done')['message'] == '✓ Loop finished — ran 1/1 times.'


def test_the_watchdog_fires_a_heartbeat_another_viewer_resumed(cli, monkeypatch):
    """The poller stands down for a CLI running its watchdog, so the watchdog must see a resume made elsewhere."""
    import queue
    import time
    from hermes_cli import cli_loops_mixin
    from hermes_cli.gateway_automation import GatewayHeartbeatManager
    from hermes_cli.heartbeat import load_heartbeat, save_heartbeat
    from tests.waiting import wait_until
    hb = cli.cli._get_heartbeat_manager()
    hb.set('pulse', 60)
    hb.pause()  # /heartbeat pause in this CLI
    GatewayHeartbeatManager('sid-1', cli.conn).resume()  # Desktop resumes it
    state = load_heartbeat('sid-1')
    state.last_fired_at -= 120  # and an interval passes
    save_heartbeat('sid-1', state)

    cli.cli._pending_input, cli.cli._agent_running = queue.Queue(), False
    # One poll: the sleep before the tick asks the loop to exit after it.
    monkeypatch.setattr(cli_loops_mixin, 'time', SimpleNamespace(
        sleep=lambda _s: setattr(cli.cli, '_should_exit', True), time=time.time))
    cli.cli._start_heartbeat_watchdog()
    wait_until(lambda: not cli.cli._heartbeat_watchdog_started, what='the watchdog exited')
    assert [p for p in cli.cli._pending_input.queue if 'pulse' in p]


def test_goal_draft_drafts_on_the_gateway(cli, monkeypatch):
    from hermes_cli.goals import manager as goals
    from hermes_cli.gateway_automation import dispatch_goal_command
    drafted = []
    monkeypatch.setattr('hermes_cli.goals.draft_contract', lambda objective, **k: drafted.append(objective) or None)
    mgr = cli.cli._get_goal_manager()
    lines = []
    result = dispatch_goal_command(mgr, 'draft ship the API', authorize_gate=lambda: None, progress=lines.append)
    assert drafted == ['ship the API'] and ('goal', 'command') in cli.conn.calls
    assert lines == ['Drafting completion contract…']
    assert result.output.startswith('⊙ Goal set (250-turn budget): ship the API') and result.kickoff
    assert mgr.state.goal == 'ship the API'


@pytest.mark.parametrize('command, budget', [('resume', None), ('continue', None), ('continue 30', 30)])
def test_resume_and_continue_run_on_the_gateway(cli, command, budget):
    """The classic CLI's /goal resume|continue [N] reach the gateway's manager through the proxy; a bare
    form keeps the goal's own budget."""
    from hermes_cli.gateway_automation import dispatch_goal_command
    mgr = cli.cli._get_goal_manager()
    budget = budget or mgr.set('ship it').max_turns
    mgr.set('ship it')
    mgr.pause(reason='turn budget exhausted')
    result = dispatch_goal_command(mgr, command, authorize_gate=lambda: None)
    assert not result.error and result.prompt
    stored = json.loads(cli.db.state_meta.get('goal:sid-1'))
    assert (stored['status'], stored['turns_used'], stored['max_turns']) == ('active', 0, budget)


def test_due_loop_does_not_swallow_a_parked_goals_first_idle_wakeup(cli, monkeypatch):
    """The goal may first load after both its timer and the loop have come due."""
    import queue
    import time

    from hermes_cli.cli_tui_runtime_mixin import CLITuiRuntimeMixin
    from hermes_cli.goals import GoalManager
    from hermes_cli.loops import LoopManager

    viewer = cli.cli
    goal = GoalManager(session_id=viewer.session_id)
    goal.set('finish the migration')
    goal.wait_for_seconds(60)
    goal.state.waiting_until = time.time() - 1
    goal._save()
    LoopManager(session_id=viewer.session_id).set('check the queue', interval_seconds=60)

    viewer._pending_input = queue.Queue()
    viewer._check_config_mcp_changes = viewer._check_termios_drift = lambda: None
    viewer._drain_process_notifications = lambda source: None
    monkeypatch.setattr('cli._cprint', lambda *args: None)
    CLITuiRuntimeMixin._tui_idle_tick(viewer)
    assert 'finish the migration' in viewer._pending_input.get_nowait()
    assert LoopManager(session_id=viewer.session_id).state.ticks_fired == 0

    viewer._last_goal_barrier_check = viewer._last_loop_tick_check = 0.0
    CLITuiRuntimeMixin._tui_idle_tick(viewer)
    assert viewer._pending_input.empty()


@pytest.fixture
def viewer(cli, monkeypatch):
    import queue
    from unittest.mock import Mock

    from cli import HermesCLI

    viewer = HermesCLI.__new__(HermesCLI)
    viewer.session_id = cli.cli.session_id
    viewer._session_db = cli.cli._session_db
    viewer._gateway_session_open = True
    viewer._pending_input = queue.Queue()
    viewer._pending_resume_sessions = []
    viewer._typed_voice_stop = viewer.handle_bang_shell = lambda text: False
    viewer._turn_summary_begin = viewer._tui_after_turn = lambda: None
    viewer._app = Mock()
    viewer.chat = Mock()
    viewer._print_user_message_preview = Mock()
    monkeypatch.setattr('cli._cprint', lambda *args: None)

    return viewer


@pytest.mark.parametrize('gateway', [False, True], ids=['local', 'gateway'])
@pytest.mark.parametrize('change', ['clear', 'replace', 'same-text', 'pause', 'unchanged'])
def test_queued_goal_is_checked_again_before_preview_and_chat(viewer, gateway, change):
    """A second viewer can change the goal while its wakeup sits in the classic CLI queue."""
    import time

    from hermes_cli.goals import GoalManager

    if not gateway:
        viewer._session_db = None
    writer = GoalManager(session_id=viewer.session_id)
    writer.set('finish the migration')

    def queue_wakeup():
        writer.wait_for_seconds(60)
        writer.state.waiting_until = time.time() - 1
        writer._save()
        viewer._get_goal_manager().refresh()
        viewer._last_goal_barrier_check = 0.0
        viewer._maybe_resume_parked_goal()
        assert not viewer._pending_input.empty()

    queue_wakeup()
    if change == 'clear':
        writer.clear()
    elif change == 'pause':
        writer.pause()
    elif change in ('replace', 'same-text'):
        writer.set('replace the deployment' if change == 'replace' else 'finish the migration')

    queued = viewer._pending_input.get_nowait()
    viewer._tui_process_one_input(queued)
    if change != 'unchanged':
        viewer._print_user_message_preview.assert_not_called()
        viewer.chat.assert_not_called()
        if change == 'clear':
            # Identical text typed by a user is not a synthetic continuation.
            viewer._tui_process_one_input(str(queued))
            viewer.chat.assert_called_once()
        if change != 'replace':
            return
        queue_wakeup()
        viewer._tui_process_one_input(viewer._pending_input.get_nowait())

    viewer.chat.assert_called_once()
    assert viewer.chat.call_args.args[0] == writer.next_continuation_prompt()


def test_post_turn_continuation_does_not_use_cached_state_on_gateway_disconnect(cli, viewer, monkeypatch):
    from unittest.mock import Mock

    from hermes_cli.gateway_client import GatewayClientError

    monkeypatch.setattr('hermes_cli.goals.manager.judge_goal',
                        lambda *a, **k: ('continue', 'more work', False, None, False))
    viewer._get_goal_manager().set('finish the migration')
    viewer.conversation_history = [{'role': 'assistant', 'content': 'started the migration'}]
    viewer._maybe_continue_goal_after_turn()
    monkeypatch.setattr(cli.conn, 'call', Mock(side_effect=GatewayClientError('disconnected')))
    viewer._tui_process_one_input(viewer._pending_input.get_nowait())
    viewer._print_user_message_preview.assert_not_called()
    viewer.chat.assert_not_called()
