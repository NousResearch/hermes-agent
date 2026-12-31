"""The classic CLI's /goal, /loop, /heartbeat managers on a gateway session are proxies over
``session.automation``: no local GoalManager (so no read-write state.db in the CLI pid, no judge model
call), main's read helpers run on the mirrored state, and manager refusals keep main's exceptions."""
import json
import queue
import shlex
import threading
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

    def call_until(self, method, wake, **params):
        """The call on a socket of its own: waited for until *wake* (Ctrl+C), whatever it takes."""
        from hermes_cli.gateway_connection import CallStopped
        answer = []

        def run():
            answer.append(_Conn.call(self, method, **params))
            wake.set()
        self.command = threading.Thread(target=run, daemon=True)
        self.command.start()
        wake.wait()
        if not answer:
            raise CallStopped(method)
        return answer[0]


class _SlowChecks(_Conn):
    """Every gate or judge outlasts the ordinary answer deadline, and still ends on the gateway."""

    def call(self, method, **params):
        from hermes_cli.gateway_client import NO_ANSWER, GatewayClientError
        reply = super().call(method, **params)
        if params['call'] in ('evaluate_after_turn', 'complete_tick', 'command'):
            raise GatewayClientError(NO_ANSWER)
        return reply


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


def test_a_check_longer_than_an_rpc_answer_still_decides_the_next_round_once(cli, monkeypatch):
    cli.cli._session_db.connection = conn = _SlowChecks()
    cli.cli._pending_input, cli.cli._last_assistant_response_text = queue.Queue(), lambda: 'built'
    goal = cli.cli._get_goal_manager()
    goal.set('build the site')
    goal.add_gate('exit 1')
    cli.cli._maybe_continue_goal_after_turn()
    assert [str(item).partition('\n')[0] for item in cli.cli._pending_input.queue] == [
        '[Continuing toward your standing goal — a quality gate failed]']
    assert conn.calls.count(('goal', 'evaluate_after_turn')) == 1

    goal.clear()
    monkeypatch.setattr('hermes_cli.goals.judge_goal', lambda *a, **k: ('done', 'it is green', False, None, False))
    loop = cli.cli._get_loop_manager()
    loop.set('check the build', interval_seconds=60, until='it is green')
    loop.fire_tick()
    cli.cli._maybe_complete_loop_tick_after_turn()
    assert loop.state.status == 'done'


@pytest.mark.platforms('posix')
def test_ctrl_c_during_a_gate_pauses_the_goal_and_ends_the_gate(cli, tmp_path):
    from hermes_cli.gateway_connection import stop_newest_wait
    from tests.waiting import wait_until
    viewer, started = cli.cli, tmp_path / 'started'
    viewer._pending_input, viewer._last_assistant_response_text = queue.Queue(), lambda: 'built'
    goal = viewer._get_goal_manager()
    goal.set('build the site')
    goal.add_gate(f'touch {shlex.quote(str(started))}; sleep 250; true')
    turn_end = threading.Thread(target=viewer._maybe_continue_goal_after_turn, daemon=True)
    turn_end.start()
    wait_until(started.exists, timeout=30, what='the gate to start')
    assert stop_newest_wait(viewer), 'Ctrl+C found no wait to stop: it would have closed the CLI'
    turn_end.join(30)
    assert not turn_end.is_alive() and viewer._pending_input.empty()
    cli.conn.command.join(30)
    assert not cli.conn.command.is_alive(), 'the gate outlived the goal it was checking'
    stored = json.loads(cli.db.state_meta.get('goal:sid-1'))
    assert (stored['status'], stored['paused_reason']) == ('paused', 'user-interrupted (Ctrl+C)')


def test_cli_queue_answers_only_the_question_that_was_already_pending(cli, monkeypatch):
    import queue
    from hermes_cli.goals import manager as goals

    viewer = cli.cli
    viewer._pending_input, viewer._agent_running = queue.Queue(), False
    viewer._expand_paste_references = str
    viewer._last_assistant_response_text = lambda: "OK"
    mgr = viewer._get_goal_manager()
    mgr.set("publish")
    viewer._queue_enqueue("yes")
    old = viewer._pending_input.get_nowait()
    # The CLI mirror can still say active: a different viewer paused the goal.
    goals.GoalManager(viewer.session_id)._pause_state(goals.NEEDS_USER_PAUSE_PREFIX + "publish?")
    evidence = []

    def judge(goal, reply):
        evidence.append(reply)
        return "continue", "wait", False, None, False

    monkeypatch.setattr(goals, "judge_goal", judge)
    viewer._maybe_continue_goal_after_turn(user_message=old)
    viewer._queue_enqueue("not yet")
    viewer._maybe_continue_goal_after_turn(user_message=viewer._pending_input.get_nowait())
    assert evidence == ["User's reply:\nnot yet"]


def test_cli_queued_goal_respects_pause_and_does_not_swallow_matching_user_text(cli, monkeypatch):
    import queue
    from hermes_cli.goals import manager as goals
    from hermes_cli.cli_process_notifications import CLIProcessNotificationsMixin

    viewer = cli.cli
    viewer._pending_input = queue.Queue()
    viewer._last_assistant_response_text = lambda: "not finished"
    mgr = viewer._get_goal_manager()
    mgr.set("finish the report")
    other = goals.GoalManager(viewer.session_id)
    monkeypatch.setattr(goals, "judge_goal", lambda *a, **k: ("continue", "next", False, None, False))
    viewer._pending_input.put("/goal pause")
    viewer._maybe_continue_goal_after_turn()
    assert viewer._pending_input.get_nowait() == "/goal pause"
    other.pause()
    reminder = viewer._pending_input.get_nowait()
    unwrap = CLIProcessNotificationsMixin._tui_unwrap_input
    assert not unwrap(viewer, reminder)[0]
    assert unwrap(viewer, str(reminder))[0] == reminder

    mgr.resume()
    def clear_during_judgment(*args, **kwargs):
        goals.GoalManager(viewer.session_id).clear()
        return "continue", "obsolete", False, None, False
    monkeypatch.setattr(goals, "judge_goal", clear_during_judgment)
    assert not mgr.evaluate_after_turn("progress")["should_continue"]
    assert not mgr.is_active()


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
