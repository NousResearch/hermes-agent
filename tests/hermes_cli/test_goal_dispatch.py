"""Every goal surface applies the same commands to real persisted state."""
import asyncio
import os
import queue
from types import SimpleNamespace

import pytest

from hermes_cli.goals import manager as goals
def _surface(surface, mgr, monkeypatch, prompts=None):
    prompts = prompts if prompts is not None else []
    if surface == "cli":
        from hermes_cli.cli_commands_mixin import CLICommandsMixin
        cli = object.__new__(CLICommandsMixin)
        cli._get_goal_manager = lambda: mgr
        cli._pending_input = queue.Queue()
        cli.conversation_history = []
        def execute(arg):
            cli._handle_goal_command('/goal ' + arg)
            while not cli._pending_input.empty():
                prompts.append(cli._pending_input.get_nowait())
        return execute
    if surface == "gateway":
        from gateway.run_busy import GatewayBusySessionMixin
        from gateway.slash_commands_goals import GatewayGoalCommandsMixin

        class Runner(GatewayBusySessionMixin, GatewayGoalCommandsMixin):
            pass

        runner = object.__new__(Runner)
        async def manager(event):
            return mgr, None
        async def execute(fn, *args):
            return fn(*args)
        runner._get_goal_manager_for_event = manager
        runner._run_in_executor_with_context = execute
        runner._adapter_and_key_for = lambda event: (None, None)
        runner._enqueue_goal_turn = lambda event, text, **kwargs: prompts.append(text)
        runner._resume_caller_is_admin = lambda source: True
        def execute(arg):
            event = SimpleNamespace(get_command_args=lambda: arg, source=None)
            if arg == 'show':
                return asyncio.run(runner._busy_goal_command(event, mgr.session_id, None))
            return asyncio.run(runner._handle_goal_command(event))
        return execute
    from tui_gateway import server
    server._sessions[mgr.session_id] = {'session_key': mgr.session_id}
    def execute(arg):
        result = server._methods['command.dispatch'](1, {
            'session_id': mgr.session_id, 'name': 'goal', 'arg': arg})
        if result.get('result', {}).get('type') == 'send':
            prompts.append(result['result']['message'])
        return result
    return execute


@pytest.mark.parametrize('surface', ['gateway', 'tui'])
@pytest.mark.parametrize('command', [
    'show', 'draft', 'draft build it', 'drafting docs', 'wait', 'wait nope',
    'wait {pid} build', 'unwait', 'gate add true', 'gate remove 1',
    'gate clear', 'gate list', 'pause', 'resume', 'continue 30', 'clear', 'stop', 'done', 'cancel',
    'build it\nverify: test passes', 'status', '', 'edit reworded', 'edit',
])
def test_surface_goal_state_matches_cli(surface, command, monkeypatch):
    monkeypatch.setattr('hermes_cli.goals.draft_contract', lambda objective: goals.GoalContract())
    goals._DB_CACHE.clear()
    command = command.format(pid=os.getpid())
    snapshots = []
    for name in ('cli', surface):
        mgr = goals.GoalManager(session_id=name + '-parity-' + surface)
        mgr.set('original objective')
        mgr.add_gate('original gate')
        mgr.wait_on(os.getpid(), reason='existing barrier')
        result = _surface(name, mgr, monkeypatch)(command)
        if name == 'gateway' and command == 'show':
            assert mgr.state.goal in result
        state = goals.load_goal(mgr.session_id)
        if state:
            from dataclasses import asdict
            state = asdict(state)
            # Compare whether a resume happened, not its wall-clock instant across two runs.
            state['resumed_at'] = state['resumed_at'] > 0
            state['edited_round_key'] = bool(state['edited_round_key'])  # a digest over created_at
            for key in ('created_at', 'updated_at', 'waiting_since'):
                state.pop(key, None)
        snapshots.append(state)
    assert snapshots[0] == snapshots[1]


@pytest.mark.parametrize('surface', ['cli', 'gateway', 'tui'])
@pytest.mark.parametrize('draft_result', ['contract', 'unavailable', 'error'])
def test_drafts_start_work_but_inspection_and_literal_prefixes_do_not_draft(
    surface, draft_result, monkeypatch,
):
    calls = []
    def draft(objective):
        calls.append(objective)
        if draft_result == 'error':
            raise RuntimeError('aux offline')
        return goals.GoalContract(verification='tests pass') if draft_result == 'contract' else None
    monkeypatch.setattr('hermes_cli.goals.draft_contract', draft)
    goals._DB_CACHE.clear()
    mgr = goals.GoalManager(session_id='draft-' + surface)
    prompts = []
    execute = _surface(surface, mgr, monkeypatch, prompts)
    execute('draft build it')
    state = goals.load_goal(mgr.session_id)
    assert state.goal == 'build it'
    assert state.has_contract() == (draft_result == 'contract')
    assert calls == ['build it']
    assert prompts == ['build it']
    execute('show')
    execute('draft')
    execute('wait invalid')
    assert goals.load_goal(mgr.session_id).goal == 'build it'
    assert prompts == ['build it']
    execute('drafting docs')
    assert goals.load_goal(mgr.session_id).goal == 'drafting docs'
    assert calls == ['build it']
    assert prompts[-1] == 'drafting docs'


def _dispatch(mgr, arg):
    from hermes_cli.goal_command import dispatch_goal_command
    return dispatch_goal_command(mgr, arg, authorize_gate=lambda: None)


@pytest.mark.parametrize('command, paused, status', [
    ('resume last goal', False, 'active'), ('continue the work', True, 'active'),
    ('pause for now', False, 'paused'), ('status please', False, 'active'),
])
def test_control_verb_with_trailing_words_never_replaces_the_goal(command, paused, status):
    goals._DB_CACHE.clear()
    mgr = goals.GoalManager(session_id='verb-wins-' + command.replace(' ', '-'))
    mgr.set('original objective')
    if paused:
        mgr.pause(reason='user-paused')
    from hermes_cli.goal_command import is_goal_control
    assert is_goal_control(command)  # gateway busy path dispatches instead of rejecting
    result = _dispatch(mgr, command)
    state = goals.load_goal(mgr.session_id)
    assert (state.goal, state.status) == ('original objective', status)
    assert f"(ignored {command.split(' ', 1)[1]!r}" in result.output



@pytest.mark.parametrize('command', ['resume', 'unpause', 'continue'])
def test_manual_resume_keeps_progress_and_reports_remaining_turns(command):
    goals._DB_CACHE.clear()
    mgr = goals.GoalManager(session_id='manual-' + command)
    mgr.set('ship the feature', max_turns=10)
    mgr.state.turns_used = 4
    _dispatch(mgr, 'pause')
    paused = goals.load_goal(mgr.session_id)
    result = _dispatch(goals.GoalManager(mgr.session_id), command)
    resumed = goals.load_goal(mgr.session_id)
    assert (resumed.status, resumed.turns_used, resumed.max_turns) == ('active', 4, 10)
    assert result.prompt and '6 more turns' in result.output
    assert resumed.round > paused.round  # invalidate stale work even without a budget reset

    _dispatch(goals.GoalManager(mgr.session_id), 'pause')
    result = _dispatch(goals.GoalManager(mgr.session_id), command + ' 3')
    renewed = goals.load_goal(mgr.session_id)
    assert (renewed.turns_used, renewed.max_turns) == (0, 3)
    assert result.prompt and '3 more turns' in result.output


def test_continue_gives_a_budget_spent_goal_another_round(monkeypatch):
    """A goal that used its whole budget pauses; /goal continue [N] runs it N more turns (default: its budget)."""
    monkeypatch.setattr(goals, 'judge_goal', lambda *a, **k: ('continue', 'not yet', False, None, False))
    goals._DB_CACHE.clear()
    mgr = goals.GoalManager(session_id='continue-budget', default_max_turns=2)
    mgr.set('ship the feature')
    for _ in range(2):
        decision = mgr.evaluate_after_turn('worked on it')
    assert mgr.state.status == 'paused' and '/goal continue for 2 more turns' in decision['message']
    assert '/goal continue for 2 more turns' in mgr.status_line()
    result = _dispatch(mgr, 'continue')
    state = goals.load_goal(mgr.session_id)
    assert (state.status, state.turns_used, state.max_turns) == ('active', 0, 2)
    assert result.prompt and '2 more turns' in result.output
    mgr.pause(reason='user-paused')
    for bad in ('continue 0', 'continue -1', 'resume +5000'):
        assert _dispatch(mgr, bad).error and goals.load_goal(mgr.session_id).status == 'paused'
    _dispatch(mgr, 'continue 30')
    state = goals.load_goal(mgr.session_id)
    assert (state.goal, state.status, state.max_turns) == ('ship the feature', 'active', 30)


def test_a_judge_that_read_the_previous_round_never_saves_over_a_continue(monkeypatch):
    """A slow post-turn judge must not undo a /goal continue N sent while it ran (same goal, new round)."""
    goals._DB_CACHE.clear()
    judging = goals.GoalManager(session_id='continue-race')
    judging.set('ship the feature')
    with judging.unless_replaced():
        _dispatch(goals.GoalManager(session_id='continue-race'), 'continue 5')
        judging.state.turns_used += 1
        judging._save()
    assert judging.superseded
    assert goals.load_goal('continue-race').max_turns == 5


def test_double_dash_sets_control_word_goal_and_announces_the_replace():
    goals._DB_CACHE.clear()
    mgr = goals.GoalManager(session_id='verb-escape')
    mgr.set('original objective')
    result = _dispatch(mgr, '-- pause the nightly cron')
    assert goals.load_goal(mgr.session_id).goal == 'pause the nightly cron'
    assert 'was: original objective' in result.output
    mgr.clear()
    fresh = goals.GoalManager(session_id=mgr.session_id)  # gateway/TUI reload per command
    assert 'replaced' not in _dispatch(fresh, 'fresh objective').output
    _dispatch(fresh, '--dry-run the migration')
    assert goals.load_goal(mgr.session_id).goal == '--dry-run the migration'


@pytest.mark.parametrize('command', ['cancel', 'Cancel', 'STOP'])
def test_cancel_and_any_case_stop_clear_the_goal_instead_of_replacing_it(command):
    goals._DB_CACHE.clear()
    mgr = goals.GoalManager(session_id='cancel-' + command)
    mgr.set('original objective')
    result = _dispatch(mgr, command)
    state = goals.load_goal(mgr.session_id)
    assert not result.kickoff and (state.goal, state.status) == ('original objective', 'cleared')


def test_edit_rewords_goal_in_place_keeping_progress():
    goals._DB_CACHE.clear()
    mgr = goals.GoalManager(session_id='edit-in-place')
    mgr.set('ship the parser', contract=goals.GoalContract(verification='pytest passes'))
    mgr.add_subgoal('keep the CLI flags')
    mgr.add_gate('true')
    mgr.state.turns_used = 4
    mgr.pause(reason='user-paused')
    from hermes_cli.goal_command import is_goal_control
    assert is_goal_control('edit ship the parser and the lexer')  # allowed mid-run on the gateway
    result = _dispatch(goals.GoalManager(session_id=mgr.session_id), 'edit ship the parser and the lexer')
    state = goals.load_goal(mgr.session_id)
    assert (state.goal, state.status, state.turns_used) == ('ship the parser and the lexer', 'paused', 4)
    assert state.subgoals == ['keep the CLI flags'] and len(state.gates) == 1
    assert state.contract.verification == 'pytest passes'
    assert 'was: ship the parser' in result.output
    _dispatch(goals.GoalManager(session_id=mgr.session_id), 'edit lexer only\nverify: lexer tests pass')
    assert goals.load_goal(mgr.session_id).contract.verification == 'lexer tests pass'
    # Contract lines alone keep the objective; results proven against the old contract are dropped with it.
    proven = goals.GoalManager(session_id=mgr.session_id)
    proven.state.evidence = {'keep the CLI flags': ['done', 'flags ok']}
    proven._save()
    only_contract = _dispatch(goals.GoalManager(session_id=mgr.session_id), 'edit verify: npm test')
    state = goals.load_goal(mgr.session_id)
    assert (state.goal, state.contract.verification, state.evidence) == ('lexer only', 'npm test', {})
    assert 'lexer only' in only_contract.output
    mgr.clear()
    fresh = goals.GoalManager(session_id=mgr.session_id)
    assert _dispatch(fresh, 'edit something').error and goals.load_goal(mgr.session_id).status == 'cleared'


def test_edit_while_the_judge_runs_survives_and_keeps_the_loop_going(monkeypatch):
    """A verdict on the old objective must neither overwrite nor finish the edited goal, contract included."""
    goals._DB_CACHE.clear()
    mgr = goals.GoalManager(session_id='edit-during-judge')
    mgr.set('ship the parser')
    mgr.state.evidence = {'ship the parser': ['done', 'parser shipped']}

    def judge(*_args, **_kwargs):
        edited = _dispatch(goals.GoalManager(session_id=mgr.session_id), 'edit ship the lexer\nverify: lexer tests pass')
        assert not edited.error
        return 'done', 'parser shipped', False, None, False

    monkeypatch.setattr('hermes_cli.goals.manager.judge_goal', judge)
    with mgr.unless_replaced():
        decision = mgr.evaluate_after_turn('parser shipped')
        decision = mgr.continue_after_edit(decision) or decision
    state = goals.load_goal(mgr.session_id)
    assert (state.goal, state.status, state.turns_used) == ('ship the lexer', 'active', 1)
    assert state.contract.verification == 'lexer tests pass'
    assert decision['should_continue'] and 'ship the lexer' in decision['continuation_prompt']
