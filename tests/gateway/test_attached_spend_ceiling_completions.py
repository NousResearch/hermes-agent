"""A `chat -q --max-budget-usd` run's limit covers the turns the gateway admits while it is attached.

A background process's exit (or an async delegation's result) is admitted by the gateway, not by the
one-shot client, so its row carries no ``spend_ceiling``: it used to run with no limit at all while
the budgeted run was still attached. It now runs under that run's limit and spend so far; once the
run detaches, a later completion or another viewer's resume never inherits it.
"""
import pytest

from gateway.session_contract import Submission
from persistence_assembly import close_stores_under
from tests.gateway.test_session_end_delegations import _PROCESS, _deliver, _local
from tests.gateway.test_unviewed_completion_notes import _process_event, _target
from agent.subagents import background as delegation


@pytest.fixture(autouse=True)
def _no_delegations():
    delegation._reset_for_tests()
    yield
    delegation._reset_for_tests()


def _bound_ceilings(runner):
    from gateway.session_cli_turn import cli_turn
    seen = []

    async def handle(event):
        seen.append((event.text, cli_turn(event.message_id).get('spend_ceiling')))
        return 'ok'
    runner._handle_message = handle
    return seen


@pytest.mark.asyncio
async def test_completion_turn_runs_under_the_attached_runs_ceiling_only(tmp_path, monkeypatch):
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        seen = _bound_ceilings(runner)
        snapshot = await authority.attach(actor, ref)
        ceiling = {'usd': 1.0, 'require_pricing': True, 'spent_usd': 0.25, 'unmetered': False}
        await authority.submit(actor, Submission('oneshot-1', ref, {'text': 'Q', 'finite': True,
                                                                   'spend_ceiling': ceiling}, 'queue'))
        await authority._drain(ref)
        evt = _process_event(authority, ref, target, 'proc_attached')
        assert await runner._deliver_completion_notification('[finished] RESULT_proc_attached', evt) is True
        await authority._drain(ref)
        assert seen[0] == ('Q', ceiling)
        assert seen[1][0].startswith('[finished] RESULT_proc_attached')
        assert seen[1][1] == ceiling, 'the gateway-admitted completion ran under the attached run\'s limit'

        await authority.detach(actor, snapshot.subscription_id)
        evt = _process_event(authority, ref, target, 'proc_after')
        assert await runner._deliver_completion_notification('[finished] RESULT_proc_after', evt) is True
        await authority._drain(ref)
        assert seen[2][0].startswith('[finished] RESULT_proc_after') and seen[2][1] is None, 'no leak once detached'

        await authority.attach(actor, ref)  # a separate plain resume carries no flags of its own
        await authority.submit(actor, Submission('resume-1', ref, {'text': 'R'}, 'queue'))
        evt = _process_event(authority, ref, target, 'proc_resumed')
        assert await runner._deliver_completion_notification('[finished] RESULT_proc_resumed', evt) is True
        await authority._drain(ref)
        assert [c for _t, c in seen[3:]] == [None, None]
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


def _spending_turns(runner, spends):
    """Each turn commits the result TurnRunner records for a ceilinged classic-CLI turn: the invocation's
    running ``spend_ceiling`` tally (``agent/spend_ceiling.tally``), here *spends* in order; ``None``
    raises after the model was called (no result ever reaches settlement)."""
    from gateway.session_cli_turn import cli_turn
    from gateway.session_results import execution_result
    seen = []

    async def handle(event):
        bound = cli_turn(event.message_id).get('spend_ceiling')
        seen.append((event.text, bound))
        spent = spends.pop(0)
        if spent is None:
            raise RuntimeError('turn crashed after a model call')
        report = {'ceiling_usd': bound['usd'], 'estimated_usd': spent, 'model_calls': 1,
                  'cost_status': 'estimated'} if bound else None
        execution_result.get()['result'] = {'final_response': 'ok', 'messages': [], 'api_calls': 1,
                                            **({'spend_ceiling': report} if report else {})}
        return 'ok'
    runner._handle_message = handle
    return seen


@pytest.mark.asyncio
async def test_completion_spend_flows_back_into_the_attached_runs_balance_after_settlement(tmp_path, monkeypatch):
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        seen = _spending_turns(runner, [0.25, 0.6, 0.7, None, 0.9])
        await authority.attach(actor, ref)
        ceiling = {'usd': 1.0, 'require_pricing': True, 'spent_usd': 0.0, 'unmetered': False}
        await authority.submit(actor, Submission('q-1', ref, {'text': 'Q', 'finite': True, 'spend_ceiling': ceiling}, 'queue'))
        await authority._drain(ref)
        evt = _process_event(authority, ref, target, 'proc_spend')
        assert await runner._deliver_completion_notification('[finished] RESULT_proc_spend', evt) is True
        await authority._drain(ref)
        assert authority.pending_results == {}, 'settlement already took the results'
        assert seen[1][1]['spent_usd'] == 0.25, 'the completion continued the run\'s own spend'
        # The client only knows its own turn's tally (0.25): the gateway carries the completion's spend.
        stale = {**ceiling, 'spent_usd': 0.25}
        await authority.submit(actor, Submission('q-2', ref, {'text': 'Q2', 'finite': True, 'spend_ceiling': stale}, 'queue'))
        await authority._drain(ref)
        assert seen[2] == ('Q2', {**ceiling, 'spent_usd': 0.6})

        evt = _process_event(authority, ref, target, 'proc_crash')  # no result: spend unknown
        assert await runner._deliver_completion_notification('[finished] RESULT_proc_crash', evt) is True
        await authority._drain(ref)
        await authority.submit(actor, Submission('q-3', ref, {'text': 'Q3', 'finite': True, 'spend_ceiling': stale}, 'queue'))
        await authority._drain(ref)
        assert seen[4] == ('Q3', {**ceiling, 'spent_usd': 0.7, 'unmetered': True}), '--require-pricing kept'
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_unrelated_automation_and_a_second_budgeted_viewer_never_share_a_balance(tmp_path, monkeypatch):
    from gateway.session_contract import SessionActor
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        seen = _spending_turns(runner, [0.1, 0.2, 0.0, 0.5])
        other = SessionActor(actor.subject, actor.profile_id, actor.capabilities, 'second-client')
        await authority.attach(actor, ref)
        await authority.attach(other, ref)
        mine = {'usd': 1.0, 'require_pricing': False, 'spent_usd': 0.0, 'unmetered': False}
        theirs = {'usd': 2.0, 'require_pricing': True, 'spent_usd': 0.0, 'unmetered': False}
        await authority.submit(actor, Submission('a-1', ref, {'text': 'A', 'finite': True, 'spend_ceiling': mine}, 'queue'))
        await authority.submit(other, Submission('b-1', ref, {'text': 'B', 'finite': True, 'spend_ceiling': theirs}, 'queue'))
        await authority._drain(ref)
        await _deliver(runner, authority, ref, _PROCESS)  # a producer turn that resumes nothing (plugin-injection shape)
        await authority._drain(ref)
        assert seen[2][1] is None, 'only completions run under an attached run\'s limit'
        evt = _process_event(authority, ref, target, 'proc_shared')
        assert await runner._deliver_completion_notification('[finished] RESULT_proc_shared', evt) is True
        await authority._drain(ref)
        assert seen[3][1] == {**mine, 'spent_usd': 0.1}, 'an unattributable completion runs under the tightest limit'
        await authority.submit(actor, Submission('a-2', ref, {'text': 'A2', 'finite': True, 'spend_ceiling': {**mine, 'spent_usd': 0.1}}, 'queue'))
        await authority.submit(other, Submission('b-2', ref, {'text': 'B2', 'finite': True, 'spend_ceiling': {**theirs, 'spent_usd': 0.2}}, 'queue'))
        seen_tail = _bound_ceilings(runner)
        await authority._drain(ref)
        assert [c['spent_usd'] for _t, c in seen_tail] == [0.1, 0.2], 'neither viewer is charged the other\'s spend'
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)
