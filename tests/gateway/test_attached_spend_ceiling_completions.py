"""A `chat -q --max-budget-usd` run's limit covers the turns the gateway admits while it is attached.

A background process's exit (or an async delegation's result) is admitted by the gateway, not by the
one-shot client, so its row carries no ``spend_ceiling``: it used to run with no limit at all while
the budgeted run was still attached. It now runs under that run's limit and spend so far; once the
run detaches, a later completion or another viewer's resume never inherits it.
"""
import pytest

from gateway.session_contract import Submission
from persistence_assembly import close_stores_under
from tests.gateway.test_session_end_delegations import _local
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
