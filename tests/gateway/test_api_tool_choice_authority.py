"""``tool_choice: "none"`` under session authority: the admitted request's own choice reaches the turn
that executes it, and only that turn."""
from types import SimpleNamespace

import pytest

from gateway.session_api_turn import admit_api_turn, api_execution, prepare_api_execution
from persistence.core.errors import AuthorityRefusal


def _run_turn(owner, ref, payload):
    from gateway.run_turn_runner import TurnRunner
    from gateway.turn_context import TurnContext
    seen = []

    def run(message, *, tools_disabled=False, **kwargs):
        seen.append(tools_disabled)
        return {'final_response': 'ok'}
    turn = TurnRunner(SimpleNamespace(session_authority=None, _consume_pending_native_image_paths=lambda key: []),
                      TurnContext(message='hello', session_id=ref.session_id, session_key='api',
                                  source=SimpleNamespace(user_id='u', user_name='U', is_bot=False)))
    token = api_execution.set(prepare_api_execution(owner, ref, payload))
    try:
        turn._run_conversation_with_approval(SimpleNamespace(run_conversation=run), [], None, None, None)
    finally:
        api_execution.reset(token)
    return seen[0]


def test_admitted_choice_reaches_run_conversation_for_that_turn_only(api, owner):
    _, ref, restricted = admit_api_turn(api, session_id='no-tools', user_message='hello',
                                        conversation_history=[], tools_disabled=True)
    assert _run_turn(owner, ref, restricted['payload']) is True
    # The session keeps the request's settings for its payload-less internal turns: those keep their tools.
    assert _run_turn(owner, ref, {'text': 'internal'}) is False
    _, ref, plain = admit_api_turn(api, session_id='no-tools', user_message='again', conversation_history=[])
    assert _run_turn(owner, ref, plain['payload']) is False


def test_other_requests_keep_their_stored_shape(api):
    """The setting is written only when asked for, so the retry identity of every other request is unchanged."""
    _, _, row = admit_api_turn(api, session_id='plain', user_message='hello', conversation_history=[],
                               tools_disabled=False)
    assert 'tools_disabled' not in row['payload']['api_turn_v1']['settings']


def test_a_retry_that_changes_the_choice_is_a_conflict_not_a_second_run(api):
    kwargs = dict(session_id='retry', user_message='hello', conversation_history=[], request_id='chat:retry-1')
    _, _, first = admit_api_turn(api, **kwargs, tools_disabled=True)
    _, _, again = admit_api_turn(api, **kwargs, tools_disabled=True)
    assert again['admission_id'] == first['admission_id']
    with pytest.raises(AuthorityRefusal) as refused:
        admit_api_turn(api, **kwargs)
    assert refused.value.reason == 'admission_conflict'


@pytest.mark.asyncio
async def test_run_agent_hands_the_choice_to_the_admission(api, monkeypatch):
    """``_run_agent`` under session authority admits the turn instead of running it: the choice goes along."""
    seen = []

    async def admit(adapter, **kwargs):
        seen.append(kwargs.get('tools_disabled'))
        return {'final_response': 'ok'}, {}
    monkeypatch.setattr('gateway.session_api_turn.run_api_turn', admit)
    await api._run_agent(user_message='hello', conversation_history=[], session_id='hand-over', tools_disabled=True)
    await api._run_agent(user_message='hello', conversation_history=[], session_id='hand-over')
    assert seen == [True, False]
