"""The durable API path keeps memory identity separate from the transcript route."""

from types import SimpleNamespace

import pytest

from gateway.run_turn_runner import TurnRunner
from gateway.session_api_turn import admit_api_turn, api_execution, prepare_api_execution
from gateway.session_ingress import execute_admission
from gateway.session_results import execution_result
from gateway.turn_context import TurnContext
from tests.gateway.session_claims import claim
from tests.gateway.test_agent_cache import _make_runner


@pytest.mark.asyncio
async def test_declared_memory_scope_reaches_agent_across_transcripts(api, owner):
    seen = []
    owner.runner._prefill_messages = []
    owner.runner._refresh_fallback_model = lambda: None

    async def handle(event):
        live = owner.sessions[event.source.chat_id]
        ctx = TurnContext(source=event.source, session_id=event.source.chat_id, session_key=live.route,
                          user_config={}, AIAgent=lambda **kwargs: seen.append(
                              (kwargs['session_id'], kwargs['gateway_session_key'])))
        TurnRunner(owner.runner, ctx)._build_fresh_agent(
            {'model': 'test', 'runtime': {}}, 'api_server', None, 1, None, {}, False)
        execution_result.get()['result'] = {'final_response': 'ok'}
        return 'ok'

    owner.runner._handle_message = handle
    requests = [('a-first', 'channel-a'), ('b-first', 'channel-b'), ('a-fresh', 'channel-a'), ('no-key', None)]
    for session_id, key in requests:
        _, ref, row = admit_api_turn(api, session_id=session_id, gateway_session_key=key,
                                     user_message='hello', conversation_history=[])
        await execute_admission(owner, ref, claim(owner, ref, row))

    assert seen == [*requests[:3], ('no-key', owner.sessions['no-key'].route)]


def test_cached_agent_is_reused_only_for_the_same_memory_scope(api, owner):
    runner = _make_runner()
    runner._prefill_messages = []
    runner._refresh_fallback_model = lambda: None
    runner._apply_fallback_chain_to_agent = lambda *_: None
    runner._idle_compact_after_for_source = lambda *_: 0
    runner._release_evicted_agent_soft = lambda *_: None
    route = {'model': 'test', 'runtime': {}}
    seen = []

    for key in ('channel-a', 'channel-a', 'channel-b', None):
        _, ref, row = admit_api_turn(api, session_id='shared', gateway_session_key=key,
                                     user_message='hello', conversation_history=[])
        live = owner.sessions[ref.session_id]
        ctx = TurnContext(source=live.source, session_id=ref.session_id, session_key=live.route,
                          user_config={}, AIAgent=SimpleNamespace)
        token = api_execution.set(prepare_api_execution(owner, ref, row['payload']))
        try:
            agent, reused = TurnRunner(runner, ctx)._resolve_turn_agent(route, 'api_server', '', 1, None, {})
        finally:
            api_execution.reset(token)
        seen.append((agent.gateway_session_key, reused))

    assert seen == [('channel-a', False), ('channel-a', True), ('channel-b', False),
                    (owner.sessions['shared'].route, False)]
