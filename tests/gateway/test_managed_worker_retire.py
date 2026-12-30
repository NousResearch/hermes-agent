"""A managed worker's turn-final memory work drains before the provider shuts down."""

from unittest.mock import Mock, call


def test_retire_agent_flushes_pending_memory_before_shutdown():
    from agent.managed_worker import retire_agent
    from run_agent import AIAgent

    engine = Mock()
    history = []
    for text in ('hi', 'again'):
        history.extend([{'role': 'user', 'content': text}, {'role': 'assistant', 'content': 'ok'}])
        agent = object.__new__(AIAgent)
        agent.session_id = 'live-session'
        agent.context_compressor = engine
        agent._session_messages = list(history)
        calls = Mock()
        agent._memory_manager = calls.manager
        agent.release_clients = calls.release

        retire_agent(agent)

        assert calls.method_calls == [
            call.manager.flush_pending(timeout=10),
            call.manager.claim_teardown(session_end=True),
            call.manager.on_session_end(history),
            call.manager.shutdown_all(),
            call.release(),
        ]
    engine.on_session_end.assert_not_called()
