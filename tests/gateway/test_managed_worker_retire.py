"""A managed worker's turn-final memory work drains before the provider shuts down."""


def test_retire_agent_flushes_pending_memory_before_shutdown():
    from agent.managed_worker import retire_agent

    calls = []

    class Manager:
        def flush_pending(self, timeout=None):
            calls.append('flush')
            return True

    class Agent:
        _memory_manager = Manager()
        _session_messages = [{'role': 'user', 'content': 'hi'}]

        def shutdown_memory_provider(self, messages):
            assert messages == self._session_messages
            calls.append('shutdown')

        def release_clients(self):
            calls.append('release')

    retire_agent(Agent())
    assert calls == ['flush', 'shutdown', 'release']
