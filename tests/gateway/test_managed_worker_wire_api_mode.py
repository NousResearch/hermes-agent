"""A managed worker (every Kanban run) must build its agent on the wire protocol the provider
declares, exactly as the CLI, gateway and cron do through ``resolve_runtime_provider``.

Without an explicit ``api_mode`` the agent infers the wire from the URL alone, so a named provider
declaring ``transport: codex_responses`` on a custom host ran on ``/chat/completions``; a relay that
answers that wire with raw SSE then failed every Kanban turn as a non-JSON provider stream.
"""
import json
import threading
from types import SimpleNamespace

import pytest

from tests.gateway.test_managed_turn_contract import assignment

BASE_URL = 'http://127.0.0.1:9/v1'
NAMED = {'name': 'Relay Responses', 'api': BASE_URL, 'transport': 'codex_responses',
         'api_key_env': 'RELAY_FIXTURE_KEY', 'default_model': 'relay/model-x', 'discover_models': False}


def _run_worker(tmp_path, monkeypatch, *, provider, providers):
    from agent import managed_worker as worker
    from agent import safe_worker_policy
    frame, _ = assignment(tmp_path, monkeypatch)
    config = json.loads(frame['policy']['config_json'])
    config['providers'] = providers
    config['model'] = {'default': 'relay/model-x', 'provider': provider, 'base_url': BASE_URL}
    frame = {**frame, 'policy': {**frame['policy'], 'model': 'relay/model-x', 'config_json': json.dumps(config)}}
    monkeypatch.setenv('RELAY_FIXTURE_KEY', 'fixture-key')
    # The worker's config readers return its frozen session config; bind it the way the real
    # bootstrap does, without the pre-import guard a long-lived test process cannot satisfy.
    monkeypatch.setattr(safe_worker_policy, '_policy', safe_worker_policy._SafeWorkerPolicy(
        __import__('os').getpid(), False, False, json.dumps(config)))
    built = {}

    class Agent:
        def __init__(self, **kwargs):
            built.update(kwargs)
            self.session_prompt_tokens = self.session_completion_tokens = 0

        def run_conversation(self, text, **kwargs):
            return {'final_response': 'ok', 'completed': True}

    class Store:
        def __init__(self, *args): pass
        def get_messages_as_conversation(self, sid): return []
        def flush_token_counts(self): pass
        def finish(self): pass
        def close(self): pass

    class Controls:
        def __init__(self, *args):
            self.stopped, self.finish = threading.Event(), threading.Event()
            self.finish.set()
        def approval(self, data): pass
        def clarify(self, questions): pass

    monkeypatch.setattr(worker, 'bind_worker_policy', lambda frame: None)
    monkeypatch.setattr(worker, 'discover_profile_mcp', lambda policy: None)
    monkeypatch.setattr(worker, 'retire_agent', lambda agent: None)
    monkeypatch.setattr(worker, 'WorkerControls', Controls)
    monkeypatch.setattr('agent.runtime_session_store.WorkerRPC', lambda home: lambda *a, **k: {'owner_epoch': 1})
    monkeypatch.setattr('agent.runtime_session_store.RuntimeSessionStore', Store)
    monkeypatch.setattr('terminal_backends.process_registry.process_registry.recover_from_checkpoint', lambda: None)
    monkeypatch.setattr('run_agent.AIAgent', Agent)
    monkeypatch.setattr('agent.title_generator.wait_for_title_upgrades', lambda: None)
    worker.execute(frame, SimpleNamespace(send=lambda kind, **payload: None))
    return built


def test_named_responses_provider_reaches_the_worker_agent_as_codex_responses(tmp_path, monkeypatch):
    built = _run_worker(tmp_path, monkeypatch, provider='relay-responses', providers={'relay-responses': NAMED})
    assert built['provider'] == 'relay-responses'
    assert built.get('api_mode') == 'codex_responses'


def test_named_provider_without_declared_transport_keeps_url_inference(tmp_path, monkeypatch):
    plain = {k: v for k, v in NAMED.items() if k != 'transport'}
    built = _run_worker(tmp_path, monkeypatch, provider='relay-plain', providers={'relay-plain': plain})
    assert built.get('api_mode') in (None, 'chat_completions')


def test_wire_api_mode_never_breaks_construction_when_resolution_fails(monkeypatch):
    from gateway import session_worker_construct as construct

    def boom(**kwargs):
        raise RuntimeError('no credentials')

    monkeypatch.setattr('hermes_cli.runtime_provider.resolve_runtime_provider', boom)
    assert construct.wire_api_mode('m', 'relay-responses', BASE_URL) is None
    assert construct.wire_api_mode('m', '', BASE_URL) is None
    assert construct.wire_api_mode('m', 'auto', BASE_URL) is None


@pytest.mark.parametrize('api_mode', ['codex_responses', 'chat_completions'])
def test_agent_honours_the_worker_wire(api_mode):
    """End of the chain: the explicit wire the worker passes is the one AIAgent runs."""
    from run_agent import AIAgent
    agent = AIAgent(model='relay/model-x', provider='relay-responses', base_url=BASE_URL, api_key='fixture-key',
                    api_mode=api_mode, quiet_mode=True, skip_context_files=True, skip_memory=True,
                    enabled_toolsets=[])
    assert agent.api_mode == api_mode
