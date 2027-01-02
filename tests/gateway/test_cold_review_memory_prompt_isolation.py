"""#51797: a review of a stored chat keeps the chat's own choice about showing saved memory."""
import contextlib
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("isolated", [False, True])
@pytest.mark.parametrize("owner", [False, True])
def test_cold_review_inherits_session_policy(tmp_path, monkeypatch, isolated, owner):
    from gateway import session_cold_review as cold
    from gateway.session_policy import build_policy
    import run_agent

    policy = build_policy({'cwd': str(tmp_path), 'model': 'fixture', 'provider': 'custom',
                           'base_url': 'http://127.0.0.1:9/v1', 'ignore_rules': isolated,
                           'toolsets': ['memory', 'file']}, {})
    captured = {}
    monkeypatch.setattr(run_agent, 'AIAgent',
                        lambda **kw: captured.update(kw) or SimpleNamespace(release_clients=lambda: None))
    monkeypatch.setattr('gateway.session_policy.policy_for_source', lambda *_a: policy)
    monkeypatch.setattr('gateway.session_policy.policy_scope', lambda *_a, **_k: contextlib.nullcontext())
    monkeypatch.setattr('gateway.session_policy.policy_turn_toolsets', lambda *_a: ['memory', 'file'])
    monkeypatch.setattr('gateway.session_authorities.active_authority', lambda _runner: None)
    monkeypatch.setattr('gateway.session_worker_construct.session_routing', lambda *_a: {})
    monkeypatch.setattr('gateway.session_worker_construct.session_prefill', lambda *_a: None)
    runner = SimpleNamespace(
        _peek_session_state=lambda _key: None,
        _resolve_turn_toolsets=lambda *_a: (['memory', 'file'], None),
        _resolve_session_agent_runtime=lambda **_k: ('fixture', {}),
        _resolve_turn_agent_config=lambda *_a, **_k: {'model': 'fixture', 'runtime': {}},
        _resolve_session_reasoning_config=lambda **_k: None,
        _resolve_session_service_tier=lambda **_k: None,
        _refresh_fallback_model=lambda: None)
    source = SimpleNamespace(chat_id='chat')
    runner._daybreak_surface = lambda origin: origin is source and owner
    with cold.cold_review_parent(runner, source, 'key', 'session') as parent:
        assert parent.daybreak_surface is owner
        assert captured['skip_memory_prompt'] is isolated
        assert 'memory' in captured['enabled_toolsets']
