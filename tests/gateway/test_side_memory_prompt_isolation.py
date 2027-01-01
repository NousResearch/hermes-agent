"""#51797: local side-agent construction keeps automatic memory isolation separate from tools."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.mark.parametrize("isolated", [False, True])
def test_side_agent_inherits_memory_prompt_isolation(tmp_path, monkeypatch, isolated):
    from gateway import session_tui_side
    from gateway.session_policy import build_policy
    import run_agent

    policy = build_policy({'cwd': str(tmp_path), 'model': 'fixture', 'provider': 'custom',
                           'base_url': 'http://127.0.0.1:9/v1', 'ignore_rules': isolated,
                           'toolsets': ['memory', 'file']}, {})
    runner = SimpleNamespace(_peek_session_state=lambda route: None)
    authority = SimpleNamespace(profile_id=str(tmp_path), runner=runner, persistence=None)
    live = SimpleNamespace(route='side-fixture')
    monkeypatch.setattr(session_tui_side, '_resolve_runtime', lambda *a: ('fixture', {}))
    monkeypatch.setattr('gateway.session_worker_construct.session_routing', lambda *a: {})
    captured = {}
    monkeypatch.setattr(run_agent, 'AIAgent', lambda **kw: captured.update(kw) or SimpleNamespace())
    session_tui_side._side_agent(authority, policy, live, 'side-test')
    assert captured['skip_memory_prompt'] is isolated
    assert captured['skip_memory'] is isolated
    assert 'memory' in captured['enabled_toolsets']


@pytest.mark.asyncio
@pytest.mark.parametrize("isolated", [False, True])
async def test_runs_the_gateway_starts_for_a_local_chat_keep_its_memory_choice(tmp_path, monkeypatch, isolated):
    """``/bg`` sent as chat text, and the stand-in parent an automatically resumed subagent inherits from."""
    from gateway import run_auto_resume
    from gateway.session_local import create_local_session
    from persistence_assembly import close_stores_under
    from tests.gateway.test_session_end_delegations import _local
    import run_agent

    runner, authority, _ref, actor = await _local(tmp_path, monkeypatch)
    ref = create_local_session(authority, actor, dict(
        request_id="memory-choice", source="cli", model="fixture", provider="custom", cwd=str(tmp_path),
        base_url="http://127.0.0.1:9/v1", api_key="fixture", toolsets=["memory"], ignore_rules=isolated))
    live = authority.sessions[ref.session_id]
    built = []

    def agent(**kwargs):
        built.append(kwargs)
        return MagicMock(**{"run_conversation.return_value": {"final_response": "done", "messages": []}})

    monkeypatch.setattr(run_agent, "AIAgent", agent)
    monkeypatch.setattr("agent.subagents.continuation.continue_subagent", lambda *_a, **_k: "{}")
    try:
        await runner._run_background_task("do work", live.source, "bg_test")
        out = run_auto_resume._continue_as_parent(
            runner, None, {"subagent_id": "sa-1"}, {"origin_session": live.route},
            {"session_key": live.route, "session_id": ref.session_id, "user_id": ""}, "go on")
        assert out == {}
        background, stand_in = built
        assert background["skip_memory_prompt"] is background["skip_memory"] is isolated
        assert stand_in["skip_memory_prompt"] is isolated
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)
