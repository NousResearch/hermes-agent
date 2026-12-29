"""The auto-resume stand-in for a local (desktop/CLI-served) parent runs under that session's frozen policy, even when
the session ended automatically and boot left it unrestored: the scheduler restores it first, as a completion does."""
import pytest


def test_a_stand_in_parent_keeps_an_empty_recorded_toolset_empty(monkeypatch):
    """A chat limit makes ``[]`` a normal recorded answer: the stand-in parent keeps no tools, while
    a missing record still means all of them (``None``) and a named list stays that list."""
    from types import SimpleNamespace

    from gateway import run_auto_resume
    built: list[dict] = []

    def build_agent(**kw):
        built.append(kw)
        return SimpleNamespace(**kw)

    monkeypatch.setattr("run_agent.AIAgent", build_agent)
    runner = SimpleNamespace(
        _provider_routing={},
        _resolve_session_agent_runtime=lambda **kw: ("m", {}),
        _resolve_session_service_tier=lambda **kw: None,
        _resolve_turn_agent_config=lambda *a, **kw: {"model": "m", "runtime": {}})
    route = {"session_key": "k", "session_id": "s", "user_id": ""}
    for recorded, expected in (({"toolsets": []}, []), ({"toolsets": ["web"]}, ["web"]), ({}, None)):
        built.clear()
        run_auto_resume._stand_in_parent(runner, None, recorded, object(), route)
        assert built[-1]["enabled_toolsets"] == expected, recorded


@pytest.mark.asyncio
async def test_an_unrestored_local_parent_is_restored_before_its_stand_in_is_built(tmp_path, monkeypatch):
    from persistence_assembly import close_stores_under
    from tests.gateway.test_session_end_delegations import _local
    from tests.gateway.test_unviewed_completion_notes import _restart, _target
    from gateway import run_auto_resume
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    route, target = authority.sessions[ref.session_id].route, _target(runner, authority, ref)
    assert authority.persistence.bindings.end_idle(epoch=authority.epoch, session_id=ref.session_id,
                                                   target_id=target, reason="agent_close")  # automatic: not a cancel
    runner, authority = await _restart(tmp_path, monkeypatch, authority)
    policies = []

    def stand_in(_runner, _db, _record, _source, _route, policy=None):
        policies.append(policy)
        raise RuntimeError("stop here")
    monkeypatch.setattr(run_auto_resume, "_stand_in_parent", stand_in)
    try:
        out = run_auto_resume._continue_as_parent(runner, None, {"subagent_id": "sa-1"},
                                                  {"origin_session": route, "parent_session_id": target},
                                                  {"session_key": route, "session_id": target}, "go on")
        assert "stop here" in out["error"] and len(policies) == 1 and policies[0] is not None
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)
