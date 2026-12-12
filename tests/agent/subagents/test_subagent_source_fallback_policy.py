"""Subagent source policy is inherited only below explicit routes and profile ownership."""

from types import SimpleNamespace

import pytest
import hermes_yaml as yaml

from agent.subagents.config import _resolve_child_fallback_chain
from agent.subagents.routes import _profile_route
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

PARENT = [{"provider": "openrouter", "model": "interactive"}]
SOURCE = [{"provider": "deepseek", "model": "child"}]
ROUTE = [{"provider": "openai", "model": "route"}]


@pytest.fixture
def config_home(tmp_path, monkeypatch):
    monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    token = set_hermes_home_override(tmp_path)
    try:
        yield tmp_path
    finally:
        reset_hermes_home_override(token)


@pytest.mark.parametrize("policy, inherited", [(None, PARENT), ({"cli": []}, PARENT), ({"subagent": []}, None), ({"subagent": SOURCE}, SOURCE)])
@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("declared", [None, [], ROUTE])
def test_source_then_route_precedence(config_home, policy, inherited, pinned, declared):
    cfg = {"fallback_providers": ROUTE, "fallback_model": ROUTE[0]}
    if policy is not None:
        cfg["fallback_providers_by_source"] = policy
    (config_home / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    expected = (None if pinned else inherited) if declared is None else (declared or None)
    assert _resolve_child_fallback_chain(SimpleNamespace(_fallback_chain=PARENT), {"fallback_providers": declared}, pinned) == expected


@pytest.mark.parametrize("policy, expected", [(None, ROUTE), ([], []), (SOURCE, SOURCE)])
def test_profile_route_uses_target_profile_source_policy(config_home, policy, expected):
    (config_home / "config.yaml").write_text(yaml.safe_dump({
        "fallback_providers_by_source": {"subagent": PARENT},
    }), encoding="utf-8")
    target = config_home / "target-profile"
    target.mkdir()
    cfg = {
        "model": {"provider": "custom", "default": "profile-primary", "base_url": "http://127.0.0.1:9/v1", "api_key": "test-only"},
        "fallback_providers": ROUTE,
    }
    if policy is not None:
        cfg["fallback_providers_by_source"] = {"subagent": policy}
    (target / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    route = _profile_route(target)
    assert route.routing_cfg["fallback_providers"] == expected
    # Even evaluated back in the launching scope, the profile's explicit chain owns the result.
    assert _resolve_child_fallback_chain(SimpleNamespace(_fallback_chain=PARENT), route.routing_cfg, True) == (expected or None)
