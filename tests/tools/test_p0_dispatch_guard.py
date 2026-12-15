"""P0 dispatch guard: pure decisions and wiring into delegate_task route resolution.

The guard is inert unless p0_policy.runtime_guardrail is
``enforced_pre_dispatch``. Tests exercise both the inert and enforced paths and
assert that non-P0 delegation is not blocked by a P0 policy.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import hermes_yaml as yaml

from tools.p0_dispatch_guard import check_route, decide


def _cfg(**overrides) -> dict:
    cfg = {
        "model": {
            "default": "upstage/solar-mini-4-5:free",
            "provider": "nous",
            "aliases": {},
        },
        "providers": {
            "aipass-web-bridge": {"base_url": "https://aipass.example/v1"},
            "gemini-web-bridge": {"base_url": "https://gemini.example/v1"},
            "openrouter": {"base_url": "https://openrouter.ai/api/v1"},
            "nous": {"base_url": "https://nous.example/v1"},
        },
        "delegation": {
            "backends": {
                "model_map": {
                    "default": "agy1",
                    "options": [
                        {
                            "name": "agy1-deep",
                            "description": "P0 deep",
                            "provider": "aipass-web-bridge",
                            "model": "gpt-6.1-sol",
                            "fallback_providers": [
                                {"provider": "gemini-web-bridge", "model": "gemini-3.8-flash"}
                            ],
                        },
                        {
                            "name": "agy1",
                            "description": "P0 feeder",
                            "provider": "gemini-web-bridge",
                            "model": "gemini-3.8-flash",
                            "fallback_providers": [],
                        },
                        {
                            "name": "fast",
                            "description": "non-P0 quick",
                            "provider": "openrouter",
                            "model": "openrouter/free",
                            "fallback_providers": [],
                        },
                    ],
                }
            }
        },
        "p0_policy": {
            "allowed_lanes": ["agy1-deep", "agy1"],
            "forbidden_lanes": ["fast"],
            "forbidden_tools": ["delegate_to_agy", "delegate_to_codex"],
            "hitl": {
                "requires_owner": True,
                "escalation": "incident",
                "safe_state": "stop_and_escalate",
                "auto_resume_to_tier0": False,
            },
            "tool_policy": {"mode": "forbidden_only"},
            "require_explicit_lane": True,
            "runtime_guardrail": "enforced_pre_dispatch",
        },
    }
    cfg.update(overrides)
    return cfg


class _P0Parent:
    model = "gpt-6.1-sol"
    provider = "aipass-web-bridge"


class _NonP0Parent:
    model = "openrouter/free"
    provider = "openrouter"


def test_decide_allows_explicit_safe_p0_lane():
    result = decide(_cfg(), "agy1-deep", None)
    assert result["allowed"] is True and result["exit"] == 0
    assert result["resolved_route"][0]["model"] == "gpt-6.1-sol"


def test_decide_denies_forbidden_lane_for_p0():
    result = decide(_cfg(), "fast", None)
    assert result["allowed"] is False and result["exit"] == 2
    assert "forbidden lane" in result["reason"]


def test_decide_denies_tier0_fallback():
    cfg = _cfg()
    cfg["delegation"]["backends"]["model_map"]["options"][0]["fallback_providers"] = [
        {"provider": "openrouter", "model": "openrouter/free"}
    ]
    result = decide(cfg, "agy1-deep", None)
    assert result["allowed"] is False and result["exit"] == 2
    assert "Tier-0" in result["reason"]


def test_decide_denies_non_p0_default_when_policy_says_no():
    cfg = _cfg()
    cfg["p0_policy"]["non_p0_default"] = {"provider": "nous", "model": "safe/nonp0"}
    cfg["p0_policy"]["non_p0_default_allowed_for_p0"] = False
    cfg["delegation"]["backends"]["model_map"]["options"][0]["fallback_providers"] = [
        {"provider": "nous", "model": "safe/nonp0"}
    ]
    result = decide(cfg, "agy1-deep", None)
    assert result["allowed"] is False and result["exit"] == 2
    assert "non-P0 default" in result["reason"]


def test_decide_fails_closed_on_missing_fallback_key():
    cfg = _cfg()
    cfg["delegation"]["backends"]["model_map"]["options"][0].pop("fallback_providers")
    result = decide(cfg, "agy1-deep", None)
    assert result["allowed"] is False and result["exit"] == 3
    assert "fallback_providers key missing" in result["reason"]


def test_decide_fails_closed_on_incomplete_hitl_policy():
    cfg = _cfg()
    cfg["p0_policy"]["hitl"].pop("requires_owner")
    result = decide(cfg, "agy1-deep", None)
    assert result["allowed"] is False and result["exit"] == 3
    assert "hitl.requires_owner" in result["reason"]


def test_decide_denies_forbidden_tool_with_normalized_name():
    cfg = _cfg()
    result = decide(cfg, "agy1-deep", "Delegate_To_Agy")
    assert result["allowed"] is False and result["exit"] == 2
    assert "forbidden P0 tool" in result["reason"]


def test_decide_allowlist_denies_unlisted_tool_and_requires_allowlist():
    cfg = _cfg()
    cfg["p0_policy"]["tool_policy"]["mode"] = "allowlist"
    cfg["p0_policy"]["allowed_tools"] = ["delegate_task"]
    denied = decide(cfg, "agy1-deep", "delegate_to_agy")
    assert denied["allowed"] is False and denied["exit"] == 2
    allowed = decide(cfg, "agy1-deep", "delegate_task")
    assert allowed["allowed"] is True and allowed["exit"] == 0
    cfg["p0_policy"].pop("allowed_tools")
    incomplete = decide(cfg, "agy1-deep", "delegate_task")
    assert incomplete["allowed"] is False and incomplete["exit"] == 3
    assert "allowed_tools" in incomplete["reason"]


def test_check_route_allows_p0_lane_when_enforced():
    result = check_route(_cfg(), {"label": "agy1-deep"}, _NonP0Parent())
    assert result["allowed"] is True and result["p0"] is True and result["exit"] == 0


def test_check_route_denies_forbidden_lane_for_p0_parent():
    result = check_route(_cfg(), {"label": "fast"}, _P0Parent())
    assert result["allowed"] is False and result["p0"] is True and result["exit"] == 2


def test_check_route_allows_forbidden_lane_for_non_p0_parent():
    result = check_route(_cfg(), {"label": "fast"}, _NonP0Parent())
    assert result["allowed"] is True and result["p0"] is False


def test_check_route_uses_parent_lane_not_shared_model():
    class _SharedModelNonP0Parent(_NonP0Parent):
        _lane_id = "fast"

    # Same model/provider as an allowed P0 lane, but the parent's own lane is
    # the forbidden free lane: it must not be treated as a P0 parent.
    result = check_route(_cfg(), {"label": "fast"}, _SharedModelNonP0Parent())
    assert result["allowed"] is True and result["p0"] is False


def test_check_route_p0_parent_lane_denies_forbidden_child():
    class _P0LaneParent(_P0Parent):
        _lane_id = "agy1-deep"

    result = check_route(_cfg(), {"label": "fast"}, _P0LaneParent())
    assert result["allowed"] is False and result["p0"] is True and result["exit"] == 2


def test_check_route_denies_unknown_lane_for_p0_parent():
    result = check_route(_cfg(), {"label": "not-a-lane"}, _P0Parent())
    assert result["allowed"] is False and result["p0"] is True and result["exit"] == 2


def test_check_route_denies_bare_default_for_p0_parent_when_explicit_lane_required():
    result = check_route(_cfg(), {}, _P0Parent())
    assert result["allowed"] is False and result["p0"] is True
    assert "explicit lane" in result["reason"]


def test_check_route_is_inert_without_enforced_guardrail():
    cfg = _cfg()
    cfg["p0_policy"]["runtime_guardrail"] = "not_yet_enforced"
    result = check_route(cfg, {"label": "fast"}, _P0Parent())
    assert result["allowed"] is True
    assert "inert" in result["reason"]


def test_check_route_fails_closed_when_enforced_without_policy():
    cfg = _cfg()
    cfg.pop("p0_policy")
    result = check_route(cfg, {"label": "agy1-deep"}, _NonP0Parent(), enforce=True)
    assert result["allowed"] is False and result["exit"] == 3
    assert "p0_policy incomplete" in result["reason"]


def test_check_route_uses_explicit_worker_id_map():
    cfg = _cfg()
    cfg["p0_policy"]["worker_lane_map"] = {"agy1-worker": "agy1-deep", "fast-worker": "fast"}
    mapped = check_route(cfg, {"worker_id": "agy1-worker"}, _NonP0Parent())
    assert mapped["allowed"] is True and mapped["lane"] == "agy1-deep"
    non_p0_fast = check_route(cfg, {"worker_id": "fast-worker"}, _NonP0Parent())
    assert non_p0_fast["allowed"] is True and non_p0_fast["lane"] == "fast"
    p0_fast = check_route(cfg, {"worker_id": "fast-worker"}, _P0Parent())
    assert p0_fast["allowed"] is False and p0_fast["lane"] == "fast"
    unmapped = check_route(cfg, {"worker_id": "unknown-worker"}, _P0Parent())
    assert unmapped["allowed"] is False and unmapped["exit"] == 2


def test_check_route_writes_one_jsonl_decision_per_call(tmp_path):
    log = tmp_path / "guard.jsonl"
    check_route(_cfg(), {"label": "agy1-deep"}, _NonP0Parent(), log_path=log)
    check_route(_cfg(), {"label": "fast"}, _P0Parent(), log_path=log)
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(lines) == 2
    assert lines[0]["lane"] == "agy1-deep" and lines[0]["allowed"] is True
    assert lines[1]["lane"] == "fast" and lines[1]["allowed"] is False
    assert all("api_key" not in line for line in lines)


def test_resolve_task_routes_denies_p0_route_before_child_construction(monkeypatch):
    from tools import delegate_tool_routes

    class FakeProvider:
        name = "fake"

        def task_parameters(self, config):
            return {"option": {"type": "string", "enum": ["agy1-deep", "fast"]}}

        def route_task(self, task, config):
            return {
                "provider": "aipass-web-bridge",
                "model": "gpt-6.1-sol",
                "label": task.get("option", "agy1-deep"),
            }

    monkeypatch.setattr(delegate_tool_routes, "_active_provider", lambda config: FakeProvider())
    routes, error = delegate_tool_routes.resolve_task_routes(
        [{"goal": "p0 task", "option": "fast"}],
        _cfg(),
        _P0Parent(),
    )
    assert error is None
    assert len(routes) == 1
    assert routes[0].error is not None
    assert "P0 dispatch guard" in routes[0].error