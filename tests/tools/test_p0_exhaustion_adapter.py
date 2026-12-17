"""Unit tests for the production P0 exhaustion HITL adapter (tools.p0_exhaustion_adapter)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Optional

from tools.p0_exhaustion_adapter import apply_p0_hitl_pause


def _cfg(guardrail: str = "enforced_pre_dispatch") -> dict[str, Any]:
    return {
        "p0_policy": {
            "allowed_lanes": ["agy1-deep"],
            "forbidden_lanes": ["fast"],
            "forbidden_tools": ["delegate_to_agy", "delegate_to_codex"],
            "hitl": {
                "requires_owner": True,
                "escalation": "incidents",
                "safe_state": "stop_and_escalate",
                "auto_resume_to_tier0": False,
            },
            "tool_policy": {"mode": "forbidden_only"},
            "runtime_guardrail": guardrail,
            "full_invariant": True,
            "lane_header_policy": "header_plus_model_allowlist",
            "tool_boundary": "tool_executor",
            "moa_allowed_for_p0": False,
            "worker_lane_map": {},
        },
        "delegation": {
            "backends": {
                "model_map": {
                    "default": "fast",
                    "options": [
                        {
                            "name": "agy1-deep",
                            "provider": "aipass-web-bridge",
                            "model": "gpt-6.1-sol",
                            "fallback_providers": [],
                        },
                        {
                            "name": "fast",
                            "provider": "openrouter",
                            "model": "openrouter/free",
                            "fallback_providers": [],
                        },
                    ],
                }
            }
        },
        "providers": {
            "aipass-web-bridge": {"base_url": "https://example.test/v1"},
            "openrouter": {"base_url": "https://openrouter.ai/api/v1"},
        },
    }


def _child(
    *,
    label: str = "agy1-deep",
    provider: str = "aipass-web-bridge",
    model: str = "gpt-6.1-sol",
    fallback_activated: bool = True,
    api_calls: int = 3,
    failure_reason: Optional[str] = "429 rate_limit exhausted",
) -> Any:
    return SimpleNamespace(
        provider=provider,
        model=model,
        _delegate_route={
            "label": label,
            "provider": provider,
            "model": model,
            "fallback_providers": [],
        },
        _fallback_activated=fallback_activated,
        _api_call_count=api_calls,
        last_result={"failure_reason": failure_reason, "api_calls": api_calls},
    )


def _parent(lane: str = "agy1-deep") -> Any:
    return SimpleNamespace(_lane_id=lane)


def test_exhaustion_returns_owner_escalation_safe_state_pause() -> None:
    entry = {"status": "failed", "api_calls": 3}
    out = apply_p0_hitl_pause(entry, _child(), _parent(), cfg=_cfg())
    assert out["hitl_pause_observed"] is True
    assert out["exit_reason"] == "p0_exhaustion_hitl"
    pause = out["hitl_pause"]
    assert pause["hitl"] is True
    assert pause["kind"] == "p0_exhaustion"
    assert pause["owner"] == "Kim Leng Lim"
    assert pause["escalation"] == "incidents"
    assert pause["safe_state"] == "stop_and_escalate"
    assert pause["lane"] == "agy1-deep"
    assert pause["attempts"] == 3
    assert pause["tier0_calls"] == 0
    assert pause["route_violation"] is False
    assert "Tier 0" in pause["next_action"]


def test_tier0_route_violation_does_not_claim_zero_tier0_calls() -> None:
    entry = {"status": "failed", "api_calls": 2}
    child = _child(label="fast", provider="openrouter", model="openrouter/free")
    out = apply_p0_hitl_pause(entry, child, _parent("agy1-deep"), cfg=_cfg())
    assert out["hitl_pause_observed"] is True
    pause = out["hitl_pause"]
    assert pause["route_violation"] is True
    assert pause["tier0_calls"] is None
    assert pause["tier0_binding"] == "unknown_or_violated"


def test_completed_entry_does_not_pause() -> None:
    entry = {"status": "completed", "api_calls": 1}
    out = apply_p0_hitl_pause(entry, _child(fallback_activated=False), _parent(), cfg=_cfg())
    assert "hitl_pause" not in out


def test_plain_tool_error_without_exhaustion_marker_uses_p0_failure_kind() -> None:
    entry = {"status": "failed", "api_calls": 1}
    child = _child(fallback_activated=False, api_calls=1, failure_reason="tool_execution_error")
    out = apply_p0_hitl_pause(entry, child, _parent(), cfg=_cfg())
    assert out["hitl_pause_observed"] is True
    assert out["exit_reason"] == "p0_failure_hitl"
    assert out["hitl_pause"]["kind"] == "p0_failure"


def test_non_p0_parent_and_lane_does_not_pause() -> None:
    entry = {"status": "failed", "api_calls": 2}
    child = _child(label="fast", provider="openrouter", model="openrouter/free")
    out = apply_p0_hitl_pause(entry, child, _parent("fast"), cfg=_cfg())
    assert "hitl_pause" not in out


def test_inert_guardrail_does_not_pause() -> None:
    entry = {"status": "failed", "api_calls": 3}
    out = apply_p0_hitl_pause(entry, _child(), _parent(), cfg=_cfg("not_yet_enforced"))
    assert "hitl_pause" not in out


def test_pause_payload_is_json_serializable() -> None:
    entry = {"status": "failed", "api_calls": 3}
    out = apply_p0_hitl_pause(entry, _child(), _parent(), cfg=_cfg())
    pause = out["hitl_pause"]
    assert json.loads(json.dumps(pause)) == pause
