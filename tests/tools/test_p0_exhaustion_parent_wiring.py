"""Regression: the production P0 exhaustion adapter is wired into
``_run_single_child`` and emits a HITL pause for a failed P0 child.

The child is a stub (no network) but the parent path, route resolution, guard
check and result assembly are the real production functions.  A separate
``test_p0_exhaustion_adapter.py`` covers the adapter's pure decision logic;
this file covers the wiring so a future refactor cannot drop the call.
"""

from __future__ import annotations

from typing import Optional
from unittest.mock import MagicMock


class _P0StubChild:
    def __init__(
        self,
        route: dict,
        *,
        api_calls: int = 5,
        failure_reason: Optional[str] = "rate_limit",
        failed: bool = True,
    ) -> None:
        self._subagent_id = "sa-parent-adapter"
        self._delegate_depth = 1
        self._delegate_role = "leaf"
        self.session_id = "test-session"
        self.model = route.get("model")
        self.provider = route.get("provider")
        self._delegate_route = route
        self._fallback_activated = bool(route.get("fallback_activated", False))
        self._api_call_count = api_calls
        self.last_result = {
            "final_response": "",
            "completed": False,
            "failed": failed,
            "error": "staging provider failure" if failed else None,
            "api_calls": api_calls,
            "failure_reason": failure_reason if failed else None,
        }

    def run_conversation(self, *args, **kwargs):
        return self.last_result

    def get_activity_summary(self):
        return {
            "api_call_count": self._api_call_count,
            "max_iterations": 30,
            "current_tool": None,
            "seconds_since_activity": 60,
        }

    def close(self):
        return None


def _write_config(tmp_path, guardrail: str = "enforced_pre_dispatch") -> None:
    config_yaml = """p0_policy:
  allowed_lanes:
    - agy1-deep
  forbidden_lanes:
    - fast
  forbidden_tools:
    - delegate_to_agy
    - delegate_to_codex
  hitl:
    requires_owner: true
    escalation: incidents
    safe_state: stop_and_escalate
    auto_resume_to_tier0: false
  tool_policy:
    mode: forbidden_only
  runtime_guardrail: enforced_pre_dispatch
  full_invariant: true
  lane_header_policy: header_plus_model_allowlist
  tool_boundary: tool_executor
  moa_allowed_for_p0: false
  worker_lane_map: {}
delegation:
  backends:
    model_map:
      default: fast
      options:
        - name: agy1-deep
          provider: aipass-web-bridge
          model: gpt-6.1-sol
          fallback_providers: []
        - name: fast
          provider: openrouter
          model: openrouter/free
          fallback_providers: []
providers:
  aipass-web-bridge:
    base_url: https://example.test/v1
  openrouter:
    base_url: https://openrouter.ai/api/v1
"""
    config_yaml = config_yaml.replace(
        "runtime_guardrail: enforced_pre_dispatch",
        f"runtime_guardrail: {guardrail}",
    )
    (tmp_path / "config.yaml").write_text(config_yaml, encoding="utf-8")


def _parent(lane: str) -> MagicMock:
    parent = MagicMock()
    parent._lane_id = lane
    parent._current_task_id = None
    return parent


def _run(tmp_path, child, parent):
    from tools import delegate_tool

    return delegate_tool._run_single_child(
        task_index=0,
        goal="production-equivalent P0 exhaustion wiring check",
        child=child,
        parent_agent=parent,
    )


def test_p0_exhaustion_wiring_attaches_hitl_pause(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_config(tmp_path)
    route = {
        "label": "agy1-deep",
        "provider": "aipass-web-bridge",
        "model": "gpt-6.1-sol",
        "fallback_providers": [],
        "fallback_activated": True,
    }
    child = _P0StubChild(route, api_calls=5, failure_reason="rate_limit")
    entry = _run(tmp_path, child, _parent("agy1-deep"))

    assert entry["status"] == "failed"
    assert entry["hitl_pause_observed"] is True
    pause = entry["hitl_pause"]
    assert pause["hitl"] is True
    assert pause["kind"] == "p0_exhaustion"
    assert pause["owner"] == "Kim Leng Lim"
    assert pause["escalation"] == "incidents"
    assert pause["safe_state"] == "stop_and_escalate"
    assert pause["lane"] == "agy1-deep"
    assert pause["attempts"] == 5
    assert pause["tier0_calls"] == 0
    assert pause["route_violation"] is False
    assert entry["exit_reason"] == "p0_exhaustion_hitl"


def test_non_p0_child_failure_has_no_pause(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_config(tmp_path)
    route = {
        "label": "fast",
        "provider": "openrouter",
        "model": "openrouter/free",
        "fallback_providers": [],
        "fallback_activated": True,
    }
    child = _P0StubChild(route, api_calls=3, failure_reason="rate_limit")
    entry = _run(tmp_path, child, _parent("fast"))

    assert entry["status"] == "failed"
    assert "hitl_pause" not in entry


def test_p0_route_violation_is_fail_closed_and_not_claimed_as_zero_tier0(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_config(tmp_path)
    route = {
        "label": "fast",
        "provider": "openrouter",
        "model": "openrouter/free",
        "fallback_providers": [],
        "fallback_activated": True,
    }
    child = _P0StubChild(route, api_calls=2, failure_reason="rate_limit")
    entry = _run(tmp_path, child, _parent("agy1-deep"))

    assert entry["status"] == "failed"
    assert entry["hitl_pause_observed"] is True
    pause = entry["hitl_pause"]
    assert pause["route_violation"] is True
    assert pause["tier0_calls"] is None
    assert pause["tier0_binding"] == "unknown_or_violated"
    assert pause["lane"] == "fast"


def test_completed_child_has_no_pause(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_config(tmp_path)
    route = {
        "label": "agy1-deep",
        "provider": "aipass-web-bridge",
        "model": "gpt-6.1-sol",
        "fallback_providers": [],
        "fallback_activated": False,
    }
    child = _P0StubChild(route, api_calls=1, failed=False, failure_reason=None)
    # Make the stub report success despite the failed flag default.
    child.last_result = {
        "final_response": "done",
        "completed": True,
        "failed": False,
        "error": None,
        "api_calls": 1,
        "failure_reason": None,
    }
    entry = _run(tmp_path, child, _parent("agy1-deep"))

    assert entry["status"] == "completed"
    assert "hitl_pause" not in entry


def test_inert_guardrail_has_no_pause(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_config(tmp_path, guardrail="not_yet_enforced")
    route = {
        "label": "agy1-deep",
        "provider": "aipass-web-bridge",
        "model": "gpt-6.1-sol",
        "fallback_providers": [],
        "fallback_activated": True,
    }
    child = _P0StubChild(route, api_calls=5, failure_reason="rate_limit")
    entry = _run(tmp_path, child, _parent("agy1-deep"))

    assert entry["status"] == "failed"
    assert "hitl_pause" not in entry