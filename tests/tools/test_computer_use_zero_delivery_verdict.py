"""Zero-delivery `type` verdict: web inputs behind trusted-event checks
swallow synthetic keystrokes entirely (delivered 0 of N). Retrying the
same delivery rung cannot help; the actionable next step is the AX
set_value path, which bypasses synthetic-event filtering."""

from __future__ import annotations

import pytest

from tools.computer_use.backend import ActionResult
from tools.computer_use.tool import _classify_action_result


def _result(delivered, *, effect=None, verified=None):
    return ActionResult(
        ok=True,
        action="type",
        effect=effect,
        verified=verified,
        message="type_text incomplete",
        code="type_text_incomplete",
        meta={"delivered_chars": delivered, "requested_chars": 11},
    )


@pytest.mark.parametrize("effect", [None, "unverifiable"])
def test_zero_delivery_recommends_set_value(effect):
    verdict = _classify_action_result(_result(0, effect=effect))
    assert verdict["decision"] == "escalate"
    assert verdict["recommended"] == "set_value"
    assert "set_value" in verdict["hint"]


def test_partial_delivery_verifies_before_completing_only_the_suffix():
    verdict = _classify_action_result(_result(7))
    assert verdict["decision"] == "verify_fresh_state"
    assert "recommended" not in verdict
    assert "field" in verdict["hint"] and "suffix" in verdict["hint"]


@pytest.mark.parametrize("delivered", [None, False, -1, "7", 11, 12])
def test_uncertain_delivery_does_not_suggest_replaying_or_replacing_text(delivered):
    verdict = _classify_action_result(_result(delivered))
    assert verdict["decision"] == "verify_fresh_state"
    assert "recommended" not in verdict and "suffix" not in verdict["hint"]


@pytest.mark.parametrize("status", [{"effect": "confirmed"}, {"verified": True}])
def test_contradictory_zero_count_requires_verification(status):
    verdict = _classify_action_result(_result(0, **status))
    assert verdict["decision"] == "verify_fresh_state"
    assert "recommended" not in verdict


def test_synthesis_budget_refusal_keeps_driver_recommendation():
    """`type_text_synthesis_budget_exceeded` also reports delivered 0 (the
    budget declined to emit at all), but the target is not dropping
    keystrokes — re-routing it to set_value would replace the driver's own
    `chunk` retry instruction with a different write path."""
    verdict = _classify_action_result(
        ActionResult(
            ok=True,
            action="type",
            message="type_text synthesis budget exceeded",
            code="type_text_synthesis_budget_exceeded",
            meta={"delivered_chars": 0, "requested_chars": 6500},
            escalation={"recommended": "chunk", "reason": "requested run exceeds the synthesis budget"},
        )
    )
    assert verdict["decision"] == "escalate"
    assert verdict["recommended"] == "chunk"
    assert "set_value" not in verdict["hint"]
