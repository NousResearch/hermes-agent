"""Nous Portal never receives Hermes-internal ``ultra``; its 400 wording is recoverable."""
from agent.error_classifier import FailoverReason, classify_api_error, is_reasoning_level_rejection
from providers import get_provider_profile


def test_nous_profile_clamps_ultra_to_max():
    extra, _ = get_provider_profile("nous").build_api_kwargs_extras(
        reasoning_config={"enabled": True, "effort": "ultra"}, supports_reasoning=True, model="x/y")
    assert extra == {"reasoning": {"enabled": True, "effort": "max"}}


def test_nous_profile_keeps_valid_effort_and_unset():
    p = get_provider_profile("nous")
    assert p.build_api_kwargs_extras(reasoning_config={"enabled": True, "effort": "high"},
                                     supports_reasoning=True, model="x/y")[0]["reasoning"]["effort"] == "high"
    assert p.build_api_kwargs_extras(reasoning_config=None, supports_reasoning=True, model="x/y")[0] == {
        "reasoning": {"enabled": True, "effort": "medium"}}


def test_effort_invalid_wording_is_level_rejection():
    for m in ("HTTP 400: reasoning.effort invalid", "Invalid reasoning.effort: ultra"):
        assert is_reasoning_level_rejection(m)


def test_unrelated_invalid_is_not():
    assert not is_reasoning_level_rejection("HTTP 400: temperature invalid")
