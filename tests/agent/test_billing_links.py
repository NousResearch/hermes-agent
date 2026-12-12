"""Tests for provider-agnostic billing recovery links (agent/billing_links.py).

Behavior/invariant tests — no snapshotting of the exact URL strings beyond the
few that are the whole point of the mapping (the host they must land on).
"""

from __future__ import annotations

from agent.billing_links import (
    build_billing_block,
    is_nous_inference_route,
)

def test_is_nous_inference_route_helper():
    assert is_nous_inference_route("nous", "") is True
    assert is_nous_inference_route("", "https://inference-api.nousresearch.com/v1") is True
    assert is_nous_inference_route("openai", "https://api.openai.com/v1") is False

def test_known_provider_by_slug_resolves_label_and_url():
    block = build_billing_block(provider="openai", base_url="", model="gpt-5")
    assert block.is_nous is False
    assert block.provider_label == "OpenAI"
    assert block.billing_url is not None
    assert "openai.com" in block.billing_url


def test_google_ai_ultra_resolves_ultra_url_not_aistudio_billing():
    from agent.conversation_loop import _billing_or_entitlement_message

    for slug in ("google-ai-ultra", "google-account", "solstice", "solstice-oauth"):
        block = build_billing_block(
            provider=slug,
            base_url="https://generativelanguage.googleapis.com/v1beta/interactions",
            model="gemini-4-neon",
        )
        assert block.is_nous is False
        assert block.provider_label == "Google AI Ultra plan"
        assert block.billing_url == "https://ai.dev/ultra"
        assert "aistudio.google.com/app/billing" not in (block.billing_url or "")

        msg = _billing_or_entitlement_message(
            capability="chat",
            provider=slug,
            base_url="https://generativelanguage.googleapis.com/v1beta/interactions",
            model="gemini-4-neon",
        )
        assert "https://ai.dev/ultra" in msg
        assert "aistudio.google.com/app/billing" not in msg


def test_gemini_api_key_still_resolves_aistudio_billing():
    block = build_billing_block(
        provider="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/interactions",
        model="gemini-4-neon",
    )
    assert block.is_nous is False
    assert block.provider_label == "Google AI"
    assert block.billing_url == "https://aistudio.google.com/app/billing"
