"""Grok 4.7 belongs to the same capability tier as 4.6, not to the older Grok ladder.

``is_grok_46_family`` gates three things: the ``xhigh`` reasoning level (``XAI_GROK46_EFFORTS``),
Priority Processing (``service_tier: "priority"``) and the ``/fast`` toggle. xAI's release notes for
4.7 list "low, medium, high (default), and xhigh", and Priority Processing is a per-request field on
the text endpoints 4.7 serves, so an exact-4.6 test demoted the newer frontier model to ``high`` and
stripped its ``service_tier``. Asserted through the transport that builds the request, plus the gate
itself; the assertions compare 4.7 against 4.6 rather than pinning today's vocabulary.

https://docs.x.ai/developers/release-notes
https://docs.x.ai/developers/advanced-api-usage/priority-processing
"""
from __future__ import annotations

import pytest


@pytest.fixture
def transport():
    from agent.transports.codex import ResponsesApiTransport
    return ResponsesApiTransport()


def _build(transport, model, **extra):
    return transport.build_kwargs(
        model=model, messages=[{"role": "user", "content": "hi"}], tools=[],
        is_xai_responses=True, **extra)


class TestGrok47Gate:
    def test_47_is_not_ranked_below_46(self):
        from agent.model_metadata import is_grok_46_family
        assert is_grok_46_family("grok-4.6"), "baseline: 4.6 is in the tier"
        assert is_grok_46_family("grok-4.7"), "4.7 demoted below its predecessor"

    @pytest.mark.parametrize("model_id", ["grok-4.7", "x-ai/grok-4.7", "GROK-4.7", "grok-4.7-latest",
                                          "grok_4.7", "  grok-4.7  "])
    def test_the_tier_survives_aggregator_prefixes_case_and_suffixes(self, model_id):
        from agent.model_metadata import is_grok_46_family
        assert is_grok_46_family(model_id)

    @pytest.mark.parametrize("model_id", ["grok-4.5", "grok-4", "grok-4.20", "grok-3", "", "grok-4.70"])
    def test_the_tier_stays_closed_for_models_without_the_capability(self, model_id):
        """Fail-closed: older Grok models answer ``service_tier``/``xhigh`` with HTTP 400, and
        ``grok-4.70`` is a different id, not a 4.7 variant."""
        from agent.model_metadata import is_grok_46_family
        assert not is_grok_46_family(model_id)

    def test_the_effort_dial_is_offered_at_all(self):
        """Unlisted Grok models get no ``reasoning`` key; 4.7 accepts low/medium/high/xhigh."""
        from agent.model_metadata import grok_supports_reasoning_effort
        assert grok_supports_reasoning_effort("grok-4.7")


class TestGrok47RequestBuild:
    @pytest.mark.parametrize("model_id", ["grok-4.7", "x-ai/grok-4.7-latest"])
    def test_xhigh_reaches_the_request_instead_of_being_clamped_to_high(self, transport, model_id):
        """The clamp walks to the nearest weaker supported level, so a 4.7 outside the tier silently
        requested ``high`` while the model card offers ``xhigh``."""
        kw = _build(transport, model_id, reasoning_config={"effort": "xhigh"})
        assert kw["reasoning"]["effort"] == "xhigh"

    def test_the_effort_ladder_matches_46(self, transport):
        kw_47 = _build(transport, "grok-4.7", reasoning_config={"effort": "xhigh"})
        kw_46 = _build(transport, "grok-4.6", reasoning_config={"effort": "xhigh"})
        assert kw_47["reasoning"]["effort"] == kw_46["reasoning"]["effort"]

    def test_priority_processing_is_not_stripped(self, transport):
        kw = _build(transport, "grok-4.7", request_overrides={"service_tier": "priority"})
        assert kw.get("service_tier") == "priority"

    def test_an_unsupported_tier_is_still_stripped(self, transport):
        """The tier only admits ``priority``; anything else 400s on xAI and must go."""
        kw = _build(transport, "grok-4.7", request_overrides={"service_tier": "unsupported"})
        assert "service_tier" not in kw

    def test_an_older_grok_keeps_its_own_ladder_and_no_tier(self, transport):
        kw = _build(transport, "grok-4.3", reasoning_config={"effort": "xhigh"},
                    request_overrides={"service_tier": "priority"})
        assert kw["reasoning"]["effort"] == "high" and "service_tier" not in kw
