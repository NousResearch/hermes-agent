"""The billing-audit ``service_tier`` field (``hermes -z --usage-file``) must see the tier the
transports send.

It read only ``request_overrides["extra_body"]["service_tier"]``, the custom-provider shape.
The fast-mode resolver (``/fast`` and ``agent.service_tier``) pins the tier TOP-LEVEL in
``request_overrides``, which is the shape the transports send, so the field reported None for
every fast-mode turn.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.turn_finalizer import _requested_service_tier
from hermes_cli.models import _OPENAI_ULTRAFAST_MODELS, resolve_fast_mode_overrides

_OPENAI = {"provider": "openai", "base_url": "https://api.openai.com/v1"}


def _agent(overrides):
    return SimpleNamespace(request_overrides=overrides)


@pytest.mark.parametrize("tier", ["priority", "ultrafast"])
def test_reports_the_tier_the_fast_mode_resolver_pins(tier):
    """Writer and reader agree: whatever shape the resolver pins is what the audit reads."""
    model = min(_OPENAI_ULTRAFAST_MODELS)  # Ultrafast models are also Priority-eligible
    pinned = resolve_fast_mode_overrides(model, tier=tier, **_OPENAI)
    assert pinned, "fixture model must be tier-eligible on the first-party route"

    assert _requested_service_tier(_agent(dict(pinned))) == pinned["service_tier"]


def test_still_reports_custom_provider_extra_body_shape():
    assert _requested_service_tier(_agent({"extra_body": {"service_tier": "flex"}})) == "flex"


def test_top_level_wins_when_both_present():
    """The top-level tier is the one the transport sends, so it is the one audited."""
    agent = _agent({"service_tier": "priority", "extra_body": {"service_tier": "flex"}})

    assert _requested_service_tier(agent) == "priority"


def test_none_when_no_tier_requested():
    assert _requested_service_tier(_agent({})) is None
    assert _requested_service_tier(_agent(None)) is None
    assert _requested_service_tier(SimpleNamespace()) is None


def test_anthropic_speed_is_not_a_service_tier():
    """``speed: fast`` is a different parameter and is not reported as a tier."""
    pinned = resolve_fast_mode_overrides("claude-opus-5-5", provider="anthropic",
                                         base_url="https://api.anthropic.com")
    assert pinned == {"speed": "fast"}

    assert _requested_service_tier(_agent(dict(pinned))) is None
