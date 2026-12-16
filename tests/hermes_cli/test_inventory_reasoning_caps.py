"""Tests for the reasoning detail inventory._apply_capabilities puts on the

picker payload. The desktop model picker hides its Thinking toggle from this,
so a route that can't disable reasoning must be describable here — otherwise
the UI offers an off switch whose setting the upstream rejects.

The catalog's `supported_efforts` is intentionally absent from the payload:
the Portal honors levels a route doesn't advertise, so publishing it would
invite a picker filter that hides working levels.
"""

import hermes_cli.inventory as inv
import hermes_cli.models as models_mod
from hermes_cli import models_reasoning_caps


def _patch_catalog(monkeypatch, caps_by_model, *, provider="nous"):
    """Point the Nous/OpenRouter catalog readers at a fixed capability map."""
    monkeypatch.setattr(models_mod, "model_supports_fast_mode", lambda model: False)
    monkeypatch.setattr(models_reasoning_caps, "warm_nous_reasoning_caps_async", lambda: None)
    monkeypatch.setattr(models_reasoning_caps, "warm_openrouter_reasoning_caps_async", lambda: None)
    monkeypatch.setattr(
        models_reasoning_caps,
        f"{provider}_model_reasoning_capabilities",
        lambda model, **kw: caps_by_model.get(model),
    )


def test_optional_reasoning_route_can_disable(monkeypatch):
    """A route that accepts a disable says so."""
    _patch_catalog(monkeypatch, {
        "deepseek/deepseek-v4-pro": {
            "supports_reasoning": True,
            "supported_efforts": ["xhigh", "high"],
            "mandatory": False,
        },
    })
    rows = [{"slug": "nous", "models": ["deepseek/deepseek-v4-pro"]}]
    inv._apply_capabilities(rows)

    assert rows[0]["capabilities"]["deepseek/deepseek-v4-pro"]["can_disable_reasoning"] is True


def test_advertised_efforts_never_reach_the_picker(monkeypatch):
    """The catalog's level list stays off the wire even when it is published.

    It under-reports what the Portal serves, so forwarding it would let the
    picker hide levels that work. Only the disable verdict crosses.
    """
    _patch_catalog(monkeypatch, {
        "deepseek/deepseek-v4-pro": {
            "supports_reasoning": True,
            "supported_efforts": ["xhigh", "high"],
            "mandatory": False,
        },
    })
    rows = [{"slug": "nous", "models": ["deepseek/deepseek-v4-pro"]}]
    inv._apply_capabilities(rows)

    assert "supported_efforts" not in rows[0]["capabilities"]["deepseek/deepseek-v4-pro"]


def test_non_reasoning_route_offers_no_reasoning_controls(monkeypatch):
    """The serving provider's catalog outranks the models.dev inference.

    models.dev defaults an uncatalogued model to "has reasoning"; when the
    aggregator actually serving the route says it takes no reasoning
    parameter, that is the definitive answer and the picker shows no
    reasoning controls at all — so there is no disable to describe either.
    """
    _patch_catalog(monkeypatch, {
        "moonshotai/kimi-k3-instruct": {"supports_reasoning": False},
    })
    rows = [{"slug": "nous", "models": ["moonshotai/kimi-k3-instruct"]}]
    inv._apply_capabilities(rows)

    caps = rows[0]["capabilities"]["moonshotai/kimi-k3-instruct"]
    assert caps["reasoning"] is False
    assert "can_disable_reasoning" not in caps


def test_reasoning_mandatory_route_cannot_disable(monkeypatch):
    """`mandatory` inverts into the flag the Thinking toggle keys off.

    The Portal answers a disable on these routes with HTTP 400, so offering
    the toggle would be offering a control that cannot work.
    """
    _patch_catalog(monkeypatch, {
        "z-ai/glm-5.3": {
            "supports_reasoning": True,
            "supported_efforts": ["max", "high", "low"],
            "mandatory": True,
        },
    })
    rows = [{"slug": "nous", "models": ["z-ai/glm-5.3"]}]
    inv._apply_capabilities(rows)

    assert rows[0]["capabilities"]["z-ai/glm-5.3"]["can_disable_reasoning"] is False


def test_unlisted_model_states_no_restriction(monkeypatch):
    """A model the catalog doesn't cover omits both keys rather than guessing.

    The UI reads "absent" as no known restriction and offers the full scale,
    which is the right failure: over-offering beats hiding levels a model
    actually accepts.
    """
    _patch_catalog(monkeypatch, {})
    rows = [{"slug": "nous", "models": ["mystery/model"]}]
    inv._apply_capabilities(rows)

    caps = rows[0]["capabilities"]["mystery/model"]
    assert "supported_efforts" not in caps
    assert "can_disable_reasoning" not in caps
    assert caps["reasoning"] is True


def test_providers_without_a_reasoning_catalog_are_untouched(monkeypatch):
    """Only aggregators that publish per-model detail gain the extra keys."""
    _patch_catalog(monkeypatch, {
        "gpt-5.6": {"supports_reasoning": True, "supported_efforts": ["high"], "mandatory": True},
    })
    rows = [{"slug": "openai-api", "models": ["gpt-5.6"]}]
    inv._apply_capabilities(rows)

    caps = rows[0]["capabilities"]["gpt-5.6"]
    assert "supported_efforts" not in caps
    assert "can_disable_reasoning" not in caps


def test_openrouter_uses_its_own_catalog(monkeypatch):
    """The reader is chosen per provider row, not hardcoded to one aggregator."""
    _patch_catalog(
        monkeypatch,
        {"x-ai/grok-5": {"supports_reasoning": True, "mandatory": True}},
        provider="openrouter",
    )
    rows = [{"slug": "openrouter", "models": ["x-ai/grok-5"]}]
    inv._apply_capabilities(rows)

    assert rows[0]["capabilities"]["x-ai/grok-5"]["can_disable_reasoning"] is False


def test_catalog_failure_never_breaks_the_picker(monkeypatch):
    """A raising catalog reader degrades to "unknown", not to a broken payload."""
    monkeypatch.setattr(models_mod, "model_supports_fast_mode", lambda model: False)
    monkeypatch.setattr(models_reasoning_caps, "warm_nous_reasoning_caps_async", lambda: None)

    def _boom(model, **kw):
        raise RuntimeError("catalog exploded")

    monkeypatch.setattr(models_reasoning_caps, "nous_model_reasoning_capabilities", _boom)
    rows = [{"slug": "nous", "models": ["deepseek/deepseek-v4-pro"]}]
    inv._apply_capabilities(rows)

    caps = rows[0]["capabilities"]["deepseek/deepseek-v4-pro"]
    assert "supported_efforts" not in caps
    assert caps["reasoning"] is True


def test_provider_model_efforts_reach_inventory_and_wire_without_an_invented_off(monkeypatch):
    from types import SimpleNamespace

    import providers
    from agent.reasoning_effort import offered_effort_levels, route_supported_efforts

    profile = SimpleNamespace(base_url="acp://demo", model_capabilities={
        "vendor/reasoner": {"reasoning_efforts": ["low", "high", "max", "HIGH", "typo"]},
        "vendor/other": {"supports_reasoning": True},
    })
    lookup = providers.get_provider_profile
    monkeypatch.setattr(providers, "get_provider_profile", lambda name: profile if name == "demo" else lookup(name))
    rows: list[dict] = [{"slug": "demo", "api_url": profile.base_url, "models": list(profile.model_capabilities)}]
    inv._apply_capabilities(rows, metadata_config={})
    caps = rows[0]["capabilities"]
    expected = ("low", "high", "max")
    assert caps["vendor/reasoner"]["reasoning_efforts"] == list(expected)
    assert route_supported_efforts("demo", "vendor/reasoner", None, profile.base_url) == expected
    assert offered_effort_levels("demo", "vendor/reasoner", profile.base_url) == expected
    assert "reasoning_efforts" not in caps["vendor/other"]


def test_config_wins_and_another_endpoint_does_not_inherit_provider_levels(monkeypatch):
    from types import SimpleNamespace

    import providers
    from agent.reasoning_effort import explicit_route_efforts

    url = "https://one.example/v1"
    profile = SimpleNamespace(base_url=url, model_capabilities={"demo-m": {"reasoning_efforts": ["low", "max"]}})
    monkeypatch.setattr(providers, "get_provider_profile", lambda name: profile if name == "demo" else None)
    config = {"providers": {"demo": {"base_url": url, "models": {"demo-m": {"reasoning_efforts": ["high"]}}}}}
    assert explicit_route_efforts("demo", "demo-m", url, config) == ("none", "high")
    assert not explicit_route_efforts("demo", "demo-m", "https://two.example/v1", {})
    assert not explicit_route_efforts("other", "demo-m", None, {})


def test_declared_model_levels_reach_the_picker_from_the_clamp_resolver(monkeypatch):
    """A model's own ``reasoning_efforts`` declaration (#164122) is what the menus offer: the
    payload carries exactly the levels the entry clamp accepts, and nothing for undeclared models."""
    import os
    from pathlib import Path

    from agent.reasoning_effort import route_supported_efforts

    monkeypatch.setattr(models_mod, "model_supports_fast_mode", lambda model: False)
    base_url = "http://127.0.0.1:8080/v1"
    (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(
        "providers:\n  qwen-local:\n"
        f"    base_url: {base_url}\n"
        "    models:\n"
        "      Qwen4-35B-A3B:\n        reasoning_efforts: [low, high, xhigh]\n"
        "      Other-Model:\n        context_length: 32768\n"
    )
    rows = [{"slug": "qwen-local", "api_url": base_url, "models": ["Qwen4-35B-A3B", "Other-Model"]}]
    inv._apply_capabilities(rows)

    caps = rows[0]["capabilities"]
    assert caps["Qwen4-35B-A3B"]["reasoning_efforts"] == list(
        route_supported_efforts("qwen-local", "Qwen4-35B-A3B", None, base_url)) == ["none", "low", "high", "xhigh"]
    assert "reasoning_efforts" not in caps["Other-Model"]


def test_moa_presets_offer_no_effort_or_speed_controls():
    """MoA presets read effort from their own slots, never the session dial: the picker must not
    put an effort badge or speed toggle on them now that they list as a normal provider group."""
    rows = [{"slug": "moa", "models": ["default", "BeastMode"]}]
    inv._apply_capabilities(rows)

    assert rows[0]["capabilities"] == {
        "default": {"fast": False, "reasoning": False},
        "BeastMode": {"fast": False, "reasoning": False},
    }
