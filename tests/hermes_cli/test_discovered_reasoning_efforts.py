"""Custom model discovery supplies the picker and request clamp (#168931)."""

import json
import os
from pathlib import Path

import pytest

from agent.reasoning_effort import offered_effort_levels, route_supported_efforts
from agent.transports.chat_completions import ChatCompletionsTransport
from agent.transports.codex import _resolve_reasoning
from hermes_cli import inventory, models
from providers import get_provider_profile


URL = "http://127.0.0.1:8080/v1"


def _configure(providers):
    home = Path(os.environ["HERMES_HOME"])
    (home / "config.yaml").write_text(json.dumps({"providers": providers}))


def _wire(model, provider="lab", effort="medium"):
    return ChatCompletionsTransport().build_kwargs(
        model, [{"role": "user", "content": "Hi"}],
        provider_profile=get_provider_profile("custom"), provider_name=provider,
        base_url=URL, reasoning_config={"enabled": True, "effort": effort},
    )["reasoning_effort"]


@pytest.mark.parametrize("legacy", [False, True])
def test_discovered_levels_drive_picker_and_wire(monkeypatch, legacy):
    provider = {"name": "lab", "base_url": URL, "transport": "chat_completions", "models": {
        "override": {"reasoning_efforts": ["medium", "high"]},
    }}
    if legacy:
        home = Path(os.environ["HERMES_HOME"])
        (home / "config.yaml").write_text(json.dumps({"custom_providers": [provider]}))
    else:
        _configure({"lab": provider})
    entries = [
        {"id": "inkling", "loaded": False, "reasoning_efforts": ["minimal", "low", "high", "max", "max", "bogus", 3],
         "meta": {"reasoning_efforts": ["medium"]}},
        {"id": "nested", "meta": {
            "reasoning_efforts": ["low", "xhigh"],
            "llamaswap": {"reasoning": {"supported": True, "efforts": ["high"]}},
        }},
        {"id": "llama-reasoner", "meta": {"llamaswap": {"reasoning": {
            "supported": True, "efforts": ["high", "max", "max", "bogus"],
        }}}},
        {"id": "override", "reasoning_efforts": ["low", "max"]},
        {"id": "unknown", "reasoning_efforts": ["bogus"], "meta": {"llamaswap": {"reasoning": []}}},
    ]
    requests = []

    def get_json(url, **kwargs):
        requests.append(url)
        return {"data": entries}

    monkeypatch.setattr(models, "_get_json", get_json)
    monkeypatch.setattr("agent.models_dev.get_model_capabilities", lambda *a, **k: None)
    ids = models.cached_fetch_api_models("", URL, api_mode="chat_completions")
    assert ids == ["inkling", "nested", "llama-reasoner", "override", "unknown"]
    rows = [{"slug": "lab", "api_url": URL, "models": ids}]
    inventory._apply_capabilities(rows)
    caps = rows[0]["capabilities"]
    assert caps["inkling"]["reasoning_efforts"] == ["none", "minimal", "low", "high", "max"]
    assert caps["nested"]["reasoning_efforts"] == ["none", "low", "xhigh"]
    assert caps["llama-reasoner"]["reasoning_efforts"] == ["none", "high", "max"]
    assert caps["override"]["reasoning_efforts"] == ["none", "medium", "high"]
    assert "reasoning_efforts" not in caps["unknown"]
    assert offered_effort_levels("lab", "inkling", URL) == ("none", "minimal", "low", "high", "max")
    assert [_wire(m) for m in ids] == ["low", "low", "high", "medium", "medium"]
    for model, effort in (("inkling", "low"), ("llama-reasoner", "high")):
        assert _resolve_reasoning(model, {"provider": "lab", "base_url": URL,
            "reasoning_config": {"enabled": True, "effort": "medium"}}) == (effort, True)
    assert requests == [f"{URL}/models"]


def test_discovered_levels_follow_credentials_and_refresh(monkeypatch):
    _configure({"lab": {"base_url": URL, "api_key": "tenant-a"},
                "other": {"base_url": URL, "api_key": "tenant-b"}})
    vocabularies = {"Bearer tenant-a": ["low", "high"], "Bearer tenant-b": ["medium", "max"]}

    def get_json(url, *, headers, **kwargs):
        return {"data": [{"id": "shared", "reasoning_efforts": vocabularies[headers["Authorization"]]}]}

    monkeypatch.setattr(models, "_get_json", get_json)
    for key in ("tenant-a", "tenant-b"):
        assert models.cached_fetch_api_models(key, URL) == ["shared"]
    assert route_supported_efforts("lab", "shared", base_url=URL) == ("none", "low", "high")
    assert route_supported_efforts("other", "shared", base_url=URL) == ("none", "medium", "max")
    assert _wire("shared", "lab") == "low"
    assert _wire("shared", "other") == "medium"
    # A generic route cannot choose a tenant based on URL alone.
    assert "xhigh" in route_supported_efforts("custom", "shared", base_url=URL)
    assert "xhigh" in route_supported_efforts("unconfigured", "shared", base_url=URL)
    vocabularies["Bearer tenant-a"] = []
    models.cached_fetch_api_models("tenant-a", URL, force_refresh=True)
    assert _wire("shared", "lab") == "medium"
    assert route_supported_efforts("other", "shared", base_url=URL) == ("none", "medium", "max")
    _configure({"other": {"base_url": URL, "api_key": "tenant-b", "discover_models": False}})
    assert "low" in route_supported_efforts("other", "shared", base_url=URL)
