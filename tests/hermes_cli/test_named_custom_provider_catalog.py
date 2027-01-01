"""Direct catalog lookup for named custom providers (``custom:<key>``) — #100088.

``provider_model_ids("custom:<key>")`` must resolve the same entry the runtime routes to,
probe that entry's own endpoint with its own scoped credential, and follow the picker's
discovery contract: ``discover_models: false`` skips the probe, structured ``models:``
declarations are parsed, and a keyless local Ollama endpoint still discovers natively.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from hermes_cli.config import atomic_config_write, get_config_path
from hermes_cli.models import cached_provider_model_ids, provider_model_ids


def _write_config(cfg: dict) -> None:
    atomic_config_write(get_config_path(), cfg)


def _fake_fetch(monkeypatch, result=None):
    calls: list[dict] = []

    def fake(api_key, api_url, native_catalog_provider, preserve_native_models, *,
             headers=None, timeout=5.0, api_mode=None, cache=True):
        calls.append({
            "api_key": api_key, "api_url": api_url,
            "native_catalog_provider": native_catalog_provider,
            "preserve_native_models": preserve_native_models,
            "headers": headers, "api_mode": api_mode,
        })
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr("hermes_cli.model_switch_providers._fetch_picker_live_models", fake)
    return calls


def test_named_provider_probes_own_endpoint_with_its_scoped_key(monkeypatch):
    monkeypatch.setenv("OTHER_KEY", "other-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-openai")
    _write_config({
        "model": {
            "provider": "custom:active", "default": "active-model",
            "base_url": "https://active.example/v1", "api_key": "global-model-secret",
        },
        "providers": {
            "active": {
                "name": "Active", "base_url": "https://active.example/v1",
                "api_key": "active-inline", "models": {"active-model": {}},
            },
            "other": {
                "name": "Other", "base_url": "https://other.example/v1",
                "key_env": "OTHER_KEY", "models": {"other-model": {}},
            },
        },
    })
    calls = _fake_fetch(monkeypatch, ["live-other"])

    assert provider_model_ids("custom:other", force_refresh=True) == ["live-other"]
    assert len(calls) == 1
    assert calls[0]["api_url"] == "https://other.example/v1"
    assert calls[0]["api_key"] == "other-secret"


def test_active_named_provider_uses_its_entry_not_global_model_block(monkeypatch):
    """The persisted model.base_url copy must not turn the named route into a keyless relay."""
    _write_config({
        "model": {
            "provider": "custom:active", "default": "active-model",
            "base_url": "https://active.example/v1", "api_key": "global-model-secret",
        },
        "providers": {
            "active": {
                "name": "Active", "base_url": "https://active.example/v1",
                "api_key": "active-inline", "models": {"active-model": {}},
            },
        },
    })
    calls = _fake_fetch(monkeypatch, None)

    assert provider_model_ids("custom:active", force_refresh=True) == ["active-model"]
    assert calls[0]["api_url"] == "https://active.example/v1"
    assert calls[0]["api_key"] == "active-inline"


def test_missing_named_provider_never_probes_active_endpoint(monkeypatch):
    _write_config({
        "model": {
            "provider": "custom:active", "default": "active-model",
            "base_url": "https://active.example/v1",
        },
        "providers": {
            "active": {"base_url": "https://active.example/v1", "api_key": "active-inline"},
        },
    })
    calls = _fake_fetch(monkeypatch, AssertionError("unrelated endpoint probed"))

    assert provider_model_ids("custom:missing", force_refresh=True) == []
    assert calls == []


@pytest.mark.parametrize("url_field", ["base_url", "api", "url"])
def test_named_provider_reads_every_supported_address_spelling(monkeypatch, url_field):
    _write_config({
        "providers": {
            "lab": {url_field: "https://lab.example/v1", "api_key": "lab-key",
                    "models": ["lab-model"]},
        },
    })
    calls = _fake_fetch(monkeypatch, None)

    assert provider_model_ids("custom:lab", force_refresh=True) == ["lab-model"]
    assert calls[0]["api_url"] == "https://lab.example/v1"
    assert calls[0]["api_key"] == "lab-key"


@pytest.mark.parametrize(("models_field", "expected"), [
    ("solo", ["solo"]),
    (
        ["a", {"id": "b", "name": "Bee"}, {"name": "c"}, {"id": "", "name": "d"}, {"id": "a"}],
        ["a", "b", "c", "d"],
    ),
    ({"x": {}, "y": {"context_length": 500000}}, ["x", "y"]),
])
@pytest.mark.parametrize("discover_models", [False, "false", "no", "0"])
def test_disabled_discovery_returns_declared_ids_without_probe(
    monkeypatch, models_field, expected, discover_models
):
    _write_config({
        "providers": {
            "lab": {
                "base_url": "https://lab.example/v1", "api_key": "lab-key",
                "discover_models": discover_models, "models": models_field,
            },
        },
    })
    calls = _fake_fetch(monkeypatch, AssertionError("discovery was disabled"))

    assert provider_model_ids("custom:lab", force_refresh=True) == expected
    assert calls == []


def test_live_discovery_empty_falls_back_to_structured_declared_ids(monkeypatch):
    _write_config({
        "providers": {
            "lab": {
                "base_url": "https://lab.example/v1", "api_key": "lab-key",
                "models": [{"id": "m1"}, {"name": "m2"}, "m3"],
            },
        },
    })
    calls = _fake_fetch(monkeypatch, None)

    assert provider_model_ids("custom:lab", force_refresh=True) == ["m1", "m2", "m3"]
    assert len(calls) == 1
    assert calls[0]["api_key"] == "lab-key"


def test_keyless_explicit_catalog_skips_live_probe(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-openai")
    _write_config({
        "providers": {
            "lab": {
                "base_url": "https://lab.example/v1",
                "models": ["one", "two"],
            },
        },
    })
    calls = _fake_fetch(monkeypatch, AssertionError("keyless explicit catalog was probed"))

    assert provider_model_ids("custom:lab", force_refresh=True) == ["one", "two"]
    assert calls == []


def test_keyless_named_ollama_discovers_native_catalog(monkeypatch):
    """Named custom Ollama without an API key still discovers via native ``/api/tags``."""
    _write_config({
        "providers": {
            "ollama": {
                "name": "Ollama",
                "base_url": "http://127.0.0.1:11434/v1",
            },
        },
    })
    from hermes_cli import models_local

    seen = []

    def fake_ollama(base_url=None, timeout=2.0, headers=None):
        seen.append(base_url)
        return ["qwen3:1.7b"]

    monkeypatch.setattr(models_local, "fetch_ollama_local_models", fake_ollama)

    assert provider_model_ids("custom:ollama", force_refresh=True) == ["qwen3:1.7b"]
    assert seen and seen[0].startswith("http://127.0.0.1:11434")


def test_named_provider_catalog_does_not_reuse_another_providers_key(monkeypatch):
    """A keyless named entry must not inherit the active provider's or global model key."""
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-openai")
    _write_config({
        "model": {
            "provider": "custom:active", "default": "active-model",
            "base_url": "https://active.example/v1", "api_key": "global-model-secret",
        },
        "providers": {
            "active": {
                "base_url": "https://active.example/v1",
                "api_key": "active-inline", "models": {"active-model": {}},
            },
            "keyless": {
                "base_url": "https://keyless.example/v1",
                "models": {"keyless-model": {}},
            },
        },
    })
    calls = _fake_fetch(monkeypatch, None)

    assert provider_model_ids("custom:keyless", force_refresh=True) == ["keyless-model"]
    assert calls[0]["api_url"] == "https://keyless.example/v1"
    assert calls[0]["api_key"] == ""


def test_named_provider_catalog_ignores_disabled_entry(monkeypatch):
    _write_config({
        "providers": {
            "off": {
                "base_url": "https://off.example/v1", "api_key": "off-key",
                "enabled": False, "models": ["off-model"],
            },
        },
    })
    calls = _fake_fetch(monkeypatch, AssertionError("disabled entry was probed"))

    assert provider_model_ids("custom:off", force_refresh=True) == []
    assert calls == []


def test_named_provider_force_refresh_bypasses_cached_catalog(monkeypatch):
    _write_config({
        "providers": {
            "lab": {"base_url": "https://lab.example/v1", "api_key": "lab-key",
                    "models": ["fallback"]},
        },
    })
    results = iter([["m1"], ["m2"]])
    calls = []

    def fake_fetch_api_models(api_key, base_url, **kwargs):
        calls.append((api_key, base_url))
        return next(results)

    monkeypatch.setattr("hermes_cli.models.fetch_api_models", fake_fetch_api_models)

    assert provider_model_ids("custom:lab", force_refresh=True) == ["m1"]
    assert provider_model_ids("custom:lab", force_refresh=True) == ["m2"]
    assert calls == [("lab-key", "https://lab.example/v1"), ("lab-key", "https://lab.example/v1")]


def test_legacy_custom_providers_entry_catalog(monkeypatch):
    monkeypatch.setenv("LEGACY_KEY", "legacy-secret")
    _write_config({
        "custom_providers": [{
            "name": "Legacy Lab", "base_url": "https://legacy.example/v1",
            "key_env": "LEGACY_KEY", "discover_models": False,
            "models": [{"id": "legacy-model"}],
        }],
    })
    calls = _fake_fetch(monkeypatch, AssertionError("disabled legacy entry was probed"))

    assert provider_model_ids("custom:legacy-lab", force_refresh=True) == ["legacy-model"]
    assert calls == []


def test_cached_named_provider_invalidates_when_entry_changes(monkeypatch):
    monkeypatch.setenv("NAMED_KEY", "key-a")
    _write_config({
        "providers": {
            "lab": {"base_url": "https://a.example/v1", "key_env": "NAMED_KEY",
                    "models": ["model-a"]},
        },
    })
    _fake_fetch(monkeypatch, None)

    assert cached_provider_model_ids("custom:lab", force_refresh=True) == ["model-a"]

    monkeypatch.setenv("NAMED_KEY", "key-b")
    _write_config({
        "providers": {
            "lab": {"base_url": "https://b.example/v1", "key_env": "NAMED_KEY",
                    "models": ["model-b"]},
        },
    })

    assert cached_provider_model_ids("custom:lab") == ["model-b"]


def test_bare_custom_provider_still_uses_model_block(monkeypatch):
    _write_config({
        "model": {
            "provider": "custom", "base_url": "https://global.example/v1",
            "api_key": "global-key",
        },
    })
    named_calls = _fake_fetch(monkeypatch, AssertionError("bare custom took the named path"))
    fetch_calls = []

    def fake_fetch_api_models(api_key, base_url, **kwargs):
        fetch_calls.append((api_key, base_url, kwargs))
        return ["global-model"]

    monkeypatch.setattr("hermes_cli.models.fetch_api_models", fake_fetch_api_models)

    assert provider_model_ids("custom", force_refresh=True) == ["global-model"]
    assert named_calls == []
    assert fetch_calls == [("global-key", "https://global.example/v1", {"api_mode": None})]
