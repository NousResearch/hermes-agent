"""The bare ``model.provider: custom`` picker row must survive switching away.

The row is built from the session's current-provider slice when the session is
on it; otherwise it is recovered from the static config.yaml ``model:`` block
(#59702). Before that fallback existed the row vanished whenever a different
provider was active, and the unconfigured-canonical fallback substituted a
misleading 0-model placeholder in its place.
"""

import pytest

import hermes_cli.providers as providers_mod
from hermes_cli.config import get_compatible_custom_providers
from hermes_cli.model_switch import list_authenticated_providers


def test_bare_custom_row_survives_switching_away_from_it(monkeypatch):
    """Regression for #59702: the bare ``model.provider: custom`` row must not
    vanish from the picker when the session's current provider is a different
    one."""
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    monkeypatch.setattr(providers_mod, "HERMES_OVERLAYS", {})
    monkeypatch.setattr(
        "hermes_cli.config.load_config",
        lambda: {
            "model": {"default": "gpt-4o", "provider": "custom", "base_url": "https://www.ccsub.net/v1"}
        },
    )
    # The config-sourced branch serves the warm cache / falls back to the
    # config default; keep the test hermetic — no live probe.
    monkeypatch.setattr("hermes_cli.models.fetch_api_models", lambda *_a, **_kw: [])
    monkeypatch.setattr("hermes_cli.models.cached_fetch_api_models", lambda *_a, **_kw: None)

    providers = list_authenticated_providers(
        current_provider="xai",
        current_base_url="",
        current_model="grok-4",
        user_providers={},
        custom_providers=[],
        probe_custom_providers=False,
    )

    bare_custom = next((p for p in providers if p["slug"] == "custom"), None)
    assert bare_custom is not None, "bare custom endpoint row vanished after switching provider"
    assert bare_custom["name"] == "Custom endpoint"
    assert bare_custom["is_current"] is False
    assert bare_custom["models"] == ["gpt-4o"], "config default model must seed the row when no probe runs"
    assert bare_custom["api_url"] == "https://www.ccsub.net/v1"
    assert bare_custom["source"] == "model-config"


def test_bare_custom_row_config_fallback_defers_to_matching_named_entry(monkeypatch):
    """The config-sourced bare row must not duplicate a named custom_providers
    entry that already covers the same base_url (#59702)."""
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    monkeypatch.setattr(providers_mod, "HERMES_OVERLAYS", {})
    monkeypatch.setattr(
        "hermes_cli.config.load_config",
        lambda: {
            "model": {"default": "gpt-4o", "provider": "custom", "base_url": "https://www.ccsub.net/v1"}
        },
    )

    providers = list_authenticated_providers(
        current_provider="xai",
        current_base_url="",
        current_model="grok-4",
        user_providers={},
        custom_providers=[{"name": "my-endpoint", "base_url": "https://www.ccsub.net/v1", "model": "gpt-4o"}],
        probe_custom_providers=False,
    )

    assert not any(p["slug"] == "custom" for p in providers)
    assert any(p["slug"] == "custom:my-endpoint" for p in providers)


def test_bare_custom_row_config_fallback_tolerates_legacy_scalar_model(monkeypatch):
    """A legacy bare-string ``model:`` config value must not crash the picker
    (the ConfigContext loader already tolerates it)."""
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    monkeypatch.setattr(providers_mod, "HERMES_OVERLAYS", {})
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"model": "gpt-4o"})

    providers = list_authenticated_providers(
        current_provider="xai",
        current_base_url="",
        current_model="grok-4",
        user_providers={},
        custom_providers=[],
        probe_custom_providers=False,
    )

    assert not any(p["slug"] == "custom" for p in providers)


_LOCAL_URL = "http://127.0.0.1:11434/v1"


def _picker_on_local_alias(monkeypatch, provider: str, user_providers: dict, *,
                           legacy=None, switched_away=False) -> list[dict]:
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    monkeypatch.setattr(providers_mod, "HERMES_OVERLAYS", {})
    config = {
        "model": {"default": "qwen4", "provider": provider, "base_url": _LOCAL_URL},
        "providers": user_providers, "custom_providers": legacy or [],
    }
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: config)
    monkeypatch.setattr("hermes_cli.models.fetch_api_models", lambda *_a, **_kw: [])
    monkeypatch.setattr("hermes_cli.models.cached_fetch_api_models", lambda *_a, **_kw: None)
    return list_authenticated_providers(
        current_provider="xai" if switched_away else provider,
        current_base_url="" if switched_away else _LOCAL_URL, current_model="qwen4",
        user_providers=user_providers, custom_providers=get_compatible_custom_providers(config),
        probe_custom_providers=False,
    )


@pytest.mark.parametrize("alias", ["ollama", "vllm", "local"])
def test_local_server_alias_lists_the_active_bare_endpoint(monkeypatch, alias):
    """Regression for #169172: the runtime folds these aliases into bare ``custom``, so the
    picker must show the endpoint the session is actually running on."""
    providers = _picker_on_local_alias(monkeypatch, alias, {})

    current = [p for p in providers if p["is_current"]]
    assert [p["slug"] for p in current] == ["custom"]
    assert current[0]["api_url"] == _LOCAL_URL
    assert current[0]["models"][0] == "qwen4"


def test_named_provider_entry_keeps_the_alias_it_shares_a_name_with(monkeypatch):
    """A ``providers.ollama`` entry wins over the alias at runtime (named-custom rung), so the
    picker keeps that row current and adds no second, bare row for the same session."""
    providers = _picker_on_local_alias(
        monkeypatch, "ollama", {"ollama": {"base_url": _LOCAL_URL, "models": ["qwen4"]}})

    assert [p["slug"] for p in providers if p["is_current"]] == ["ollama"]
    assert not any(p["slug"] == "custom" for p in providers)


@pytest.mark.parametrize("order", [("lab", "ollama"), ("ollama", "lab")])
def test_named_alias_wins_over_stale_model_url_in_either_order(monkeypatch, order):
    other_url = "http://127.0.0.1:11435/v1"
    entries = {"lab": {"base_url": _LOCAL_URL}, "ollama": {"base_url": other_url}}
    rows = _picker_on_local_alias(monkeypatch, "ollama", {k: entries[k] for k in order})

    assert [(r["slug"], r["api_url"]) for r in rows if r["is_current"]] == [("ollama", other_url)]
    assert not any(r["slug"] == "custom" for r in rows)


@pytest.mark.parametrize("switched_away", [False, True])
def test_legacy_named_alias_never_creates_a_second_bare_row(monkeypatch, switched_away):
    legacy = [{"name": "local", "base_url": "http://127.0.0.1:11435/v1"}]
    rows = _picker_on_local_alias(monkeypatch, "local", {}, legacy=legacy, switched_away=switched_away)

    assert [(r["slug"], r["is_current"]) for r in rows if r["is_user_defined"]] == [
        ("custom:local", not switched_away)]


@pytest.mark.parametrize("switched_away", [False, True])
def test_disabled_alias_does_not_resurface_as_custom(monkeypatch, switched_away):
    rows = _picker_on_local_alias(
        monkeypatch, "ollama", {"ollama": {"enabled": False, "base_url": _LOCAL_URL}},
        switched_away=switched_away)

    assert not any(r["slug"] in {"ollama", "custom", "custom:ollama"} for r in rows)


def test_alias_url_cannot_select_between_distinct_routes(monkeypatch):
    rows = _picker_on_local_alias(monkeypatch, "vllm", {
        "red": {"base_url": _LOCAL_URL, "api_mode": "responses"},
        "blue": {"base_url": _LOCAL_URL, "api_mode": "chat_completions"},
    })
    assert {r["slug"] for r in rows if r["is_user_defined"]} == {"red", "blue"}
    assert not any(r["is_current"] for r in rows)


def test_alias_url_selects_one_group_when_models_share_a_route(monkeypatch):
    rows = _picker_on_local_alias(monkeypatch, "vllm", {
        "lab": {"base_url": _LOCAL_URL, "model": "qwen4"},
        "other": {"base_url": _LOCAL_URL + "/", "model": "qwen3"},
    })
    assert [r["slug"] for r in rows if r["is_current"]] == ["lab"]


@pytest.mark.parametrize("legacy", [False, True])
def test_repeated_display_name_selects_the_runtime_owner(monkeypatch, legacy):
    first = {"name": "ollama", "base_url": "http://127.0.0.1:11435/v1"}
    second = {"name": "ollama", "base_url": _LOCAL_URL}
    rows = _picker_on_local_alias(
        monkeypatch, "ollama", {} if legacy else {"one": first, "two": second},
        legacy=[first, second] if legacy else [])

    assert [r["api_url"] for r in rows if r["is_current"]] == [first["base_url"]]


def test_disabled_local_alias_cannot_be_claimed_by_legacy_entry(monkeypatch):
    rows = _picker_on_local_alias(
        monkeypatch, "ollama", {"ollama": {"enabled": False}},
        legacy=[{"name": "ollama", "base_url": _LOCAL_URL}])
    assert not any(r["is_current"] for r in rows)


def test_alias_url_shared_by_keyed_and_legacy_routes_is_ambiguous(monkeypatch):
    rows = _picker_on_local_alias(
        monkeypatch, "ollama", {"red": {"base_url": _LOCAL_URL, "api_mode": "responses"}},
        legacy=[{"name": "blue", "base_url": _LOCAL_URL, "api_mode": "chat_completions"}])
    assert {r["slug"] for r in rows if r["is_user_defined"]} == {"red", "custom:blue"}
    assert not any(r["is_current"] for r in rows)
