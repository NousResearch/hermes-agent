"""A Desktop picker slug must select the same configured route through /model (#160497)."""

import pytest

import hermes_yaml as yaml
from hermes_cli import providers
from hermes_cli.model_switch import list_authenticated_providers, switch_model
from hermes_cli.providers import resolve_provider_full


def _picker_rows(monkeypatch, custom_providers):
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    monkeypatch.setattr("hermes_cli.model_catalog.get_catalog", lambda **kwargs: {})
    monkeypatch.setattr(providers, "HERMES_OVERLAYS", {})
    rows = list_authenticated_providers(
        user_providers={},
        custom_providers=custom_providers,
        probe_custom_providers=False,
    )
    return [row for row in rows if row.get("is_user_defined") and row["name"] == "Lab"]


@pytest.mark.parametrize("separator", [" - ", " — "])
def test_legacy_picker_group_slug_resolves_to_its_configured_provider(monkeypatch, separator):
    endpoint = {
        "name": f"Lab{separator}Local Qwen",
        "base_url": "http://127.0.0.1:18300/v1",
        "model": "local-qwen",
        "discover_models": False,
    }
    rows = _picker_rows(monkeypatch, [endpoint])
    assert len(rows) == 1
    assert rows[0]["slug"] == "custom:lab"
    resolved = resolve_provider_full(rows[0]["slug"], user_providers={}, custom_providers=[endpoint])
    assert resolved is not None
    assert resolved.name == endpoint["name"]
    assert resolved.base_url == endpoint["base_url"]
    assert resolve_provider_full("custom:lab-2", user_providers={}, custom_providers=[endpoint]) is None


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("first_name", "port"), [
    ("Lab", 18301), ("Lab", 18300), ("Lab - Key A", 18300),
], ids=["exact-name", "exact-name-shared-url", "shared-url"])
def test_switch_model_with_emitted_group_slugs_uses_each_endpoints_route_and_overrides(
        monkeypatch, tmp_path, first_name, port, reverse):
    first = {
        "name": first_name,
        "base_url": f"http://127.0.0.1:{port}/v1",
        "api_key": "key-a",
        "model": "model-a",
        "discover_models": False,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    second = {
        "name": "Lab - Local Qwen",
        "base_url": "http://127.0.0.1:18300/v1",
        "api_key": "key-b",
        "model": "local-qwen",
        "discover_models": False,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
    }
    endpoints = [second, first] if reverse else [first, second]
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump({"custom_providers": endpoints}), encoding="utf-8")
    monkeypatch.setattr("hermes_cli.model_switch.get_model_info", lambda *a, **k: None)
    monkeypatch.setattr("hermes_cli.model_switch.get_model_capabilities", lambda *a, **k: None)

    rows = _picker_rows(monkeypatch, endpoints)
    assert len(rows) == 2
    by_slug = {row["slug"]: row for row in rows}
    assert set(by_slug) == {"custom:lab", "custom:lab-2"}
    for slug, endpoint in (("custom:lab", first), ("custom:lab-2", second)):
        row = by_slug[slug]
        assert row["models"] == [endpoint["model"]]
        resolved = resolve_provider_full(row["slug"], user_providers={}, custom_providers=endpoints)
        assert resolved is not None
        assert resolved.id == providers.custom_provider_slug(endpoint["name"])
        assert resolved.name == endpoint["name"]
        assert resolved.base_url == endpoint["base_url"]

        result = switch_model(
            raw_input=row["models"][0],
            current_provider="openrouter",
            current_model="previous-model",
            current_base_url="https://previous.example/v1",
            current_api_key="previous-key",
            explicit_provider=row["slug"],
            user_providers={},
            custom_providers=endpoints,
        )
        assert result.success, result.error_message
        assert result.target_provider == resolved.id
        assert result.new_model == endpoint["model"]
        assert result.base_url == endpoint["base_url"]
        assert result.api_key == endpoint["api_key"]
        assert result.request_overrides == {"extra_body": endpoint["extra_body"]}
