import pytest

from hermes_cli import providers
from hermes_cli.model_switch import list_authenticated_providers, switch_model
from hermes_cli.providers import resolve_provider_full


def _picker_rows(monkeypatch, custom_providers):
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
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
    resolved = resolve_provider_full(rows[0]["slug"], user_providers={}, custom_providers=[endpoint])
    assert resolved is not None
    assert resolved.name == endpoint["name"]
    assert resolved.base_url == endpoint["base_url"]


@pytest.mark.parametrize("grouped_first", [True, False])
def test_picker_rows_resolve_to_their_own_group_in_both_collision_orders(monkeypatch, grouped_first):
    grouped = {
        "name": "Lab - Local Qwen",
        "base_url": "http://127.0.0.1:18300/v1",
        "api_key": "key-grouped",
        "model": "local-qwen",
        "discover_models": False,
    }
    exact = {
        "name": "Lab",
        "base_url": "http://127.0.0.1:18301/v1",
        "api_key": "key-exact",
        "model": "exact-model",
        "discover_models": False,
    }
    endpoints = [grouped, exact] if grouped_first else [exact, grouped]
    rows = _picker_rows(monkeypatch, endpoints)
    assert [row["slug"] for row in rows] == ["custom:lab", "custom:lab-2"]
    for row, endpoint in zip(rows, endpoints):
        resolved = resolve_provider_full(row["slug"], user_providers={}, custom_providers=endpoints)
        assert resolved is not None
        assert resolved.name == endpoint["name"]
        assert resolved.base_url == endpoint["base_url"]


def test_picker_rows_with_different_credentials_resolve_to_their_own_group(monkeypatch):
    endpoints = [
        {
            "name": "Lab - Key A",
            "base_url": "http://127.0.0.1:18300/v1",
            "api_key": "key-a",
            "model": "model-a",
            "discover_models": False,
        },
        {
            "name": "Lab - Key B",
            "base_url": "http://127.0.0.1:18300/v1",
            "api_key": "key-b",
            "model": "model-b",
            "discover_models": False,
        },
    ]
    rows = _picker_rows(monkeypatch, endpoints)
    assert [row["slug"] for row in rows] == ["custom:lab", "custom:lab-2"]
    for row, endpoint in zip(rows, endpoints):
        resolved = resolve_provider_full(row["slug"], user_providers={}, custom_providers=endpoints)
        assert resolved is not None
        assert resolved.name == endpoint["name"]
        assert resolved.base_url == endpoint["base_url"]


def test_switch_model_with_emitted_group_slugs_uses_each_endpoints_route_and_overrides(
        monkeypatch, tmp_path):
    endpoints = [
        {
            "name": "Lab - Local Qwen",
            "base_url": "http://127.0.0.1:18300/v1",
            "api_key": "key-grouped",
            "model": "local-qwen",
            "discover_models": False,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
        },
        {
            "name": "Lab",
            "base_url": "http://127.0.0.1:18301/v1",
            "api_key": "key-exact",
            "model": "exact-model",
            "discover_models": False,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        },
    ]
    home = tmp_path / "hermes-home"
    home.mkdir()
    (home / "config.yaml").write_text(
        "custom_providers:\n"
        "  - name: Lab - Local Qwen\n"
        "    base_url: http://127.0.0.1:18300/v1\n"
        "    api_key: key-grouped\n"
        "    model: local-qwen\n"
        "    discover_models: false\n"
        "    extra_body:\n"
        "      chat_template_kwargs:\n"
        "        enable_thinking: true\n"
        "  - name: Lab\n"
        "    base_url: http://127.0.0.1:18301/v1\n"
        "    api_key: key-exact\n"
        "    model: exact-model\n"
        "    discover_models: false\n"
        "    extra_body:\n"
        "      chat_template_kwargs:\n"
        "        enable_thinking: false\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    rows = _picker_rows(monkeypatch, endpoints)
    assert [row["slug"] for row in rows] == ["custom:lab", "custom:lab-2"]
    monkeypatch.setattr(
        "hermes_cli.models_validate.validate_requested_model",
        lambda *a, **k: {"accepted": True, "persist": True, "recognized": True, "message": None},
    )
    monkeypatch.setattr("hermes_cli.model_switch.get_model_info", lambda *a, **k: None)
    monkeypatch.setattr("hermes_cli.model_switch.get_model_capabilities", lambda *a, **k: None)

    for row, endpoint in zip(rows, endpoints):
        result = switch_model(
            raw_input=endpoint["model"],
            current_provider="openrouter",
            current_model="anthropic/claude-sonnet-4",
            current_base_url="https://openrouter.ai/api/v1",
            current_api_key="sk-or",
            explicit_provider=row["slug"],
            user_providers={},
            custom_providers=endpoints,
        )
        assert result.success is True
        assert result.new_model == endpoint["model"]
        assert result.base_url == endpoint["base_url"]
        assert result.api_key == endpoint["api_key"]
        assert result.request_overrides == {"extra_body": endpoint["extra_body"]}
