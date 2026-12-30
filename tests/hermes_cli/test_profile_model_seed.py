"""Fresh profiles retain the selected custom endpoint, without copying its neighbors."""

import json
from pathlib import Path

import pytest

from agent.runtime_scope import bind_profile_scope
from hermes_cli.config import (
    DEFAULT_CONFIG,
    atomic_config_write,
    get_compatible_custom_providers,
    read_user_config_raw,
)
from hermes_cli.profiles import create_profile
from hermes_cli.profile_model_seed import launch_model_seed, merge_endpoint_seed, prepare_inherited_endpoint_seed
from hermes_cli import runtime_provider


@pytest.fixture
def create_from_launch(tmp_path, monkeypatch):
    """Write *source* as the launch config, create a fresh profile, return its raw config."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))

    def _create(source: dict) -> dict:
        atomic_config_write(
            home / "config.yaml",
            {**source, "_config_version": DEFAULT_CONFIG["_config_version"]},
        )
        profile = create_profile("sample-bot", no_alias=True, no_skills=True)
        return read_user_config_raw(profile / "config.yaml")

    return _create


@pytest.mark.parametrize(
    "schema,provider,url_key",
    [
        ("providers", "lab", "base_url"),
        ("providers", "custom:lab", "baseUrl"),
        ("custom_providers", "custom:display-name", "base_url"),
    ],
)
def test_fresh_profile_retains_resolvable_custom_endpoint(
    create_from_launch, monkeypatch, schema, provider, url_key
):
    endpoint = {
        "name": "Display Name",
        url_key: "http://127.0.0.1:11434/v1",
        "api_key": "${LAB_TOKEN}",
    }
    unrelated = {"name": "Unrelated", "base_url": "http://127.0.0.1:11435/v1"}
    catalog = (
        {"lab": endpoint, "other": unrelated}
        if schema == "providers"
        else [endpoint, unrelated]
    )
    source = {"model": {"provider": provider, "default": "synthetic-model"}, schema: catalog}

    created = create_from_launch(source)

    assert created["model"] == source["model"]
    copied = get_compatible_custom_providers(created)
    assert [entry["base_url"] for entry in copied] == [endpoint[url_key]]
    assert copied[0]["api_key"] == "${LAB_TOKEN}"
    monkeypatch.setattr(runtime_provider, "load_config", lambda: created)
    resolved = runtime_provider._get_named_custom_provider(provider)
    assert resolved is not None
    assert resolved["base_url"] == endpoint[url_key]


@pytest.mark.parametrize(
    "schema,provider,copied",
    [
        ("providers", "openrouter", False),
        ("custom_providers", "custom:openrouter", True),
    ],
)
def test_builtin_name_collision_only_copies_explicit_custom_selection(
    create_from_launch, schema, provider, copied
):
    endpoint = {"name": "OpenRouter", "base_url": "http://127.0.0.1:11434/v1"}
    catalog = {"other-endpoint": endpoint} if schema == "providers" else [endpoint]

    created = create_from_launch(
        {"model": {"provider": provider, "default": "synthetic-model"}, schema: catalog}
    )

    assert bool(get_compatible_custom_providers(created)) is copied


@pytest.mark.parametrize(
    "model",
    [
        {"provider": "openrouter", "default": "synthetic-model"},
        {
            "provider": "custom",
            "default": "synthetic-model",
            "base_url": "http://127.0.0.1:11434/v1",
        },
    ],
)
def test_fresh_profile_keeps_exact_key_provider_tuning(create_from_launch, model):
    selected = {model["provider"]: {"request_timeout_seconds": 150}}
    neighbor = {"neighbor": {"request_timeout_seconds": 5}}

    created = create_from_launch({"model": model, "providers": {**selected, **neighbor}})

    assert created["providers"] == selected


@pytest.mark.parametrize(
    "providers,legacy",
    [
        (
            {"lab": {"request_timeout_seconds": 150}},
            [{"name": "Lab", "base_url": "http://127.0.0.1:11434/v1"}],
        ),
        (
            {
                "other": {"name": "Lab", "base_url": "http://127.0.0.1:11434/v1"},
                "lab": {"base_url": "http://127.0.0.1:11435/v1"},
            },
            [],
        ),
    ],
)
def test_model_seed_keeps_runtime_endpoint_selection(monkeypatch, providers, legacy):
    source = {
        "model": {"provider": "lab", "default": "synthetic-model"},
        "providers": providers,
        "custom_providers": legacy,
    }
    monkeypatch.setattr(runtime_provider, "load_config", lambda: source)
    selected = runtime_provider._get_named_custom_provider("lab")
    assert selected is not None

    seed = launch_model_seed(source)

    assert len(seed.get("providers", {})) + len(seed.get("custom_providers", [])) == 1
    monkeypatch.setattr(runtime_provider, "load_config", lambda: seed)
    inherited = runtime_provider._get_named_custom_provider("lab")
    assert inherited is not None
    assert inherited["base_url"] == selected["base_url"]


def test_model_seed_selects_env_referenced_provider(monkeypatch):
    monkeypatch.setenv("LAB_PROVIDER", "custom:lab")
    endpoint = {"base_url": "http://127.0.0.1:11434/v1"}
    source = {
        "model": {"provider": "${LAB_PROVIDER}", "default": "synthetic-model"},
        "providers": {"lab": endpoint, "other": {"base_url": "http://127.0.0.1:1/v1"}},
    }

    seed = launch_model_seed(source)

    assert seed == {"model": source["model"], "providers": {"lab": endpoint}}


@pytest.mark.parametrize(
    "schema,endpoint",
    [
        ("providers", {"name": "${LAB_NAME}", "base_url": "http://127.0.0.1:11434/v1"}),
        ("custom_providers", {"name": "${LAB_NAME}", "base_url": "http://127.0.0.1:11434/v1"}),
        ("custom_providers", {"name": "Lab", "base_url": "${LAB_URL}"}),
    ],
)
def test_model_seed_matches_env_referenced_endpoint_names(monkeypatch, schema, endpoint):
    monkeypatch.setenv("LAB_NAME", "Lab")
    monkeypatch.setenv("LAB_URL", "http://127.0.0.1:11434/v1")
    catalog = {"gateway": endpoint} if schema == "providers" else [endpoint]
    source = {"model": {"provider": "custom:lab", "default": "synthetic-model"}, schema: catalog}

    seed = launch_model_seed(source)

    assert seed == source
    dst = {"providers": {"stale": {"name": "lab", "base_url": "http://127.0.0.1:1/v1"}}}
    assert "stale" not in merge_endpoint_seed(dst, seed).get("providers", {})


def test_model_seed_uses_supplied_config_without_reading_credentials(monkeypatch):
    import hermes_cli.runtime_provider_custom as custom_runtime

    def unexpected_read(*args, **kwargs):
        pytest.fail(
            "model seed must use the supplied config without resolving credentials"
        )

    monkeypatch.setattr(runtime_provider, "load_config", unexpected_read)
    monkeypatch.setattr(custom_runtime, "get_secret_str", unexpected_read)
    source = {
        "model": {"provider": "custom:lab", "default": "synthetic-model"},
        "providers": {
            "lab": {
                "api": "http://127.0.0.1:11434/v1",
                "key_env": "LAB_TOKEN",
                "api_key": "${LAB_TOKEN}",
            }
        },
    }

    seed = launch_model_seed(source)

    assert seed == source


@pytest.mark.parametrize("section", ["providers", "custom_providers"])
@pytest.mark.parametrize("provider", ["custom", "vllm"])
def test_model_seed_carries_the_entry_a_bare_custom_url_matches(section, provider, monkeypatch):
    monkeypatch.setenv("LAB_URL", URL)
    entry = {"name": "Lab", "base_url": "${LAB_URL}", "key_env": "LAB_TOKEN"}
    other = {"name": "Other", "base_url": URL + "x"}
    model = {"provider": provider, "default": "synthetic-model", "base_url": URL + "/"}
    source = {"model": model, section: {"other": other, "lab": entry} if section == "providers" else [other, entry]}

    seed = launch_model_seed(source)

    assert seed == {"model": model, section: {"lab": entry} if section == "providers" else [entry]}


def test_model_seed_carries_bare_custom_tuning_beside_the_matched_entry():
    tuning, entry = {"request_timeout_seconds": 150}, {"base_url": URL, "key_env": "LAB_TOKEN"}
    model = {"provider": "custom", "default": "synthetic-model", "base_url": URL}
    source = {"model": model, "providers": {"custom": tuning, "lab": entry}}

    seed, claimed = prepare_inherited_endpoint_seed(source)

    assert seed == source and claimed and "custom" not in claimed


@pytest.mark.parametrize("provider", ["custom", "vllm", "ollama"])
@pytest.mark.parametrize("own, carried", [(None, None), ("OWN_TOKEN", "own")])
def test_model_seed_never_carries_another_accounts_entry(own, carried, provider):
    providers = {"second": {"base_url": URL, "key_env": "SECOND_TOKEN"}}
    if own:
        providers["own"] = {"base_url": URL, "key_env": own}
    model = {"provider": provider, "default": "synthetic-model", "base_url": URL, "key_env": "OWN_TOKEN"}

    seed = launch_model_seed({"model": model, "providers": providers})

    assert seed["model"] == model and model["provider"] == provider
    assert list(seed.get("providers", {})) == ([carried] if carried else [])


URL = "http://127.0.0.1:11434/v1"
LAB = {"provider": "custom:lab", "default": "synthetic-model"}


@pytest.mark.parametrize(
    "seed,dst,expected",
    [
        # Cross-schema: a seeded legacy entry evicts a same-named keyed entry (keyed wins at runtime).
        (
            {"custom_providers": [{"name": "Lab", "base_url": URL}]},
            {"providers": {"stale": {"name": "lab", "base_url": URL + "x"}}},
            {"providers": {}, "custom_providers": [{"name": "Lab", "base_url": URL}]},
        ),
        # The same key claims the identity whatever its URL shape.
        (
            {"custom_providers": [{"name": "Lab", "base_url": URL}]},
            {"providers": {"lab": {"base_url": "localhost:9999/v1"}}},
            {"providers": {}, "custom_providers": [{"name": "Lab", "base_url": URL}]},
        ),
        # A camelCase ``baseUrl`` seed resolves, so it claims its identities.
        (
            {"custom_providers": [{"name": "Lab", "baseUrl": URL}]},
            {"providers": {"lab": {"base_url": URL + "x"}}},
            {"providers": {}, "custom_providers": [{"name": "Lab", "baseUrl": URL}]},
        ),
        # A disabled legacy seed is still live at runtime and evicts a keyed shadow.
        (
            {"custom_providers": [{"name": "Lab", "base_url": URL, "enabled": False}]},
            {"providers": {"lab": {"base_url": URL + "x"}}},
            {
                "providers": {},
                "custom_providers": [{"name": "Lab", "base_url": URL, "enabled": False}],
            },
        ),
        # Same-identity destination entries go even when they could not win on their own:
        # URL-less tuning and disabled entries (the pin step resolves names with other rules).
        (
            {"custom_providers": [{"name": "Lab", "base_url": URL}]},
            {
                "providers": {
                    "lab": {"request_timeout_seconds": 9},
                    "old": {"name": "lab", "base_url": URL + "x", "enabled": False},
                }
            },
            {"providers": {}, "custom_providers": [{"name": "Lab", "base_url": URL}]},
        ),
        # Unrelated destination entries are kept.
        (
            {"custom_providers": [{"name": "Lab", "base_url": URL}]},
            {"providers": {"other": {"base_url": URL + "x"}}},
            {
                "providers": {"other": {"base_url": URL + "x"}},
                "custom_providers": [{"name": "Lab", "base_url": URL}],
            },
        ),
    ],
)
def test_merge_endpoint_seed_drops_same_identity_entries(seed, dst, expected):
    merged = merge_endpoint_seed(dst, {"model": LAB, **seed})

    assert merged == expected
    resolved = runtime_provider._get_named_custom_provider(
        "custom:lab", config=merged, resolve_credentials=False
    )
    assert resolved["base_url"] == URL


def test_merge_endpoint_seed_tuning_seed_replaces_only_its_key():
    seed = {
        "model": {"provider": "custom", "default": "synthetic-model", "base_url": URL},
        "providers": {"custom": {"request_timeout_seconds": 5}},
    }
    dst = {"providers": {"local": {"name": "custom", "base_url": URL + "x"}}}

    assert merge_endpoint_seed(dst, seed)["providers"] == {
        "custom": {"request_timeout_seconds": 5},
        "local": {"name": "custom", "base_url": URL + "x"},
    }


KEY = "sk-or-fixture-key-1234"


@pytest.fixture
def add_with_model(tmp_path, monkeypatch):
    """Run the real config command, then Add a bundled agent from that launch profile."""
    from hermes_cli import agent_catalog, plugin_catalog, profiles
    from hermes_cli.config import set_config_value
    from hermes_cli.marketplace.install import install_agent

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(profiles, "_notify_multiplexer", lambda name: None)
    monkeypatch.setattr(profiles, "_maybe_register_gateway_service", lambda name: None)
    for module in (agent_catalog, plugin_catalog):
        monkeypatch.setattr(module, "fetch_live_catalog", lambda **kwargs: None)
    for name in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    def _add(env: str = "", auth: dict | None = None, model: str = "example/model"):
        (home / ".env").write_text(env)
        if auth is not None:
            (home / "auth.json").write_text(json.dumps({"version": 1, **auth}))
        set_config_value("model", model)
        assert read_user_config_raw(home / "config.yaml")["model"] == model
        return install_agent("x-pulse", "pulse")

    return _add


def _route(home):
    with bind_profile_scope(home, hydrate_secrets=False):
        return runtime_provider.resolve_runtime_provider()


@pytest.mark.parametrize("variable", ["OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY"])
def test_add_names_the_key_a_plain_text_model_needs(add_with_model, variable):
    result = add_with_model(f"{variable}={KEY}\n")
    assert _route(result.path.parent.parent)["api_key"] == KEY
    assert result.warnings == [
        f"The selected model needs {variable}. Set it for this agent before starting a chat."
    ]
    # Doing what the warning says is enough.
    (result.path / ".env").write_text(f"{variable}={KEY}\n")
    assert _route(result.path)["api_key"] == KEY


def test_add_names_the_key_of_the_provider_the_launch_env_selects(add_with_model):
    env = f"HERMES_INFERENCE_PROVIDER=deepseek\nDEEPSEEK_API_KEY={KEY}\nOPENROUTER_API_KEY=other-key\n"
    [warning] = add_with_model(env).warnings
    assert "DEEPSEEK_API_KEY" in warning


def test_add_asks_nothing_when_a_plain_text_models_login_is_shared(add_with_model):
    row = {"id": "one", "label": "one", "source": "manual", "auth_type": "api_key", "access_token": KEY}
    result = add_with_model(auth={"credential_pool": {"openrouter": [row]}})
    assert result.warnings == []
    assert _route(result.path)["api_key"] == KEY


def test_a_portal_login_answers_for_a_plain_text_model(add_with_model):
    login = {"access_token": "fixture-token", "refresh_token": "fixture-refresh"}
    result = add_with_model(auth={"active_provider": "nous", "providers": {"nous": login}})
    assert result.warnings == []
