"""Auxiliary clients for OpenCode Zen/Go follow the per-model wire table the main runtime uses (#98799).

The relay serves Responses-only, Anthropic-wire and chat/completions models behind one provider, so
the transport must be derived from the resolved model — a provider-level or persisted ``api_mode``
is stale for every other model.
"""

from __future__ import annotations

import pytest
from openai import OpenAI

from agent import auxiliary_client as aux


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "sk-go-test")
    monkeypatch.setenv("OPENCODE_ZEN_API_KEY", "sk-zen-test")
    (home / "config.yaml").write_text(
        "custom_providers:\n"
        "  - name: opencode-go-bridge\n"
        "    base_url: https://opencode.ai/zen/go/v1\n"
        "    api_key: sk-bridge\n"
        "  - name: opencode-go-pinned\n"
        "    base_url: https://opencode.ai/zen/go/v1\n"
        "    api_key: sk-pinned\n"
        "    api_mode: chat_completions\n"
    )
    return home


_WIRE_BY_MODEL = [
    ("gpt-5.6-luna", aux.CodexAuxiliaryClient),
    ("minimax-m2.5", aux.AnthropicAuxiliaryClient),
    ("glm-5", OpenAI),
]


@pytest.mark.parametrize("model, expected", _WIRE_BY_MODEL)
@pytest.mark.parametrize("stale_api_mode", [None, "chat_completions"])
def test_builtin_opencode_go_client_follows_the_model_not_the_persisted_mode(model, expected, stale_api_mode):
    client, resolved = aux.resolve_provider_client("opencode-go", model=model, api_mode=stale_api_mode)
    assert resolved == model
    assert type(client) is expected
    async_client, _ = aux.resolve_provider_client("opencode-go", model=model, api_mode=stale_api_mode, async_mode=True)
    assert (type(async_client) is aux.AsyncCodexAuxiliaryClient) == (expected is aux.CodexAuxiliaryClient)


@pytest.mark.parametrize("model, expected", _WIRE_BY_MODEL)
def test_named_custom_opencode_family_entry_follows_the_model(model, expected):
    """An ``opencode-go-*`` custom entry without an api_mode of its own gets each model's wire, like main."""
    client, resolved = aux.resolve_provider_client("custom:opencode-go-bridge", model=model)
    assert resolved == model
    assert type(client) is expected
    if expected is aux.AnthropicAuxiliaryClient:
        assert str(client._real_client.base_url).rstrip("/") == "https://opencode.ai/zen/go"
    else:
        base = client._real_client.base_url if expected is aux.CodexAuxiliaryClient else client.base_url
        assert str(base).rstrip("/") == "https://opencode.ai/zen/go/v1"


def test_named_custom_opencode_family_entry_with_declared_api_mode_is_honoured():
    """An entry that declares ``api_mode`` keeps it — the main runtime only re-derives when the entry has none."""
    client, resolved = aux.resolve_provider_client("custom:opencode-go-pinned", model="gpt-5.6-luna")
    assert resolved == "gpt-5.6-luna"
    assert type(client) is OpenAI
    assert str(client.base_url).rstrip("/") == "https://opencode.ai/zen/go/v1"


def test_explicit_base_url_opencode_go_glm5_heals_family_path(monkeypatch):
    """An explicit Zen URL on opencode-go heals to the Go relay, like the main runtime."""
    monkeypatch.setenv("OPENCODE_GO_BASE_URL", "https://opencode.ai/inference/go")
    client, resolved = aux.resolve_provider_client(
        "opencode-go", model="glm-5", explicit_base_url="https://opencode.ai/zen/v1"
    )
    assert resolved == "glm-5"
    assert type(client) is OpenAI
    assert str(client.base_url).rstrip("/") == "https://opencode.ai/zen/go/v1"


@pytest.mark.parametrize("model, expected_cls", [("glm-5", OpenAI), ("gpt-5.6-luna", aux.CodexAuxiliaryClient)])
def test_explicit_opencode_root_base_url_heals_for_openai_wires(model, expected_cls):
    """A per-task/fallback OpenCode root gets /v1 before client construction (#174401 review)."""
    client, resolved = aux.resolve_provider_client(
        "opencode-go", model=model, explicit_base_url="https://opencode.ai/inference/go"
    )
    assert resolved == model
    assert type(client) is expected_cls
    real = client._real_client if expected_cls is aux.CodexAuxiliaryClient else client
    assert str(real.base_url).rstrip("/") == "https://opencode.ai/inference/go/v1"


@pytest.mark.parametrize(
    "provider, env_var, raw_url, model, expected_cls, expected_url",
    [
        ("opencode-go", "OPENCODE_GO_BASE_URL", "https://opencode.ai/inference/go", "glm-5", OpenAI, "https://opencode.ai/inference/go/v1"),
        ("opencode-go", "OPENCODE_GO_BASE_URL", "https://opencode.ai/inference/go", "gpt-5.6-luna", aux.CodexAuxiliaryClient, "https://opencode.ai/inference/go/v1"),
        ("opencode-go", "OPENCODE_GO_BASE_URL", "https://opencode.ai/inference/go", "minimax-m2.5", aux.AnthropicAuxiliaryClient, "https://opencode.ai/inference/go"),
        ("opencode-zen", "OPENCODE_ZEN_BASE_URL", "https://opencode.ai/zen", "glm-5", OpenAI, "https://opencode.ai/zen/v1"),
        ("opencode-zen", "OPENCODE_ZEN_BASE_URL", "https://opencode.ai/zen/v1", "claude-sonnet-4-5", aux.AnthropicAuxiliaryClient, "https://opencode.ai/zen"),
    ],
)
def test_opencode_base_url_normalized_for_wire(monkeypatch, provider, env_var, raw_url, model, expected_cls, expected_url):
    """Built-in OpenCode providers normalize base_url per model wire even when env omits /v1 (#172479)."""
    monkeypatch.setenv(env_var, raw_url)
    client, resolved = aux.resolve_provider_client(provider, model=model)
    assert resolved == model
    assert type(client) is expected_cls
    actual = client.base_url if expected_cls is OpenAI else client._real_client.base_url
    assert str(actual).rstrip("/") == expected_url


def test_headless_auto_kanban_estimator_normalizes_opencode_go_base_url(monkeypatch, tmp_path):
    """Headless auto (no main_runtime, e.g. kanban_estimator) normalizes OPENCODE_GO_BASE_URL without /v1."""
    home = tmp_path / ".hermes"
    (home / "config.yaml").write_text("model:\n  provider: opencode-go\n  default: glm-5\n")
    monkeypatch.setenv("OPENCODE_GO_BASE_URL", "https://opencode.ai/inference/go")

    client, resolved = aux.resolve_provider_client("auto", task="kanban_estimator")
    assert resolved == "glm-5"
    assert type(client) is OpenAI
    assert str(client.base_url).rstrip("/") == "https://opencode.ai/inference/go/v1"

    async_client, _ = aux.resolve_provider_client("auto", task="kanban_estimator", async_mode=True)
    assert str(async_client.base_url).rstrip("/") == "https://opencode.ai/inference/go/v1"


def test_opencode_controls_custom_proxy_and_explicit_v1_and_main_runtime(monkeypatch):
    """Controls: non-opencode.ai proxy is left alone; explicit /v1 and in-session main_runtime keep /v1."""
    monkeypatch.setenv("OPENCODE_GO_BASE_URL", "https://my-proxy.internal/go")
    proxy_client, _ = aux.resolve_provider_client("opencode-go", model="glm-5")
    assert str(proxy_client.base_url).rstrip("/") == "https://my-proxy.internal/go"

    explicit_client, _ = aux.resolve_provider_client(
        "opencode-go", model="glm-5", explicit_base_url="https://opencode.ai/inference/go/v1"
    )
    assert str(explicit_client.base_url).rstrip("/") == "https://opencode.ai/inference/go/v1"

    runtime_client, _ = aux.resolve_provider_client(
        "auto",
        task="kanban_estimator",
        main_runtime={
            "provider": "opencode-go",
            "model": "glm-5",
            "base_url": "https://opencode.ai/inference/go/v1",
            "api_key": "sk-go-test",
        },
    )
    assert str(runtime_client.base_url).rstrip("/") == "https://opencode.ai/inference/go/v1"
