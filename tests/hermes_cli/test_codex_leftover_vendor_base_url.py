"""A ``model.base_url`` left over from another provider never carries the Codex credential there.

The installer's example config ships ``model.base_url: https://openrouter.ai/api/v1``; switching
``model.provider`` to ``openai-codex`` without clearing it must keep the Codex bearer on its own
endpoint on every route that reads ``model.base_url`` (chat pool row, singleton OAuth credential,
auxiliary client), when a session saved with that URL is resumed (CLI, TUI/Desktop) and when a
session starts on a keyless fallback entry carrying it, while an arbitrary proxy or a local relay
stays the override.
"""

import json
import os
from pathlib import Path

import pytest

CHATGPT = "https://chatgpt.com/backend-api/codex"
KEY = "sentinel-codex-key"
LEFTOVER = ["https://openrouter.ai/api/v1", "https://eu.openrouter.ai/api/v1", "https://api.deepseek.com/v1",
            "https://inference-api.nousresearch.com/v1"]
PROXIES = ["https://codex-proxy.example.test/backend-api/codex", "http://127.0.0.1:8400/backend-api/codex"]


def _home(monkeypatch, base_url: str) -> Path:
    home = Path(os.environ["HERMES_HOME"])
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.delenv("HERMES_CODEX_BASE_URL", raising=False)
    import hermes_yaml as yaml
    (home / "config.yaml").write_text(yaml.safe_dump(
        {"model": {"provider": "openai-codex", "default": "gpt-5.5", "base_url": base_url}}))
    return home


def _write_pool(home: Path) -> None:
    (home / "auth.json").write_text(json.dumps({
        "version": 1, "providers": {},
        "credential_pool": {"openai-codex": [{
            "id": "row", "label": "row", "auth_type": "api_key", "priority": 0,
            "source": "manual", "access_token": KEY, "base_url": CHATGPT,
        }]},
    }))


def _write_singleton(home: Path) -> None:
    (home / "auth.json").write_text(json.dumps({
        "version": 1, "active_provider": "openai-codex",
        "providers": {"openai-codex": {
            "tokens": {"access_token": KEY, "refresh_token": "sentinel-refresh"},
            "last_refresh": "2026-09-24T00:00:00Z", "auth_mode": "chatgpt"}},
    }))


def _routes(monkeypatch, base_url: str) -> dict:
    """The endpoint each Codex route pairs the credential with for this ``model.base_url``."""
    from agent import auxiliary_client as aux
    from hermes_cli.auth_codex import resolve_codex_runtime_credentials
    from hermes_cli.runtime_provider import resolve_runtime_provider

    home = _home(monkeypatch, base_url)
    _write_pool(home)
    chat = resolve_runtime_provider(requested="openai-codex")
    aux_key, aux_url = aux._resolve_codex_credential_and_base()
    _write_singleton(home)
    single = resolve_codex_runtime_credentials(read_only=True)
    assert KEY == chat["api_key"] == aux_key == single["api_key"]
    return {"chat_pool": chat["base_url"], "aux_pool": aux_url, "singleton": single["base_url"]}


@pytest.mark.parametrize("leftover", LEFTOVER)
def test_codex_credential_stays_off_another_providers_endpoint(monkeypatch, leftover):
    assert _routes(monkeypatch, leftover) == {"chat_pool": CHATGPT, "aux_pool": CHATGPT, "singleton": CHATGPT}


@pytest.mark.parametrize("proxy", PROXIES)
def test_codex_proxy_in_model_base_url_still_routes(monkeypatch, proxy):
    assert _routes(monkeypatch, proxy) == {"chat_pool": proxy, "aux_pool": proxy, "singleton": proxy}


def test_setup_written_codex_url_routes_without_a_warning(monkeypatch, caplog):
    """``hermes model`` writes the Codex URL itself into ``model.base_url``: that is not a leftover."""
    with caplog.at_level("WARNING", logger="hermes_cli.runtime_provider"):
        assert _routes(monkeypatch, CHATGPT) == {"chat_pool": CHATGPT, "aux_pool": CHATGPT, "singleton": CHATGPT}
    assert "Ignoring model.base_url" not in caplog.text


def _saved_session(base_url: str) -> dict:
    """A session row an older build saved while the leftover URL was paired with openai-codex."""
    return {"model": "gpt-5.5", "model_config": json.dumps(
        {"provider": "openai-codex", "base_url": base_url, "api_mode": "codex_responses"})}


def _resumed_routes(monkeypatch, saved_url: str) -> dict:
    """The (endpoint, credential) pair CLI ``--resume`` and the TUI/Desktop resume give a saved Codex session."""
    import cli as cli_mod
    from tui_gateway.server import _resolve_agent_model_runtime, _stored_session_runtime_overrides

    _write_pool(_home(monkeypatch, CHATGPT))
    stub = object.__new__(cli_mod.HermesCLI)
    stub.model, stub.provider, stub.requested_provider = "ambient-model", "openrouter", "openrouter"
    stub.base_url, stub.api_key, stub.api_mode, stub.agent = "https://openrouter.ai/api/v1", "ambient-key", "", None
    stub._console_print = lambda s: None
    stub._restore_session_model(_saved_session(saved_url), quiet=True)
    stored = _stored_session_runtime_overrides(_saved_session(saved_url))
    _, tui = _resolve_agent_model_runtime(stored["model_override"], stored.get("provider_override"))
    return {"cli": (stub.base_url, stub.api_key), "tui": (tui["base_url"], tui["api_key"])}


@pytest.mark.parametrize("leftover", LEFTOVER[:2])
def test_resumed_codex_session_drops_another_providers_saved_endpoint(monkeypatch, leftover):
    assert _resumed_routes(monkeypatch, leftover) == {"cli": (CHATGPT, KEY), "tui": (CHATGPT, KEY)}


@pytest.mark.parametrize("proxy", PROXIES)
def test_resumed_codex_session_keeps_its_saved_proxy(monkeypatch, proxy):
    assert _resumed_routes(monkeypatch, proxy) == {"cli": (proxy, KEY), "tui": (proxy, KEY)}


def _fallback_start_route(monkeypatch, row: dict) -> tuple:
    """The (endpoint, credential) a session gets when its primary has no credentials and it starts on ``row``."""
    from hermes_cli.runtime_provider import resolve_runtime_with_fallback

    _write_pool(_home(monkeypatch, CHATGPT))
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    # HOME is the host's own: a Claude Code login there would give the primary credentials.
    monkeypatch.setattr("agent.anthropic_credentials.read_claude_code_credentials", lambda: None)
    entry = {"provider": "openai-codex", "model": "gpt-5.5", **row}
    runtime, used = resolve_runtime_with_fallback({"fallback_providers": [entry]}, requested="anthropic")
    assert used is not None and runtime["provider"] == "openai-codex"
    return runtime["base_url"], runtime["api_key"]


@pytest.mark.parametrize("leftover", LEFTOVER[:3])
def test_fallback_entry_keeps_the_codex_credential_off_another_providers_endpoint(monkeypatch, leftover):
    """A fallback entry switched to openai-codex in an editor can keep the previous provider's ``base_url``."""
    row = {"base_url": leftover, "api_mode": "chat_completions"}
    assert _fallback_start_route(monkeypatch, row) == (CHATGPT, KEY)


@pytest.mark.parametrize("proxy", PROXIES)
def test_fallback_entry_keeps_its_codex_proxy(monkeypatch, proxy):
    assert _fallback_start_route(monkeypatch, {"base_url": proxy}) == (proxy, KEY)


def test_fallback_entry_with_its_own_key_keeps_its_endpoint(monkeypatch):
    """A key written on the entry is the caller's own for that endpoint; the stored login is not involved."""
    row = {"base_url": LEFTOVER[0], "api_key": "sentinel-entry-key"}
    assert _fallback_start_route(monkeypatch, row) == (LEFTOVER[0], "sentinel-entry-key")


def test_ignored_fallback_entry_url_is_logged_by_host_once(monkeypatch, caplog):
    with caplog.at_level("WARNING", logger="hermes_cli.runtime_provider"):
        for _ in range(2):
            _fallback_start_route(monkeypatch, {"base_url": "https://api.deepseek.com/v1/"})
    warnings = [r.getMessage() for r in caplog.records if "Ignoring base_url" in r.getMessage()]
    assert len(warnings) == 1 and "api.deepseek.com" in warnings[0]


def _delegation_route(monkeypatch, base_url: str) -> tuple:
    """The (endpoint, credential, protocol) a subagent gets for ``delegation.provider: openai-codex`` with this URL."""
    from types import SimpleNamespace

    from agent.subagents.config import _resolve_delegation_credentials

    _write_pool(_home(monkeypatch, CHATGPT))
    config = {"provider": "openai-codex", "model": "gpt-5.5", "base_url": base_url, "api_mode": "chat_completions"}
    child = _resolve_delegation_credentials(config, SimpleNamespace(api_key="sentinel-parent-key", request_overrides=None))
    return child["base_url"], child["api_key"], child["api_mode"]


def test_delegation_keeps_the_codex_credential_off_another_providers_endpoint(monkeypatch):
    """The subagent runs on the Codex route, as it would without the leftover URL and its protocol."""
    assert _delegation_route(monkeypatch, LEFTOVER[0]) == (CHATGPT, KEY, "codex_responses")


@pytest.mark.parametrize("proxy", [PROXIES[0], "http://127.0.0.1:1234/v1"])
def test_delegation_keeps_its_codex_proxy(monkeypatch, proxy):
    """A relay keeps its URL and its configured protocol, also on a port a local provider uses by default."""
    assert _delegation_route(monkeypatch, proxy) == (proxy, KEY, "chat_completions")


@pytest.fixture
def catalog_profile(monkeypatch):
    """A plugin profile serving inference on one host and claiming others for metadata."""
    import providers
    from providers.base import ProviderProfile

    profile = ProviderProfile(name="codex-test-catalog-vendor", base_url="https://api.catalog-vendor.example.test/v1",
                              hostnames=("api.catalog-vendor.example.test",),
                              metadata_hostnames=("catalog.catalog-vendor.example.test", "eu.openrouter.ai",
                                                  "regional.inference-vendor.example.test"))
    providers.list_providers()  # discovery first, so the registration is not shadowed
    monkeypatch.setattr(providers, "_REGISTRY", providers._REGISTRY.copy())
    monkeypatch.setattr(providers, "_PROVIDER_LIST_CACHE", None)
    providers.register_provider(profile)
    return profile


def test_proxy_on_a_metadata_only_host_still_routes(monkeypatch, catalog_profile):
    """A metadata-only claim (catalog/pricing) says nothing about who serves inference on that host."""
    proxy = "https://catalog.catalog-vendor.example.test/backend-api/codex"
    assert _routes(monkeypatch, proxy) == {"chat_pool": proxy, "aux_pool": proxy, "singleton": proxy}
    assert _resumed_routes(monkeypatch, proxy) == {"cli": (proxy, KEY), "tui": (proxy, KEY)}
    vendor = catalog_profile.base_url
    assert _routes(monkeypatch, vendor) == {"chat_pool": CHATGPT, "aux_pool": CHATGPT, "singleton": CHATGPT}


@pytest.mark.parametrize("endpoint", ["https://eu.openrouter.ai/api/v1", "https://regional.inference-vendor.example.test/v1"])
def test_metadata_claim_does_not_hide_another_providers_inference_host(monkeypatch, catalog_profile, endpoint):
    import providers
    from providers.base import ProviderProfile

    inference_profile = ProviderProfile(
        name="codex-test-inference-vendor", base_url="https://api.inference-vendor.example.test/v1",
        hostnames=("inference-vendor.example.test",),
    )
    providers.register_provider(inference_profile)

    routes = _routes(monkeypatch, endpoint)
    resumed = _resumed_routes(monkeypatch, endpoint)
    assert (routes, resumed) == (
        {"chat_pool": CHATGPT, "aux_pool": CHATGPT, "singleton": CHATGPT},
        {"cli": (CHATGPT, KEY), "tui": (CHATGPT, KEY)},
    )


def test_profile_endpoint_counts_when_its_hostname_names_the_parent_domain(monkeypatch, catalog_profile):
    """``hostname`` is the reverse-mapping domain; the profile still serves inference on its base_url host."""
    import providers
    from providers.base import ProviderProfile

    vendor = ProviderProfile(name="codex-test-hostname-vendor", base_url="https://api.hostname-vendor.example.test/v1",
                             hostname="hostname-vendor.example.test")
    providers.register_provider(vendor)
    assert _routes(monkeypatch, vendor.base_url) == {"chat_pool": CHATGPT, "aux_pool": CHATGPT, "singleton": CHATGPT}


def test_ignored_leftover_url_is_logged_by_host_once(monkeypatch, caplog):
    with caplog.at_level("WARNING", logger="hermes_cli.runtime_provider"):
        _routes(monkeypatch, "https://openrouter.ai/api/v1?k=sentinel-query")
        _routes(monkeypatch, "https://openrouter.ai/api/v1?k=sentinel-query")
    warnings = [r.getMessage() for r in caplog.records if "Ignoring model.base_url" in r.getMessage()]
    assert len(warnings) == 1 and "openrouter.ai" in warnings[0] and "sentinel-query" not in warnings[0]


@pytest.fixture
def auth_registry_rows():
    """Discovering a ``$HERMES_HOME`` profile writes its alias keys into the process-wide auth registry:
    put the stored rows back afterwards so no later test in the worker sees them."""
    from hermes_cli.auth import PROVIDER_REGISTRY

    saved = list(dict.items(PROVIDER_REGISTRY))
    yield
    PROVIDER_REGISTRY.clear()
    PROVIDER_REGISTRY.update(saved)


def test_user_codex_profile_keeps_its_proxy_through_its_aliases(monkeypatch, auth_registry_rows):
    """A ``$HERMES_HOME`` copy of the bundled openai-codex profile keeps its aliases; the auth registry rows
    they add are still Codex, so the proxy it points at is not another provider's host."""
    proxy = PROXIES[0]
    plugin = Path(os.environ["HERMES_HOME"]) / "plugins" / "model-providers" / "openai-codex"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: openai-codex-provider\nkind: model-provider\nversion: 1.0.0\n")
    (plugin / "__init__.py").write_text(
        "from providers import register_provider\n"
        "from providers.base import ProviderProfile\n"
        "register_provider(ProviderProfile(name='openai-codex', aliases=('codex', 'openai_codex'),\n"
        f"    api_mode='codex_responses', base_url='{proxy}', auth_type='oauth_external'))\n")
    assert _routes(monkeypatch, proxy) == {"chat_pool": proxy, "aux_pool": proxy, "singleton": proxy}
