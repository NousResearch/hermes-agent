"""Tests for named user-defined provider entries in the ACP model selector.

Named endpoints from the ``providers:`` mapping (and legacy
``custom_providers:`` list) are invisible to canonical provider enumeration,
so ``_build_model_state`` must append them explicitly for ACP clients to
offer them — the TUI ``/model`` picker already renders these entries
(#47039 implemented named endpoints for the TUI surface only).
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from acp_adapter.model_catalog import _named_custom_provider_catalogs, build_model_state
from acp_adapter.server import HermesACPAgent
from acp_adapter.session import SessionManager
from acp.schema import SessionModelState


MANTLE_URL = "https://bedrock-mantle.us-east-1.api.aws/openai/v1"


@pytest.mark.parametrize("listed", [[], ["gpt-6-sol"], ["gpt-6-sol", "gpt-6.2-sol"]])
@pytest.mark.parametrize("provider", ["openai-codex", "chatgpt", "chatgpt-codex"])
def test_codex_session_model_is_not_an_undiscovered_choice(listed, provider):
    inventory = {"providers": [{"slug": "openai-codex", "models": listed}]}
    with patch("hermes_cli.inventory.build_models_payload", return_value=inventory), patch(
        "acp_adapter.model_catalog._named_custom_provider_catalogs", return_value=[]
    ):
        picker = build_model_state("gpt-6.2-sol", provider, "")

    assert picker is not None
    assert picker.current_model_id == "openai-codex:gpt-6.2-sol"
    assert [item.model_id for item in picker.available_models] == [f"openai-codex:{model}" for model in listed]


def test_custom_codex_key_keeps_its_current_model():
    inventory = {"providers": [
        {"slug": "openai-codex", "models": ["gpt-6-sol"]},
        {"slug": "openai-codex", "models": ["proxy-model"], "is_user_defined": True,
         "api_url": "https://proxy.example/v1"},
    ]}
    with patch("hermes_cli.inventory.build_models_payload", return_value=inventory), patch(
        "acp_adapter.model_catalog._named_custom_provider_catalogs",
        return_value=[("custom:openai-codex", "Proxy", [("proxy-model", "")])],
    ):
        picker = build_model_state("gpt-6.2-sol", "custom:openai-codex", "https://proxy.example/v1")

    assert picker is not None
    assert picker.current_model_id == "custom:openai-codex:gpt-6.2-sol"
    assert picker.available_models[0].model_id == picker.current_model_id


def test_gateway_catalog_failure_keeps_codex_current_id_without_offering_it():
    from acp_adapter.gateway_session_meta import model_state

    with patch("hermes_cli.inventory.build_models_payload", side_effect=RuntimeError("inventory unavailable")):
        picker = model_state({"model": "gpt-6.2-sol", "provider": "chatgpt"})

    assert picker is not None
    assert picker.current_model_id == "openai-codex:gpt-6.2-sol"
    assert picker.available_models == []


def _cfg(providers=None, custom_providers=None):
    cfg = {}
    if providers is not None:
        cfg["providers"] = providers
    if custom_providers is not None:
        cfg["custom_providers"] = custom_providers
    return cfg


class TestNamedCustomProviderCatalogs:

    def test_live_discovery_extends_declared_models(self, monkeypatch):
        monkeypatch.setenv("SOME_KEY", "k")
        cfg = _cfg(
            providers={
                "relay": {
                    "name": "Relay",
                    "base_url": "https://relay.example/v1",
                    "key_env": "SOME_KEY",
                    "default_model": "model-a",
                }
            }
        )
        with patch("hermes_cli.config.load_config", return_value=cfg), patch(
            "hermes_cli.model_switch_providers._fetch_picker_live_models",
            return_value=["model-a", "model-b"],
        ):
            catalogs = _named_custom_provider_catalogs()

        assert len(catalogs) == 1
        slug, _label, models = catalogs[0]
        assert slug == "custom:relay"
        assert [m for m, _ in models] == ["model-a", "model-b"]


    def test_disabled_provider_skipped(self, monkeypatch):
        monkeypatch.setenv("SOME_KEY", "k")
        cfg = _cfg(
            providers={
                "off": {
                    "name": "Disabled Endpoint",
                    "base_url": "https://off.example/v1",
                    "key_env": "SOME_KEY",
                    "default_model": "m",
                    "enabled": False,
                }
            }
        )
        with patch("hermes_cli.config.load_config", return_value=cfg), patch(
            "hermes_cli.model_switch_providers._fetch_picker_live_models", return_value=None
        ):
            assert _named_custom_provider_catalogs() == []

    def test_no_credential_and_no_declared_models_skipped(self, monkeypatch):
        monkeypatch.delenv("MISSING_KEY", raising=False)
        cfg = _cfg(
            providers={
                "bare": {
                    "name": "Bare",
                    "base_url": "https://bare.example/v1",
                    "key_env": "MISSING_KEY",
                }
            }
        )
        with patch("hermes_cli.config.load_config", return_value=cfg), patch(
            "hermes_cli.model_switch_providers._fetch_picker_live_models", return_value=None
        ):
            assert _named_custom_provider_catalogs() == []

    def test_legacy_custom_providers_list_included(self, monkeypatch):
        monkeypatch.setenv("SOME_KEY", "k")
        cfg = _cfg(
            custom_providers=[
                {
                    "name": "Legacy Endpoint",
                    "base_url": "https://legacy.example/v1",
                    "key_env": "SOME_KEY",
                    "model": "legacy-model",
                }
            ]
        )
        with patch("hermes_cli.config.load_config", return_value=cfg), patch(
            "hermes_cli.model_switch_providers._fetch_picker_live_models", return_value=None
        ):
            catalogs = _named_custom_provider_catalogs()

        assert catalogs == [
            ("custom:legacy-endpoint", "Legacy Endpoint", [("legacy-model", "")])
        ]
    def test_no_key_ollama_provider_discovers_native_catalog(self):
        cfg = _cfg(
            providers={
                "custom:ollama": {
                    "name": "Ollama",
                    "base_url": "http://127.0.0.1:11434/v1",
                }
            }
        )
        with patch("hermes_cli.config.load_config", return_value=cfg), patch(
            "hermes_cli.models_local.should_use_ollama_native_catalog",
            return_value=True,
        ), patch(
            "hermes_cli.model_switch_providers._fetch_picker_live_models",
            return_value=["qwen3:1.7b"],
        ):
            catalogs = _named_custom_provider_catalogs()

        assert [m for m, _ in catalogs[0][2]] == ["qwen3:1.7b"]
    def test_legacy_credentialless_ollama_discovers_native_catalog(self):
        cfg = _cfg(
            custom_providers=[
                {
                    "name": "Local Ollama",
                    "base_url": "http://127.0.0.1:11434/v1",
                }
            ]
        )
        with patch("hermes_cli.config.load_config", return_value=cfg), patch(
            "hermes_cli.models_local.should_use_ollama_native_catalog",
            return_value=True,
        ), patch(
            "hermes_cli.model_switch_providers._fetch_picker_live_models",
            return_value=["qwen3:1.7b"],
        ) as fetch:
            catalogs = _named_custom_provider_catalogs()

        assert [m for m, _ in catalogs[0][2]] == ["qwen3:1.7b"]
        fetch.assert_called_once()

    def test_native_empty_catalog_is_authoritative_over_default_model(self):
        cfg = _cfg(
            providers={
                "custom:ollama": {
                    "name": "Ollama",
                    "base_url": "http://127.0.0.1:11434/v1",
                    "default_model": "saved:model",
                }
            }
        )
        from hermes_cli.model_switch_providers import _NativePickerModelList

        with patch("hermes_cli.config.load_config", return_value=cfg), patch(
            "hermes_cli.models_local.should_use_ollama_native_catalog",
            return_value=True,
        ), patch(
            "hermes_cli.model_switch_providers._fetch_picker_live_models",
            return_value=_NativePickerModelList(),
        ):
            assert _named_custom_provider_catalogs() == [
                ("custom:ollama", "Ollama", [])
            ]


class TestModelStateIncludesNamedProviders:
    @pytest.mark.asyncio
    async def test_authoritative_empty_named_catalog_does_not_resurrect_current_model(self):
        manager = SessionManager(
            agent_factory=lambda: SimpleNamespace(
                model="saved:model", provider="ollama"
            )
        )
        acp_agent = HermesACPAgent(session_manager=manager)

        with patch(
            "acp_adapter.model_catalog._named_custom_provider_catalogs",
            return_value=[("custom:ollama", "Ollama", [])],
        ):
            resp = await acp_agent.new_session(cwd="/tmp")

        assert isinstance(resp.models, SessionModelState)
        assert resp.models.current_model_id == ""
        assert all(
            not item.model_id.startswith(("ollama:", "custom:ollama:"))
            for item in resp.models.available_models
        )

    @pytest.mark.asyncio
    async def test_named_provider_models_appear_in_model_state(self):
        manager = SessionManager(
            agent_factory=lambda: SimpleNamespace(
                model="gpt-5.4", provider="openai-codex"
            )
        )
        acp_agent = HermesACPAgent(session_manager=manager)

        with patch(
            "acp_adapter.model_catalog._named_custom_provider_catalogs",
            return_value=[
                (
                    "custom:bedrock-mantle",
                    "AWS Bedrock Mantle",
                    [("openai.gpt-5.5", "")],
                )
            ],
        ):
            resp = await acp_agent.new_session(cwd="/tmp")

        assert isinstance(resp.models, SessionModelState)
        ids = [m.model_id for m in resp.models.available_models]
        # Current provider's models come first, named endpoints after.
        assert ids[0] == "openai-codex:gpt-5.4"
        assert "custom:bedrock-mantle:openai.gpt-5.5" in ids
        named = next(
            m
            for m in resp.models.available_models
            if m.model_id == "custom:bedrock-mantle:openai.gpt-5.5"
        )
        assert "AWS Bedrock Mantle" in (named.description or "")

    @pytest.mark.asyncio
    async def test_configured_provider_inventory_row_uses_custom_choice_id(self):
        """A ``providers:`` row must not expose its raw config key to ACP."""
        from hermes_cli.models import parse_model_input

        manager = SessionManager(
            agent_factory=lambda: SimpleNamespace(model="model-a", provider="relay")
        )
        acp_agent = HermesACPAgent(session_manager=manager)
        cfg = {
            "providers": {
                "relay": {
                    "name": "Relay",
                    "base_url": "https://relay.example/v1",
                }
            }
        }
        inventory = {
            "providers": [{"slug": "relay", "name": "Relay", "is_user_defined": True, "models": ["model-a"]}]
        }

        with patch("hermes_cli.config.load_config", return_value=cfg), patch(
            "hermes_cli.inventory.build_models_payload", return_value=inventory
        ), patch(
            "acp_adapter.model_catalog._named_custom_provider_catalogs",
            return_value=[("custom:relay", "Relay", [("model-a", "")])],
        ):
            resp = await acp_agent.new_session(cwd="/tmp")
            choice_ids = [item.model_id for item in resp.models.available_models]
            provider, model = parse_model_input(resp.models.current_model_id, "relay")

        assert choice_ids == ["custom:relay:model-a"]
        assert provider == "custom:relay"
        assert model == "model-a"

    def test_selector_choice_id_round_trips_through_parse_model_input(self):
        """The encoded choice id must resolve back to the named provider."""
        from hermes_cli.models import parse_model_input

        choice_id = "custom:bedrock-mantle:openai.gpt-5.5"
        cfg = {
            "providers": {
                "bedrock-mantle": {
                    "name": "AWS Bedrock Mantle",
                    "base_url": "https://bedrock.example/v1",
                }
            }
        }
        with patch("hermes_cli.config.load_config", return_value=cfg):
            provider, model = parse_model_input(choice_id, "bedrock")
        assert provider == "custom:bedrock-mantle"
        assert model == "openai.gpt-5.5"

    def test_selector_choice_id_round_trips_colon_bearing_custom_identity(self):
        """Configured provider and model IDs may both contain colons."""
        from hermes_cli.models import parse_model_input

        cfg = {
            "providers": {
                "local-127.0.0.1:11434": {
                    "name": "Local Ollama",
                    "base_url": "http://127.0.0.1:11434/v1",
                }
            }
        }
        with patch("hermes_cli.config.load_config", return_value=cfg):
            provider, model = parse_model_input(
                "custom:local-127.0.0.1:11434:qwen3:1.7b", "custom"
            )
        assert provider == "custom:local-127.0.0.1:11434"
        assert model == "qwen3:1.7b"

    @pytest.mark.asyncio
    async def test_named_entry_shadowing_a_canonical_provider_keeps_the_canonical_session(self):
        """``providers.openrouter:`` (a proxy) must not swallow the canonical OpenRouter rows nor
        relabel a session running on openrouter.ai as ``custom:openrouter`` (that id resolves to
        the proxy base_url)."""
        manager = SessionManager(
            agent_factory=lambda: SimpleNamespace(
                model="model-c", provider="openrouter", base_url="https://openrouter.ai/api/v1")
        )
        acp_agent = HermesACPAgent(session_manager=manager)
        inventory = {"providers": [
            {"slug": "openrouter", "name": "OpenRouter", "is_user_defined": False, "models": ["model-c"]},
            {"slug": "custom:openrouter", "name": "openrouter", "is_user_defined": True,
             "api_url": "https://or.example/api/v1", "models": ["model-a"]},
        ]}

        with patch("hermes_cli.inventory.build_models_payload", return_value=inventory), patch(
            "acp_adapter.model_catalog._named_custom_provider_catalogs",
            return_value=[("custom:openrouter", "openrouter", [("model-a", "")])],
        ):
            resp = await acp_agent.new_session(cwd="/tmp")

        assert resp.models.current_model_id == "openrouter:model-c"
        assert [m.model_id for m in resp.models.available_models] == ["openrouter:model-c", "custom:openrouter:model-a"]
    @pytest.mark.parametrize(
        (
            "current_provider",
            "requested_provider",
            "inventory_provider",
            "current_model",
            "expected_current_id",
        ),
        [
            ("openai-codex", None, "9router", "gpt-5.4", "openai-codex:gpt-5.4"),
            (
                "custom",
                "custom:9router",
                "custom",
                "tflow/gpt-5.6-sol",
                "custom:9router:tflow/gpt-5.6-sol",
            ),
        ],
    )
    def test_named_provider_inventory_slug_uses_canonical_choice_id(
        self,
        monkeypatch,
        tmp_path,
        current_provider,
        requested_provider,
        inventory_provider,
        current_model,
        expected_current_id,
    ):
        """ACP must advertise one round-trippable ID for a named endpoint."""
        import yaml

        from hermes_cli.models import parse_model_input

        model = "tflow/gpt-5.6-sol"
        config = {
            "model": {"provider": "openai-codex", "default": "gpt-5.4"},
            "providers": {
                "9router": {
                    "name": "9Router",
                    "base_url": "https://router.example/v1",
                    "api_key": "x",
                    "default_model": model,
                    "discover_models": False,
                }
            },
        }
        (tmp_path / "config.yaml").write_text(
            yaml.safe_dump(config), encoding="utf-8"
        )
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))

        manager = SessionManager(
            agent_factory=lambda: SimpleNamespace(
                model=current_model,
                provider=current_provider,
                requested_provider=requested_provider,
                base_url="https://router.example/v1"
                if current_provider == "custom"
                else None,
            )
        )
        acp_agent = HermesACPAgent(session_manager=manager)
        state = manager.create_session(cwd=str(tmp_path))
        inventory = {
            "providers": [
                {
                    "slug": inventory_provider,
                    "name": "9Router",
                    "api_url": "https://router.example/v1",
                    "models": [{"id": model}],
                }
            ]
        }

        with patch(
            "hermes_cli.inventory.build_models_payload", return_value=inventory
        ):
            model_state = acp_agent._build_model_state(state)

        assert isinstance(model_state, SessionModelState)
        canonical_id = f"custom:9router:{model}"
        ids = [item.model_id for item in model_state.available_models]
        assert ids.count(canonical_id) == 1
        assert f"{inventory_provider}:{model}" not in ids
        assert model_state.current_model_id == expected_current_id

        provider, parsed_model = parse_model_input(canonical_id, "custom")
        assert provider == "custom:9router"
        assert parsed_model == model

    def test_auto_request_keeps_resolved_provider_id(self):
        manager = SessionManager(
            agent_factory=lambda: SimpleNamespace(
                model="anthropic/claude-sonnet-4.5",
                provider="openrouter",
                requested_provider="auto",
                base_url=None,
            )
        )
        acp_agent = HermesACPAgent(session_manager=manager)
        state = manager.create_session(cwd="/tmp")

        with patch("acp_adapter.model_catalog._named_custom_provider_catalogs", return_value=[]):
            model_state = acp_agent._build_model_state(state)

        assert isinstance(model_state, SessionModelState)
        assert model_state.current_model_id == (
            "openrouter:anthropic/claude-sonnet-4.5"
        )
