"""Tests for the Speech-to-Text category in `hermes tools` (tools_config).

Covers the STT provider picker rows, config writes (stt.provider /
use_gateway), the model picker catalog, config-only checklist exclusion,
and the faster_whisper post-setup readiness hook.
"""

import asyncio
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent import transcription_registry
from agent.transcription_provider import TranscriptionProvider
from hermes_cli import tools_config_providers
from hermes_cli.tools_config import (
    STT_MODEL_CATALOG,
    TOOL_CATEGORIES,
    _checklist_toolset_keys,
    _configure_stt_model,
    _is_provider_active,
    _write_provider_config,
    apply_provider_selection,
)
from hermes_cli.web_routers import tools as tools_router

def _stt_cat():
    return TOOL_CATEGORIES["stt"]

def _stt_provider_named(name):
    return next(p for p in _stt_cat()["providers"] if p["name"] == name)

class TestConfigWrites:
    def test_write_provider_config_sets_stt_provider(self):
        config = {"stt": {"use_gateway": True}}
        prov = _stt_provider_named("Groq")
        _write_provider_config(prov, config, managed_feature=None)
        assert config["stt"]["provider"] == "groq"
        # Legacy key is popped so the read-time shim can't override the pick.
        assert "use_gateway" not in config["stt"]

    def test_apply_provider_selection_stt(self):
        config = {}
        with patch(
            "hermes_cli.tools_config.get_nous_subscription_features"
        ) as feats:
            feats.return_value = MagicMock(
                nous_auth_present=False, account_info=None
            )
            apply_provider_selection("stt", "OpenAI", config)
        assert config["stt"]["provider"] == "openai"

class TestActiveDetection:
    def test_active_matches_config(self):
        config = {"stt": {"provider": "groq"}}
        assert _is_provider_active(_stt_provider_named("Groq"), config)
        assert not _is_provider_active(_stt_provider_named("OpenAI"), config)

    def test_unset_provider_defaults_to_local(self):
        assert _is_provider_active(_stt_provider_named("Local Whisper"), {})

class TestModelPicker:

    def test_every_model_picker_lists_the_runtime_catalog(self):
        """Dashboard selects and Desktop suggestions offer exactly STT_MODEL_CATALOG per provider."""
        import re

        from hermes_cli.web_server_config import _SCHEMA_OVERRIDES
        from speech.transcription.settings import BUILTIN_STT_PROVIDERS, STT_MODEL_CONFIG_KEY

        desktop = (Path(__file__).resolve().parents[2] / "apps/desktop/src/app/settings/constants.ts").read_text()
        for provider, models in STT_MODEL_CATALOG.items():
            key = f"stt.{provider}.{STT_MODEL_CONFIG_KEY.get(provider, 'model')}"
            listed = re.search(rf"'{re.escape(key)}': \[([^\]]*)\]", desktop)
            assert listed, key
            desktop_models = re.findall(r"'([^']+)'", listed.group(1))
            # Local sizes are listed smallest-first in the UIs; the catalog puts the default first.
            same = set if provider == "local" else list
            assert same(_SCHEMA_OVERRIDES[key]["options"]) == same(models), key
            assert same(desktop_models) == same(models), key
        assert set(_SCHEMA_OVERRIDES["stt.provider"]["options"]) == BUILTIN_STT_PROVIDERS - {"local_command"}

    def test_configure_stt_model_defaults_to_current(self):
        config = {"stt": {"openai": {"model": "gpt-transcribe"}}}
        with patch(
            "hermes_cli.tools_config._prompt_choice", return_value=0
        ) as pc:
            _configure_stt_model("openai", config)
        # default index should point at the currently configured model
        args = pc.call_args[0]
        assert args[2] == STT_MODEL_CATALOG["openai"].index("gpt-transcribe")

class TestConfigOnlyExclusion:

    def test_stt_excluded_from_checklist_universe(self):
        assert "stt" not in _checklist_toolset_keys("cli")
        # sanity: tts (a real toolset) stays in
        assert "tts" in _checklist_toolset_keys("cli")


class _FakeSTTProvider(TranscriptionProvider):
    def __init__(self, name: str = "fake-stt", *, available: bool = True):
        self._name = name
        self.available = available

    @property
    def name(self) -> str:
        return self._name

    def is_available(self) -> bool:
        return self.available

    def transcribe(self, file_path, *, model=None, language=None, **extra):
        return {"success": True, "transcript": "", "provider": self._name}


class TestPluginSTTProviders:
    """A plugin transcription provider is a real ``stt.provider`` value.

    Regression: the toolset readiness matrix injected plugin rows for TTS but
    not STT, and the route dropped the ``stt_provider`` id, so clients reading
    ``GET /api/tools/toolsets/stt/config`` (the dashboard, Conduit) could not
    tell whether the selected plugin provider was ready.
    """

    @pytest.fixture(autouse=True)
    def _reset_transcription_registry(self):
        transcription_registry._reset_for_tests()
        yield
        transcription_registry._reset_for_tests()

    def test_category_injects_plugin_row(self):
        transcription_registry.register_provider(_FakeSTTProvider())

        visible = tools_config_providers._visible_providers(_stt_cat(), config={})

        row = next(r for r in visible if r.get("stt_provider") == "fake-stt")
        assert row["stt_plugin_name"] == "fake-stt"

    def test_readiness_is_the_providers_own_answer(self):
        provider = _FakeSTTProvider(available=False)
        transcription_registry.register_provider(provider)
        row = next(r for r in tools_config_providers._plugin_stt_providers()
                   if r.get("stt_provider") == "fake-stt")

        assert tools_config_providers.provider_readiness_status(row, {}) == "needs_setup"
        provider.available = True
        assert tools_config_providers.provider_readiness_status(row, {}) == "ready"

    def test_configured_plugin_keys_do_not_mask_unavailable_backend(self):
        """A configured API key is not proof of readiness.

        Regression: an ``env_vars`` row short-circuited to ``ready`` before the
        plugin's ``is_available()`` ran, so a plugin with valid credentials but a
        missing SDK/binary reported ``ready``.
        """
        provider = _FakeSTTProvider(available=False)
        transcription_registry.register_provider(provider)
        row = next(r for r in tools_config_providers._plugin_stt_providers()
                   if r.get("stt_provider") == "fake-stt")
        row["env_vars"] = [{"key": "FAKE_STT_KEY", "prompt": "API key"}]

        with patch("hermes_cli.tools_config._provider_env_ready", return_value=False):
            assert tools_config_providers.provider_readiness_status(row, {}) == "needs_keys"
        with patch("hermes_cli.tools_config._provider_env_ready", return_value=True):
            assert tools_config_providers.provider_readiness_status(row, {}) == "needs_setup"
            provider.available = True
            assert tools_config_providers.provider_readiness_status(row, {}) == "ready"

    def test_raising_plugin_availability_does_not_break_the_picker(self):
        class _RaisingSTTProvider(_FakeSTTProvider):
            def is_available(self) -> bool:
                raise RuntimeError("bad plugin")

        transcription_registry.register_provider(_RaisingSTTProvider())
        row = next(r for r in tools_config_providers._plugin_stt_providers()
                   if r.get("stt_provider") == "fake-stt")

        assert tools_config_providers.provider_readiness_status(row, {}) == "ready"

    def test_route_forwards_provider_id(self, _isolate_hermes_home):
        transcription_registry.register_provider(_FakeSTTProvider())

        payload = asyncio.run(tools_router.get_toolset_config("stt"))
        row = next(r for r in payload["providers"] if r.get("stt_provider") == "fake-stt")

        assert row["status"] == "ready"
        assert row["is_active"] is False  # the profile still selects its default provider
