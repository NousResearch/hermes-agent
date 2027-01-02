"""Tests for the Speech-to-Text category in `hermes tools` (tools_config).

Covers the STT provider picker rows, config writes (stt.provider /
use_gateway), the model picker catalog, config-only checklist exclusion,
and the local_stt post-setup readiness hook.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hermes_cli.tools_config import (
    STT_MODEL_CATALOG,
    TOOL_CATEGORIES,
    _checklist_toolset_keys,
    _configure_stt_model,
    _is_provider_active,
    _write_provider_config,
    apply_provider_selection,
)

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

@pytest.mark.parametrize(("model", "installs"), [("small", "whisper"), ("tinyasr", "tinyasr")])
def test_picking_a_local_model_prepares_that_models_engine(tmp_path, monkeypatch, model, installs):
    """The pick is not saved yet when setup runs; reading the saved config prepared the other engine."""
    from hermes_cli import tools_config, tools_config_post_setup as setup
    from hermes_cli.config import load_config
    from hermes_cli.tools_config_providers import _configure_provider
    from speech.transcription import tinyasr, transcriber
    from speech.voice.mode import check_voice_requirements
    from speech.wake_word.listener import _stt_ready

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    prepared = []
    monkeypatch.setattr(tools_config, "_prompt_choice", lambda _title, choices, _default=0: choices.index(model))
    monkeypatch.setattr(setup, "_post_setup_python", lambda spec: prepared.append(spec["extra"]) or True)
    monkeypatch.setattr(tinyasr, "warm", lambda _config, explicit: prepared.append("tinyasr"))
    config = load_config()
    _configure_provider(_stt_provider_named("Local transcription"), config)
    assert prepared == [installs]

    # Voice mode and the wake word accept an engine that installs on first use.
    monkeypatch.setattr(transcriber, "_load_stt_config", lambda: config["stt"])
    monkeypatch.setattr(transcriber, "_get_provider", lambda _cfg: "none")
    monkeypatch.setattr(transcriber, "_local_stt_installable", lambda _cfg: True)
    assert _stt_ready() and check_voice_requirements()["stt_available"]


class TestActiveDetection:
    def test_active_matches_config(self):
        config = {"stt": {"provider": "groq"}}
        assert _is_provider_active(_stt_provider_named("Groq"), config)
        assert not _is_provider_active(_stt_provider_named("OpenAI"), config)

    def test_unset_provider_defaults_to_local(self):
        assert _is_provider_active(_stt_provider_named("Local transcription"), {})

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


class TestPluginSttRows:
    """A plugin-registered STT provider is a real picker row: listed, selectable, honestly ready."""

    def test_plugin_provider_is_listed_selectable_and_reports_its_own_readiness(self):
        from agent import transcription_registry
        from agent.transcription_provider import TranscriptionProvider
        from hermes_cli.tools_config import _visible_providers, provider_readiness_status

        class _EngineProvider(TranscriptionProvider):
            installed = False

            @property
            def name(self):
                return "probe-asr"

            def is_available(self):
                return self.installed

            def transcribe(self, file_path, **kwargs):
                return {"success": True, "transcript": "", "provider": self.name}

        provider = _EngineProvider()
        transcription_registry._reset_for_tests()
        transcription_registry.register_provider(provider)
        try:
            row = next(r for r in _visible_providers(_stt_cat(), config={}) if r.get("stt_plugin_name") == "probe-asr")
            assert row["stt_provider"] == "probe-asr"
            assert provider_readiness_status(row, {}) == "needs_setup"
            provider.installed = True
            assert provider_readiness_status(row, {}) == "ready"

            config = {}
            apply_provider_selection("stt", row["name"], config)
            assert config["stt"]["provider"] == "probe-asr"
        finally:
            transcription_registry._reset_for_tests()

    def test_keyed_plugin_with_its_key_but_no_engine_is_not_ready(self, monkeypatch):
        from agent import transcription_registry
        from agent.transcription_provider import TranscriptionProvider
        from hermes_cli.tools_config import _visible_providers, provider_readiness_status

        class _KeyedProvider(TranscriptionProvider):
            @property
            def name(self):
                return "keyed-asr"

            def get_setup_schema(self):
                return {"name": "Keyed ASR", "env_vars": [{"key": "KEYED_ASR_API_KEY", "prompt": "Keyed ASR key"}]}

            def is_available(self):
                return False  # key set, SDK missing

            def transcribe(self, file_path, **kwargs):
                return {"success": False, "transcript": "", "error": "sdk missing"}

        monkeypatch.setenv("KEYED_ASR_API_KEY", "set")
        transcription_registry._reset_for_tests()
        transcription_registry.register_provider(_KeyedProvider())
        try:
            row = next(r for r in _visible_providers(_stt_cat(), config={}) if r.get("stt_plugin_name") == "keyed-asr")
            assert row["env_vars"], "the plugin's declared key is on its row"
            assert provider_readiness_status(row, {}) == "needs_setup"
        finally:
            transcription_registry._reset_for_tests()

