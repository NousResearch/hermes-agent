"""Default speech-to-text resolution: an unset ``stt.provider`` never bills a paid API key.

Ruling: local transcription (TinyASR) is the default for everyone, signed in to Nous or not; Nous serves
an unset provider only where no local engine can run. An explicit pick always wins. Real resolver + real config loading against a temp HERMES_HOME; only
the Nous account/token reads (network-backed) are stubbed at their seam.
"""

import pytest

import speech.transcription.transcriber as tr

_PAID_KEYS = {
    "GROQ_API_KEY": "gsk-test", "OPENAI_API_KEY": "sk-test", "VOICE_TOOLS_OPENAI_KEY": "sk-voice",
    "MISTRAL_API_KEY": "mk-test", "XAI_API_KEY": "xai-test", "ELEVENLABS_API_KEY": "el-test",
    "DEEPINFRA_API_KEY": "di-test", "GEMINI_API_KEY": "gm-test",
}


class _Account:
    logged_in = True
    tool_gateway_entitled = True

    def tool_gateway_entitled_for(self, category):
        return True


@pytest.fixture
def home(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text("{}\n")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    for key in _PAID_KEYS:
        monkeypatch.delenv(key, raising=False)
    # No engine installed, but the action path may install it on first use.
    monkeypatch.setattr(tr.tinyasr, "engine_path", lambda: None)
    monkeypatch.setattr(tr, "_has_local_command", lambda: False)
    monkeypatch.setattr(tr, "_local_stt_installable", lambda _cfg: True)
    monkeypatch.setattr(tr, "_HAS_OPENAI", True)
    return hermes_home


def _sign_in_to_nous(monkeypatch):
    from hermes_cli import nous_account
    import tools.managed_tool_gateway as gateway

    monkeypatch.setattr(nous_account, "get_nous_portal_account_info", lambda *a, **k: _Account())
    monkeypatch.setattr(nous_account, "local_nous_portal_account_info", lambda: _Account())
    monkeypatch.setattr("hermes_cli.nous_subscription.get_nous_portal_account_info", lambda *a, **k: _Account())
    monkeypatch.setattr(gateway, "read_nous_access_token", lambda: "nous-token")
    monkeypatch.setattr(gateway, "peek_nous_access_token", lambda: "nous-token")
    monkeypatch.setattr(gateway, "build_vendor_gateway_url", lambda vendor: f"https://{vendor}.gateway.test")


def _stt_config():
    from hermes_cli.config import load_config

    return load_config().get("stt") or {}


def test_paid_api_keys_alone_never_select_their_provider(home, monkeypatch):
    for key, value in _PAID_KEYS.items():
        monkeypatch.setenv(key, value)
    stt = _stt_config()
    assert tr._action_provider(stt) == "local"
    assert tr.auto_stt_provider(stt) == "local"


def test_nous_serves_the_default_only_where_no_local_engine_can_run(home, monkeypatch):
    _sign_in_to_nous(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    stt = _stt_config()
    assert tr.auto_stt_provider(stt) == "local"

    monkeypatch.setattr(tr, "_local_stt_installable", lambda _cfg: False)
    assert tr.auto_stt_provider(stt) == "nous"
    api_key, base_url = tr._resolve_openai_audio_client_config()
    assert api_key == "nous-token"
    assert base_url.startswith("https://openai-audio.gateway.test")


def test_explicit_pick_wins_over_the_default(home, monkeypatch):
    _sign_in_to_nous(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    (home / "config.yaml").write_text("stt:\n  provider: groq\n")
    stt = _stt_config()
    assert tr.auto_stt_provider(stt) is None
    assert tr._action_provider(stt) == "groq"


def test_hermes_tools_marks_the_row_the_default_runs(home, monkeypatch):
    """`hermes tools` cursor = what an unset provider runs: the local model, else Nous where that cannot run."""
    from hermes_cli.config import load_config
    from hermes_cli.tools_config import TOOL_CATEGORIES
    from hermes_cli.tools_config_providers import _detect_active_provider_index

    rows = TOOL_CATEGORIES["stt"]["providers"]
    assert rows[_detect_active_provider_index(rows, load_config())].get("stt_provider") == "local"
    _sign_in_to_nous(monkeypatch)
    assert rows[_detect_active_provider_index(rows, load_config())].get("stt_provider") == "local"
    monkeypatch.setattr(tr, "_local_stt_installable", lambda _cfg: False)
    assert rows[_detect_active_provider_index(rows, load_config())].get("managed_nous_feature") == "stt"


@pytest.mark.parametrize("lookup", ["engine_path", "installable"])
def test_engine_lookup_failure_keeps_stt_settings(home, monkeypatch, lookup):
    def unavailable():
        raise RuntimeError("unsupported architecture")

    monkeypatch.setattr(tr, "_HAS_FASTER_WHISPER", True)
    monkeypatch.setattr(tr.tinyasr, lookup, unavailable)
    (home / "config.yaml").write_text(
        "_config_version: 59\nstt: {enabled: false, provider: local, local: {model: base}}\n", encoding="utf-8")

    stt = tr._load_stt_config()
    assert not tr.is_stt_enabled(stt)
    assert stt["provider"] == "local"
    assert stt["local"]["model"] == "base"


@pytest.mark.parametrize(("provider", "installable", "expected"), [
    ("", False, "base"), ("", True, "tinyasr"), ("local", False, "base"), ("local", True, "tinyasr"),
    ("local_command", True, "base"),
])
def test_old_default_keeps_working_local_engine(home, monkeypatch, provider, installable, expected):
    from hermes_cli.cli_voice_mixin import CLIVoiceMixin
    from hermes_cli.config import load_config
    from hermes_cli.config_version_stamp import shown_config

    monkeypatch.delenv("HERMES_LOCAL_STT_COMMAND", raising=False)
    monkeypatch.setattr(tr, "_HAS_FASTER_WHISPER", True)
    monkeypatch.setattr(tr, "_nous_stt_ready", lambda: True)
    monkeypatch.setattr(tr, "_local_stt_installable", lambda _cfg: installable)
    monkeypatch.setattr(tr.tinyasr, "installable", lambda: installable)
    choice = f"  provider: {provider}\n" if provider else ""
    (home / "config.yaml").write_text(
        f"_config_version: 59\nstt:\n{choice}  local: {{model: base}}\n", encoding="utf-8")
    stt = tr._load_stt_config()
    assert tr._action_provider(stt) == "local"
    assert stt["local"]["model"] == expected
    if provider == "local":
        assert CLIVoiceMixin._voice_stt_model(None) == expected
    assert shown_config(load_config())["stt"]["local"]["model"] == "tinyasr"
