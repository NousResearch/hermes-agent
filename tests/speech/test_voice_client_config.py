"""E2E tests for speech.voice.client_config — the /api/audio/voice-config resolver.

Real config files in a temp HERMES_HOME, real resolution chains (no mocked
resolvers): what the endpoint hands the desktop must be exactly what the
gateway's own relay endpoints would resolve for the same profile.
"""

import importlib
import sys

import pytest
import hermes_yaml as yaml
from hermes_cli.config_defaults import DEFAULT_CONFIG


@pytest.fixture()
def voice_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME + reloaded config modules; yields a config writer."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    # Hermetic: no ambient provider keys may leak into resolution.
    for var in (
        "GROQ_API_KEY", "OPENAI_API_KEY", "VOICE_TOOLS_OPENAI_KEY",
        "MISTRAL_API_KEY", "XAI_API_KEY", "ELEVENLABS_API_KEY",
        "DEEPINFRA_API_KEY", "HERMES_LOCAL_STT_LANGUAGE",
    ):
        monkeypatch.delenv(var, raising=False)

    def write(config: dict) -> None:
        (home / "config.yaml").write_text(yaml.safe_dump(config))
        # Config caches are module-level; reload the readers so each test
        # sees ITS config, not the previous test's.
        for name in list(sys.modules):
            if name in {
                "hermes_cli.config",
                "speech.transcription.transcriber",
                "tools.tts_tool",
                "speech.voice.client_config",
            }:
                importlib.reload(sys.modules[name])

    yield write


def _resolve():
    from speech.voice.client_config import resolve_client_voice_config

    return resolve_client_voice_config()


def test_groq_stt_resolves_direct_with_env_key(voice_home, monkeypatch):
    voice_home({"stt": {"provider": "groq"}})
    monkeypatch.setenv("GROQ_API_KEY", "gsk_env456")
    result = _resolve()
    stt = result["stt"]
    assert stt["mode"] == "direct"
    assert stt["api_key"] == "gsk_env456"
    # DEFAULT_CONFIG pins stt.language: "en" — the client must receive the
    # same default the gateway's own transcriber would use.
    assert stt["language"] == "en"


def test_language_pin_propagates(voice_home, monkeypatch):
    voice_home({"stt": {"provider": "groq", "language": "de"}})
    monkeypatch.setenv("GROQ_API_KEY", "gsk_env456")
    stt = _resolve()["stt"]
    assert stt["mode"] == "direct"
    assert stt["language"] == "de"


def test_several_languages_reach_only_a_model_that_takes_a_list(voice_home, monkeypatch):
    monkeypatch.setenv("VOICE_TOOLS_OPENAI_KEY", "sk-test")
    for model, sent in (("gpt-transcribe", "en, ko"), ("gpt-4o-transcribe", None)):
        voice_home({"stt": {"provider": "openai", "language": "en, ko", "openai": {"model": model}}})
        assert _resolve()["stt"]["language"] == sent


def test_local_whisper_relays(voice_home):
    voice_home({"stt": {"provider": "local"}})
    stt = _resolve()["stt"]
    # The CONTRACT is the verdict: a server-host-only provider must relay.
    # The reason string varies with the host (faster-whisper installed vs
    # not, lazy installs allowed vs not) — don't pin it.
    assert stt["mode"] == "relay"
    assert "api_key" not in stt


def test_missing_credentials_relay(voice_home):
    voice_home({"stt": {"provider": "groq"}})
    stt = _resolve()["stt"]
    assert stt["mode"] == "relay"


def test_client_direct_gate_forces_relay(voice_home, monkeypatch):
    voice_home({
        "voice": {"client_direct": False},
        "stt": {"provider": "groq"},
        "tts": {"provider": "openai"},
    })
    monkeypatch.setenv("GROQ_API_KEY", "gsk_env456")
    monkeypatch.setenv("OPENAI_API_KEY", "sk_test")
    result = _resolve()
    assert result["stt"]["mode"] == "relay"
    assert result["tts"]["mode"] == "relay"
    assert "client_direct" in result["stt"]["reason"]


@pytest.mark.parametrize("client_direct", [0, []])
def test_client_direct_unrecognized_values_force_relay(voice_home, monkeypatch, client_direct):
    """Regression for #140123: only explicit enabled values may expose direct credentials."""
    voice_home({
        "voice": {"client_direct": client_direct},
        "stt": {"provider": "groq"},
        "tts": {"provider": "openai"},
    })
    monkeypatch.setenv("GROQ_API_KEY", "gsk_env456")
    monkeypatch.setenv("OPENAI_API_KEY", "sk_test")
    result = _resolve()
    assert result["stt"]["mode"] == "relay"
    assert result["tts"]["mode"] == "relay"


@pytest.mark.parametrize("voice", ["client_direct: false", ["client_direct"], False, 0, "", []])
def test_voice_section_that_is_not_a_mapping_forces_relay(voice_home, monkeypatch, voice):
    voice_home({"voice": voice, "tts": {"provider": "openai"}})
    monkeypatch.setenv("OPENAI_API_KEY", "sk_test")
    assert _resolve()["tts"]["mode"] == "relay"


@pytest.mark.parametrize("had_a_good_read", [True, False], ids=["older-copy", "defaults"])
def test_config_file_that_cannot_be_parsed_forces_relay(voice_home, monkeypatch, had_a_good_read):
    """The loader answers a broken file from an older copy or the defaults; neither knows the switch."""
    import os
    from pathlib import Path

    monkeypatch.setenv("OPENAI_API_KEY", "sk_test")
    good = {"tts": {"provider": "openai"}}
    voice_home(good)
    if had_a_good_read:
        assert _resolve()["tts"]["mode"] == "direct"
    broken = yaml.safe_dump({**good, "voice": {"client_direct": False}}) + "tts: [unclosed\n"
    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(broken)
    tts = _resolve()["tts"]
    assert tts["mode"] == "relay" and "api_key" not in tts and "client_direct" in tts["reason"]


@pytest.mark.parametrize("client_direct", [1, "on", None])
def test_client_direct_written_as_one_or_on_or_left_empty_stays_direct(voice_home, monkeypatch, client_direct):
    voice_home({"voice": {"client_direct": client_direct}, "tts": {"provider": "openai"}})
    monkeypatch.setenv("OPENAI_API_KEY", "sk_test")
    assert _resolve()["tts"]["mode"] == "direct"


def test_client_direct_config_read_failure_forces_relay(voice_home, monkeypatch):
    voice_home({
        "stt": {"provider": "groq"},
        "tts": {"provider": "openai"},
    })
    monkeypatch.setenv("GROQ_API_KEY", "gsk_env456")
    monkeypatch.setenv("OPENAI_API_KEY", "sk_test")
    from hermes_cli import config

    def fail_load_config():
        raise OSError("config unavailable")

    monkeypatch.setattr(config, "load_config", fail_load_config)
    result = _resolve()
    assert result["stt"]["mode"] == "relay"
    assert result["tts"]["mode"] == "relay"
    # The gate itself relayed: no provider resolution ran with a config that could not be read.
    assert "client_direct" in result["stt"]["reason"] and "client_direct" in result["tts"]["reason"]


def test_stt_disabled_relays(voice_home, monkeypatch):
    voice_home({"stt": {"enabled": False, "provider": "groq"}})
    monkeypatch.setenv("GROQ_API_KEY", "gsk_env456")
    assert _resolve()["stt"]["mode"] == "relay"


def test_edge_tts_relays_openai_goes_direct(voice_home, monkeypatch):
    # Default provider (edge) runs on the gateway host only.
    voice_home({})
    result = _resolve()
    assert result["tts"]["mode"] == "relay"

    voice_home({"tts": {"provider": "openai", "openai": {"voice": "nova"}}})
    monkeypatch.setenv("OPENAI_API_KEY", "sk_direct789")
    tts = _resolve()["tts"]
    assert tts["mode"] == "direct"
    assert tts["wire"] == "openai-speech"
    assert tts["api_key"] == "sk_direct789"
    assert tts["voice"] == "nova"
    assert tts["model"]
    # The stock delivery direction rides the direct config like the relay request; unset extras
    # stay off the wire, set ones ride verbatim, and "" turns the direction off.
    assert tts["extra_body"] == {"instructions": DEFAULT_CONFIG["tts"]["openai"]["instructions"]}

    voice_home({"tts": {"provider": "openai",
                        "openai": {"voice": "nova", "consent_attestation": "I own this voice", "instructions": ""}}})
    assert _resolve()["tts"]["extra_body"] == {"consent_attestation": "I own this voice"}


def test_direct_openai_stt_names_the_replacement_once_openai_refused_the_model(voice_home, monkeypatch):
    from speech.transcription import cloud
    monkeypatch.setenv("VOICE_TOOLS_OPENAI_KEY", "sk-test")
    monkeypatch.setattr(cloud, "_refused_openai_models", set())
    voice_home({"stt": {"provider": "openai", "openai": {"model": "whisper-1"}}})
    assert _resolve()["stt"]["model"] == "whisper-1"
    cloud._refused_openai_models.add(("sk-test", "whisper-1"))
    assert _resolve()["stt"]["model"] == "gpt-transcribe"
    voice_home({"stt": {"provider": "openai", "openai": {"model": "whisper-1", "base_url": "http://speech.example/v1"}}})
    assert _resolve()["stt"]["model"] == "whisper-1"


def test_direct_openai_tts_carries_the_voice_and_pcm_rate_its_endpoint_takes(voice_home, monkeypatch):
    """An unset voice is marin only for gpt-*-tts at OpenAI; tts-1 and a compatible server get
    alloy. The PCM rate a compatible server streams at reaches the renderer."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk_direct789")
    voice_home({"tts": {"provider": "openai"}})
    assert _resolve()["tts"]["voice"] == "marin"

    voice_home({"tts": {"provider": "openai", "openai": {"model": "tts-1"}}})
    assert _resolve()["tts"]["voice"] == "alloy"

    voice_home({"tts": {"provider": "openai",
                        "openai": {"base_url": "http://localhost:8880/v1", "pcm_sample_rate": 44100}}})
    tts = _resolve()["tts"]
    assert (tts["voice"], tts["pcm_sample_rate"]) == ("alloy", 44100)


def test_elevenlabs_tts_direct_carries_voice_and_model(voice_home, monkeypatch):
    voice_home({
        "tts": {
            "provider": "elevenlabs",
            "elevenlabs": {"voice_id": "voice123", "model_id": "eleven_turbo_v2"},
            "streaming": {"min_len": 6},
        },
    })
    monkeypatch.setenv("ELEVENLABS_API_KEY", "el_key")
    tts = _resolve()["tts"]
    assert tts["mode"] == "direct"
    assert tts["wire"] == "elevenlabs-tts"
    assert tts["voice"] == "voice123"
    assert tts["model"] == "eleven_turbo_v2"
    assert "elevenlabs.io" in tts["base_url"]
    # Desktop client-direct playback cuts sentences with tts.streaming.min_len too (#96927).
    assert tts["min_len"] == 6


def test_command_provider_relays(voice_home, monkeypatch):
    voice_home({
        "stt": {
            "provider": "my-whisper",
            "providers": {"my-whisper": {"type": "command", "command": "whisper {input_path}"}},
        },
    })
    assert _resolve()["stt"]["mode"] == "relay"


def test_xai_oauth_without_api_key_relays(voice_home):
    # xAI OAuth bearers refresh server-side; never hand them to the client.
    voice_home({"stt": {"provider": "xai"}})
    stt = _resolve()["stt"]
    assert stt["mode"] == "relay"


def test_xai_env_key_goes_direct(voice_home, monkeypatch):
    voice_home({"stt": {"provider": "xai"}})
    monkeypatch.setenv("XAI_API_KEY", "xai_key1")
    monkeypatch.delenv("STT_XAI_MODEL", raising=False)
    stt = _resolve()["stt"]
    assert stt["mode"] == "direct"
    assert stt["wire"] == "xai-stt"
    assert stt["api_key"] == "xai_key1"
    assert stt["model"] == "grok-voice-transcribe-2.0"


def test_xai_config_model_reaches_client(voice_home, monkeypatch):
    voice_home({"stt": {"provider": "xai", "xai": {"model": "grok-voice-transcribe-1.0"}}})
    monkeypatch.setenv("XAI_API_KEY", "xai_key1")
    assert _resolve()["stt"]["model"] == "grok-voice-transcribe-1.0"


def test_voice_chat_streams_stt_without_the_dictation_opt_in(voice_home, monkeypatch):
    """voice.streaming_stt (default auto) gives Voice Chat live STT when the provider has a wire,
    while dictation keeps following stt.streaming; off and a wire-less provider never stream."""
    monkeypatch.setenv("XAI_API_KEY", "xai_key1")
    voice_home({"stt": {"provider": "xai"}})
    stt = _resolve()["stt"]
    assert (stt["streaming"], stt["streaming_conversation"]) == (False, True)

    voice_home({"stt": {"provider": "xai"}, "voice": {"streaming_stt": "on"}})
    stt = _resolve()["stt"]
    assert (stt["streaming"], stt["streaming_conversation"]) == (True, True)

    # A bare YAML `off` arrives as False.
    voice_home({"stt": {"provider": "xai", "streaming": True}, "voice": {"streaming_stt": False}})
    stt = _resolve()["stt"]
    assert (stt["streaming"], stt["streaming_conversation"]) == (True, False)

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    voice_home({"stt": {"provider": "groq"}})
    assert _resolve()["stt"]["streaming_conversation"] is False


def test_direct_stt_carries_the_gateway_transcription_timeout(voice_home, monkeypatch):
    """The Desktop's direct request must honour ``stt.openai.timeout`` (default 60 s) like the gateway."""
    voice_home({"stt": {"provider": "xai"}})
    monkeypatch.setenv("XAI_API_KEY", "xai_key1")
    assert _resolve()["stt"]["timeout_s"] == 60

    voice_home({"stt": {"provider": "xai", "openai": {"timeout": "5"}}})
    assert _resolve()["stt"]["timeout_s"] == 5


def test_resolution_never_raises(voice_home, monkeypatch):
    """A broken config section degrades to relay, never a 500."""
    voice_home({"stt": "not-a-dict", "tts": ["also", "wrong"]})
    result = _resolve()
    assert result["stt"]["mode"] in {"direct", "relay"}
    assert result["tts"]["mode"] in {"direct", "relay"}


def test_direct_stt_carries_the_label_relay_errors_use(voice_home, monkeypatch):
    """One provider name on both paths: the desktop's direct-path errors read the label the relay's use."""
    from speech.transcription.settings import stt_provider_label

    voice_home({"stt": {"provider": "groq"}})
    monkeypatch.setenv("GROQ_API_KEY", "gsk_env456")
    stt = _resolve()["stt"]
    assert stt["mode"] == "direct"
    assert stt["label"] == stt_provider_label("groq") == "Groq"


def test_elevenlabs_stt_direct_honors_configured_model_id(voice_home, monkeypatch):
    # The setup wizard, the config defaults and the relay path all key this
    # ``model_id``; client-direct must read the same key or a pinned model is
    # silently replaced by the default.
    voice_home({
        "stt": {
            "provider": "elevenlabs",
            "elevenlabs": {"model_id": "scribe_v1"},
        },
    })
    monkeypatch.setenv("ELEVENLABS_API_KEY", "el_key")
    stt = _resolve()["stt"]
    assert stt["mode"] == "direct"
    assert stt["wire"] == "elevenlabs-stt"
    assert stt["model"] == "scribe_v1"


@pytest.mark.parametrize("stt, env, path", [
    ({"provider": "elevenlabs"}, {}, "/speech-to-text"),
    ({"provider": "elevenlabs", "elevenlabs": {"tag_audio_events": True, "diarize": "yes"}}, {}, "/speech-to-text"),
    ({"provider": "xai"}, {"XAI_BASE_URL": "https://eu-west-1.api.x.ai/v1"}, "/stt"),
    ({"provider": "xai", "xai": {"format": False, "diarize": True}}, {}, "/stt"),
    ({"provider": "xai", "language": "", "xai": {"diarize": True}}, {}, "/stt"),
])
def test_direct_request_carries_what_the_relay_sends(voice_home, monkeypatch, tmp_path, stt, env, path):
    """Same config, both paths: the relay's real request and the one the desktop is told to build are equal."""
    from speech.transcription import cloud, transcriber

    for var in ("HERMES_XAI_BASE_URL", "XAI_BASE_URL", "XAI_STT_BASE_URL", "ELEVENLABS_STT_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    for var, value in {"ELEVENLABS_API_KEY": "key", "XAI_API_KEY": "key", **env}.items():
        monkeypatch.setenv(var, value)
    voice_home({"stt": stt})
    sent = {}

    def record(url, headers, file_path, data):
        sent.update(url=url, data=data)
        raise ConnectionError("recorded")

    monkeypatch.setattr(cloud, "_post_audio_multipart", record)
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"x")
    transcriber._route_stt_provider(str(clip), stt["provider"], transcriber._load_stt_config(), None, None, None)

    direct = _resolve()["stt"]
    model, language = {"elevenlabs": ("model_id", "language_code"), "xai": ("model", "language")}[stt["provider"]]
    told = {model: direct["model"], **({language: direct["language"]} if direct["language"] else {})}
    assert (direct["base_url"] + path, {**told, **direct["extra_fields"]}) == (sent["url"], sent["data"])


def test_direct_openai_shape_carries_prompt_and_a_model_the_provider_serves(voice_home, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "key")
    monkeypatch.setenv("MISTRAL_API_KEY", "key")
    voice_home({"stt": {"provider": "groq", "prompt": "Hermes, kanban", "groq": {"model": "whisper-1"}},
                "voice": {"stop_phrases": ["bye"]}})
    stt = _resolve()["stt"]
    assert (stt["model"], stt["extra_fields"]) == ("whisper-large-v3-turbo", {"prompt": "Hermes, kanban"})
    assert stt["hallucination_filter"]["keep"] == ["bye"]

    # Mistral's transcription API has no prompt field.
    voice_home({"stt": {"provider": "mistral", "prompt": "Hermes, kanban"}})
    monkeypatch.setattr(importlib.import_module("speech.transcription.transcriber"), "_HAS_MISTRAL", True)
    assert _resolve()["stt"]["extra_fields"] == {}


@pytest.mark.parametrize("base_url, sent", [
    ("http://192.168.1.5:8000/v1", "whisper-large-v3"), ("https://api.openai.com/v1", "whisper-1")])
def test_self_hosted_endpoint_gets_the_configured_model_on_both_paths(
        voice_home, monkeypatch, tmp_path, base_url, sent):
    """Only OpenAI itself lacks the Groq-hosted Whisper names; a compatible server may serve them."""
    from speech.transcription import cloud, transcriber

    voice_home({"stt": {"provider": "openai", "openai": {
        "base_url": base_url, "api_key": "key", "model": "whisper-large-v3"}}})
    monkeypatch.setattr(transcriber, "_HAS_OPENAI", True)
    relay = {}

    class Client:
        def __init__(self):
            self.audio = self.transcriptions = self

        def create(self, **kwargs):
            relay.update(kwargs)
            return "hi"

    monkeypatch.setattr(cloud, "_with_openai_client", lambda key, url, path, label, run: run(Client()))
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"x")
    transcriber._route_stt_provider(str(clip), "openai", transcriber._load_stt_config(), None, None, None)

    assert (_resolve()["stt"]["model"], relay["model"]) == (sent, sent)


def _host_sdks(monkeypatch, installed: bool):
    """Whether the host has the optional speech SDKs; it cannot add them on first use."""
    monkeypatch.setattr(importlib.import_module("pm.install"), "lazy_installs_allowed", lambda: False)
    monkeypatch.setattr(importlib.import_module("pm.extras"), "available", lambda extra: installed)


@pytest.mark.parametrize("sdk_installed", [True, False])
def test_direct_tts_says_whether_the_host_can_synthesize(voice_home, monkeypatch, sdk_installed):
    """The direct call needs no SDK on the host, the relay does: each has its own field."""
    voice_home({"tts": {"provider": "elevenlabs"}})
    monkeypatch.setenv("ELEVENLABS_API_KEY", "el_key")
    _host_sdks(monkeypatch, sdk_installed)

    tts = _resolve()["tts"]

    assert (tts["mode"], tts["available"], tts["relay_available"]) == ("direct", True, sdk_installed)


def test_direct_tts_stays_available_when_the_host_check_fails(voice_home, monkeypatch):
    voice_home({"tts": {"provider": "elevenlabs"}})
    monkeypatch.setenv("ELEVENLABS_API_KEY", "el_key")

    def failing_check():
        raise RuntimeError("check failed")

    monkeypatch.setattr(importlib.import_module("tools.tts_tool"), "check_tts_requirements", failing_check)

    tts = _resolve()["tts"]

    assert (tts["mode"], tts["available"]) == ("direct", True)
    assert "relay_available" not in tts


def test_relay_tts_reports_the_host_in_available_only(voice_home, monkeypatch):
    voice_home({"tts": {"provider": "elevenlabs"}, "voice": {"client_direct": False}})
    monkeypatch.setenv("ELEVENLABS_API_KEY", "el_key")
    _host_sdks(monkeypatch, False)

    tts = _resolve()["tts"]

    assert (tts["mode"], tts["available"]) == ("relay", False)
    assert "relay_available" not in tts


def test_an_address_that_passes_speech_on_still_gets_a_model_the_vendor_serves(voice_home):
    """The Nous gateway to OpenAI, or a proxy in front of Groq: another vendor's name would fail every clip."""
    from speech.transcription.settings import served_stt_model
    from tools.managed_tool_gateway import build_vendor_gateway_url

    voice_home({})
    managed = build_vendor_gateway_url("openai-audio") + "/v1"
    assert served_stt_model("openai", "whisper-large-v3", managed) == "whisper-1"
    assert served_stt_model("groq", "whisper-1", "https://proxy.example/v1") == "whisper-large-v3-turbo"
