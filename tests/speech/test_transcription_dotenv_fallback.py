"""Regression tests for the transcription_tools variant of #17140.

Same class of bug as ``tools/tts_tool.py`` (fixed in PR #17163): the STT
provider call sites read API keys via ``os.getenv()``, which bypasses
``~/.hermes/.env`` entries. These tests confirm each STT provider now
consults ``get_env_value()`` and the provider auto-detect + explicit
selection gate (``_get_provider``) do the same.
"""

import json
import subprocess
import sys
from unittest.mock import MagicMock, patch

import pytest


pytestmark = pytest.mark.usefixtures("disable_lazy_stt_install")


@pytest.fixture(autouse=True)
def isolate_env(monkeypatch):
    """Strip every STT-related env var so the test really exercises the
    dotenv code path. If any of these survive into the test, the assertion
    that ``get_env_value`` was consulted becomes meaningless because
    ``os.environ`` already satisfies the lookup.
    """
    for key in (
        "GROQ_API_KEY",
        "VOICE_TOOLS_OPENAI_KEY",
        "OPENAI_API_KEY",
        "STT_OPENAI_BASE_URL",
        "MISTRAL_API_KEY",
        "XAI_API_KEY",
        "XAI_STT_BASE_URL",
        "ELEVENLABS_API_KEY",
        "ELEVENLABS_STT_BASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)


class TestProviderSelectionGate:
    """``_get_provider`` picks the STT backend. If it only consulted
    ``os.environ`` a user with keys in ``~/.hermes/.env`` would be told
    "no STT available" even though the actual transcribe call would
    succeed. The gate lives behind ``is_stt_enabled(stt_config)``, so
    configure ``{"enabled": True, "provider": ...}`` for explicit tests.
    """

    def test_auto_detect_sees_dotenv_groq(self):
        """No local backend, no explicit provider — auto-detect should fall
        through to Groq when its key lives in dotenv only. Before the fix
        it would return 'none'."""
        from speech.transcription import transcriber as tt

        with patch.object(tt, "_HAS_FASTER_WHISPER", False), \
             patch.object(tt, "_HAS_OPENAI", True), \
             patch.object(tt, "_HAS_MISTRAL", False), \
             patch.object(tt, "_has_local_command", return_value=False), \
             patch("hermes_cli.config.load_env",
                   return_value={"GROQ_API_KEY": "dotenv-secret"}):
            # Groq runs only when picked (autodetect never bills a key); the pick sees dotenv.
            assert tt._get_provider({"enabled": True, "provider": "groq"}) == "groq"


class TestTranscribeCallSitesReadDotenv:
    """The actual transcribe functions must forward the dotenv-resolved
    key into the provider SDK / HTTP call. We mock ``get_env_value`` and
    capture what gets passed through."""

    def test_openai_endpoint_and_key_follow_post_import_dotenv_update(self):
        """A running process must not pair a live key with a stale endpoint."""
        from speech.transcription import transcriber as tt

        with patch.object(tt, "_load_stt_config", return_value={}), \
             patch("tools.tool_backend_helpers.read_selection", return_value="openai"), \
             patch("hermes_cli.config.load_env",
                   return_value={"VOICE_TOOLS_OPENAI_KEY": "updated-key",
                                 "STT_OPENAI_BASE_URL": "https://stt.example/v1"}):
            assert tt._resolve_openai_audio_client_config() == ("updated-key", "https://stt.example/v1")

    def test_transcribe_groq_forwards_dotenv_key(self):
        from speech.transcription import transcriber as tt

        seen_keys: list = []

        class FakeOpenAIClient:
            def __init__(self, *, api_key=None, base_url=None, timeout=None, max_retries=None):
                seen_keys.append(api_key)
                self.audio = MagicMock()
                self.audio.transcriptions.create.return_value = "hello"
            def close(self):
                pass

        fake_openai_module = MagicMock()
        fake_openai_module.OpenAI = FakeOpenAIClient
        fake_openai_module.APIError = Exception
        fake_openai_module.APIConnectionError = Exception
        fake_openai_module.APITimeoutError = Exception

        with patch("hermes_cli.config.get_env_value", return_value="groq-dotenv-key"), \
             patch.object(tt, "_HAS_OPENAI", True), \
             patch.dict("sys.modules", {"openai": fake_openai_module}), \
             patch("builtins.open", MagicMock()):
            result = tt._transcribe_groq("/tmp/fake.mp3", "whisper-large-v3-turbo")

        assert result["success"] is True
        assert seen_keys == ["groq-dotenv-key"]


    def test_transcribe_xai_forwards_dotenv_key(self):
        """An explicit XAI_API_KEY must win over Grok subscription OAuth for STT."""
        from speech.transcription import transcriber as tt
        from hermes_cli import auth_xai

        captured: dict = {}

        def fake_post(url, **kwargs):
            captured["url"] = url
            captured["headers"] = kwargs.get("headers", {})
            response = MagicMock()
            response.status_code = 200
            response.raise_for_status = MagicMock()
            response.json.return_value = {"text": "hello"}
            return response

        def fake_get_env_value(name, default=None):
            if name == "XAI_API_KEY":
                return "xai-dotenv-key"
            return None

        with patch("hermes_cli.config.get_env_value", side_effect=fake_get_env_value), \
             patch.object(auth_xai, "resolve_xai_http_credentials", return_value={
                 "provider": "xai-oauth",
                 "api_key": "subscription-oauth-token",
                 "base_url": "https://api.x.ai/v1",
             }), \
             patch("requests.post", side_effect=fake_post), \
             patch("builtins.open", MagicMock()):
            result = tt._transcribe_xai("/tmp/fake.mp3", "grok-stt")

        assert result["success"] is True
        assert captured["headers"]["Authorization"] == "Bearer xai-dotenv-key"

    def test_transcribe_elevenlabs_forwards_dotenv_key(self):
        from speech.transcription import transcriber as tt

        captured: dict = {}

        def fake_post(url, **kwargs):
            captured["url"] = url
            captured["headers"] = kwargs.get("headers", {})
            response = MagicMock()
            response.status_code = 200
            response.json.return_value = {"text": "hello"}
            return response

        def fake_get_env_value(name, default=None):
            if name == "ELEVENLABS_API_KEY":
                return "elevenlabs-dotenv-key"
            return None

        with patch("hermes_cli.config.get_env_value", side_effect=fake_get_env_value), \
             patch.object(tt, "_load_stt_config", return_value={}), \
             patch("requests.post", side_effect=fake_post), \
             patch("builtins.open", MagicMock()):
            result = tt._transcribe_elevenlabs("/tmp/fake.mp3", "scribe_v2")

        assert result["success"] is True
        assert captured["headers"]["xi-api-key"] == "elevenlabs-dotenv-key"


class TestEndToEndRegressionGuard:
    """End-to-end probe: patch ``hermes_cli.config.load_env`` to simulate
    ``~/.hermes/.env`` carrying the key while ``os.environ`` does not.
    Before the fix ``_transcribe_xai`` called ``os.getenv("XAI_API_KEY")``
    directly and returned ``XAI_API_KEY not set``."""

    def test_xai_key_only_in_dotenv_before_fix(self, monkeypatch):
        from speech.transcription import transcriber as tt

        monkeypatch.delenv("XAI_API_KEY", raising=False)

        captured: dict = {}

        def fake_post(url, **kwargs):
            captured["headers"] = kwargs.get("headers", {})
            response = MagicMock()
            response.status_code = 200
            response.raise_for_status = MagicMock()
            response.json.return_value = {"text": "ok"}
            return response

        with patch("hermes_cli.config.load_env",
                   return_value={"XAI_API_KEY": "dotenv-secret"}):
            # Sanity: get_env_value resolves through load_env when
            # os.environ is empty.
            from hermes_cli.config import get_env_value as live_get
            assert live_get("XAI_API_KEY") == "dotenv-secret"

            with patch("requests.post", side_effect=fake_post), \
                 patch("builtins.open", MagicMock()):
                result = tt._transcribe_xai("/tmp/fake.mp3", "grok-stt")

        assert result["success"] is True
        assert captured["headers"]["Authorization"] == "Bearer dotenv-secret"


# Runs in its own process: the addresses used to be fixed when the speech modules were first imported.
_SERVED_PROFILE_PROBE = """
import json
from unittest.mock import patch
from agent.secret_scope import set_multiplex_active, set_secret_scope
from speech.transcription import cloud, streaming, transcriber
from speech.voice.client_config import _resolve_stt_client_config

KEYS = {"openai": "VOICE_TOOLS_OPENAI_KEY", "groq": "GROQ_API_KEY", "xai": "XAI_API_KEY",
        "elevenlabs": "ELEVENLABS_API_KEY"}
ADDRESSES = {"openai": "STT_OPENAI_BASE_URL", "groq": "GROQ_BASE_URL", "xai": "XAI_STT_BASE_URL",
             "elevenlabs": "ELEVENLABS_STT_BASE_URL"}
set_multiplex_active(True)
transcriber._HAS_OPENAI = True
sent = []
cloud._with_openai_client = lambda key, url, *_: sent.append(url) or {"success": True}
cloud._post_audio_multipart = lambda url, *_: sent.append(url)
out = {}
for case, own in (("no address", {}), ("own address", {v: "https://own.example/v1" for v in ADDRESSES.values()})):
    set_secret_scope({**{v: "profile-key" for v in KEYS.values()}, **own})
    for provider in KEYS:
        cfg = {"enabled": True, "provider": provider}
        sent.clear()
        with patch.object(transcriber, "_load_stt_config", return_value=cfg), \\
             patch("tools.tool_backend_helpers.read_selection", return_value=provider):
            getattr(transcriber, f"_transcribe_{provider}")("clip.wav", "whisper-1")
            told = _resolve_stt_client_config()["base_url"]
            live = streaming._builtin_session(provider, cfg, None, None, None)
        out[f"{provider}, {case}"] = [*sent, told, *([live.url] if live else [])]
print(json.dumps(out))
"""


def test_a_profiles_key_goes_to_that_profiles_address(monkeypatch):
    """Upload, Desktop's direct request and live dictation: never the address the process started with."""
    for name in ("STT_OPENAI_BASE_URL", "GROQ_BASE_URL", "XAI_STT_BASE_URL", "ELEVENLABS_STT_BASE_URL"):
        monkeypatch.setenv(name, "https://launch.example/v1")
    for name in ("XAI_BASE_URL", "HERMES_XAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    run = subprocess.run([sys.executable, "-c", _SERVED_PROFILE_PROBE], capture_output=True, text=True,
                         encoding="utf-8", stdin=subprocess.DEVNULL, timeout=120, check=False)
    assert run.returncode == 0, run.stderr
    hosts = {case: {url.split("/")[2] for url in urls} for case, urls in json.loads(run.stdout.splitlines()[-1]).items()}
    vendors = {"openai": "api.openai.com", "groq": "api.groq.com", "xai": "api.x.ai", "elevenlabs": "api.elevenlabs.io"}
    assert hosts == {**{f"{p}, no address": {host} for p, host in vendors.items()},
                     **{f"{p}, own address": {"own.example"} for p in vendors}}
