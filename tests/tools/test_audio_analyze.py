"""Real registry, config, resolver and SDK dispatch with only HTTP replaced by a test transport."""

import base64
import json
import sys
from types import ModuleType, SimpleNamespace

import httpx
import pytest

from tools.audio_tools import check_audio_requirements
from tools.registry import registry
from tests.tools.test_audio_prepare import stereo_wav


def _install_stub_google_plugin(monkeypatch):
    """Register a minimal external ``google`` plugin stub in sys.modules and providers."""
    import providers
    from providers.base import ProviderProfile

    pkg_name = "_test_google_provider_stub"
    pkg_mod = ModuleType(pkg_name)
    pkg_mod.__path__ = []
    api_key_mod = ModuleType(f"{pkg_name}.api_key")
    adapter_mod = ModuleType(f"{pkg_name}.native_adapter")

    class GeminiAPIError(Exception):
        pass

    class AsyncGeminiNativeClient:
        def __init__(self, calls):
            self.calls = calls
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _create(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Strings and wind."))],
                usage=None,
            )

        async def close(self):
            return None

    setattr(adapter_mod, "GeminiAPIError", GeminiAPIError)
    setattr(adapter_mod, "AsyncGeminiNativeClient", AsyncGeminiNativeClient)

    class _StubGeminiProfile(ProviderProfile):
        pass

    _StubGeminiProfile.__module__ = f"{pkg_name}.api_key"
    stub_profile = _StubGeminiProfile(name="gemini")

    monkeypatch.setitem(sys.modules, pkg_name, pkg_mod)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.api_key", api_key_mod)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.native_adapter", adapter_mod)
    real_get = providers.get_provider_profile
    monkeypatch.setattr(
        providers,
        "get_provider_profile",
        lambda name: stub_profile if name == "gemini" else real_get(name),
    )
    return adapter_mod


def test_native_adapter_follows_the_plugin_move_and_degrades_without_it(monkeypatch):
    """The native client comes from the google plugin; an unloaded plugin is not a crash."""
    import providers
    from tools import audio_tools

    # Without an installed google plugin, _native_adapter() degrades to None.
    real_get = providers.get_provider_profile
    monkeypatch.setattr(providers, "get_provider_profile", lambda name: None if name == "gemini" else real_get(name))
    monkeypatch.delitem(sys.modules, "plugins.model_providers.google.native_adapter", raising=False)
    assert audio_tools._native_adapter() is None

    # With an external google plugin registered, _native_adapter() resolves its native_adapter module.
    stub_adapter = _install_stub_google_plugin(monkeypatch)
    adapter = audio_tools._native_adapter()
    assert adapter is stub_adapter
    assert getattr(adapter, "AsyncGeminiNativeClient", None) is not None


@pytest.fixture
def audio_route(tmp_path, monkeypatch):
    from hermes_cli.config import save_config
    from agent import auxiliary_client
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    cfg = {"auxiliary": {"audio": {"provider": "custom", "model": "audio-model",
                                   "base_url": "https://audio.example/v1", "api_key": "test-key"}}}
    save_config(cfg)
    requests = []
    response = {"status_code": 200, "id": "test", "object": "chat.completion", "created": 1, "model": "audio-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Piano and rain."},
                             "finish_reason": "stop"}]}

    def handle(request):
        requests.append(request)
        return httpx.Response(response["status_code"], json=response)

    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(auxiliary_client, "_openai_http_client_kwargs", lambda url, async_mode=False: {
        "http_client": (httpx.AsyncClient if async_mode else httpx.Client)(transport=transport)})
    return cfg, requests, response


def analyze(source):
    return json.loads(registry.dispatch("audio_analyze", {"audio_url": str(source), "question": "What do you hear?"},
                                        task_id="audio-test"))


def test_registry_sends_raw_audio_and_returns_only_text(audio_route, tmp_path):
    _, requests, _ = audio_route
    path = tmp_path / "recording.wav"
    path.write_bytes(stereo_wav())
    assert check_audio_requirements()
    result = analyze(path)
    assert result["analysis"] == "Piano and rain."
    assert len(requests) == 1
    request = requests[0]
    assert str(request.url) == "https://audio.example/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer test-key"
    payload = json.loads(request.content)
    assert payload["model"] == "audio-model"
    assert payload["modalities"] == ["text"]
    audio = payload["messages"][0]["content"][1]["input_audio"]
    assert base64.b64decode(audio["data"]) == path.read_bytes()
    assert audio["format"] == "wav"
    assert audio["data"] not in json.dumps(result)


def test_empty_response_does_not_claim_analysis(audio_route, tmp_path):
    _, _, response = audio_route
    response["choices"][0]["message"]["content"] = None
    path = tmp_path / "recording.wav"
    path.write_bytes(stereo_wav())
    assert "no text analysis" in analyze(path)["error"]


def test_audio_tool_respects_source_boundaries(audio_route, tmp_path, monkeypatch):
    _, requests, _ = audio_route
    path = tmp_path / "outside.wav"
    path.write_bytes(stereo_wav())
    assert "error" in analyze("http://127.0.0.1/private.wav")
    secret = tmp_path / ".env"
    secret.write_bytes(stereo_wav())
    assert "error" in analyze(secret)
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    from tools import image_source
    monkeypatch.setattr(image_source, "_get_active_env", lambda task_id: None)
    assert "error" in analyze(path)
    # The same path can be read from the active sandbox, with the caller's task identity.
    sandbox_data = stereo_wav() + b"sandbox"
    seen = []

    def active_env(task_id):
        seen.append(task_id)
        return SimpleNamespace(execute=lambda cmd: {"returncode": 0, "output": base64.b64encode(sandbox_data).decode()})

    monkeypatch.setattr(image_source, "_get_active_env", active_env)
    assert analyze(path)["analysis"] == "Piano and rain."
    assert seen == ["audio-test"]
    assert len(requests) == 1
    audio = json.loads(requests[0].content)["messages"][0]["content"][1]["input_audio"]
    assert base64.b64decode(audio["data"]) == sandbox_data


def test_no_implicit_model_or_fallback(audio_route, tmp_path):
    from hermes_cli.config import save_config
    cfg, requests, _ = audio_route
    path = tmp_path / "recording.wav"
    path.write_bytes(stereo_wav())
    cfg["auxiliary"]["audio"]["provider"] = "auto"
    save_config(cfg)
    assert not check_audio_requirements()
    assert "explicit" in analyze(path)["error"]
    assert not requests


def test_provider_failure_does_not_fallback_or_echo_audio(audio_route, tmp_path):
    _, requests, response = audio_route
    response.update(status_code=429, error={"message": "quota exhausted", "type": "rate_limit_error"})
    path = tmp_path / "recording.wav"
    path.write_bytes(stereo_wav())
    result = analyze(path)
    assert "RateLimitError" in result["error"]
    assert len(requests) == 1
    assert base64.b64encode(path.read_bytes()).decode() not in json.dumps(result)


@pytest.mark.parametrize("container,mime", [("wav", "audio/wav"), ("m4a", "audio/m4a")])
def test_gemini_native_route_receives_inline_audio(audio_route, tmp_path, monkeypatch, container, mime):
    from agent import auxiliary_client
    from hermes_cli.config import save_config

    cfg, _, _ = audio_route
    cfg["auxiliary"]["audio"] = {"provider": "gemini", "model": "gemini-audio-model", "api_key": "test-gemini-key"}
    save_config(cfg)
    stub_adapter = _install_stub_google_plugin(monkeypatch)
    captured = []
    client = stub_adapter.AsyncGeminiNativeClient(captured)
    monkeypatch.setattr(
        auxiliary_client,
        "resolve_provider_client",
        lambda *a, **kw: (client, "gemini-audio-model"),
    )

    path = tmp_path / f"recording.{container}"
    # The request test checks byte preservation; real M4A decoding is tested with ffmpeg separately.
    path.write_bytes(stereo_wav() if container == "wav" else b"\x00\x00\x00\x18ftypM4A " + b"fixture")
    assert analyze(path)["analysis"] == "Strings and wind."
    assert len(captured) == 1
    call = captured[0]
    assert call["model"] == "gemini-audio-model"
    audio_block = call["messages"][0]["content"][1]
    assert audio_block["type"] == "input_audio"
    assert audio_block["input_audio"]["format"] == container
    assert base64.b64decode(audio_block["input_audio"]["data"]) == path.read_bytes()
