"""Vision capability and fallback behavior through the real auxiliary route."""
import json
from copy import deepcopy

import httpx
import openai
import pytest

from agent import auxiliary_client as aux
from agent.auxiliary_client import async_call_llm, call_llm

_PRIMARY_ERRORS = {
    429: ({"message": "Rate limit exceeded", "type": "rate_limit_error"}, openai.RateLimitError),
    401: ({"message": "Invalid API key", "type": "authentication_error"}, openai.AuthenticationError),
}
# A 429 earns one same-provider retry; a 401 whose credential cannot be refreshed earns none.
_PRIMARY_ATTEMPTS = {429: 2, 401: 1}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Strip provider env vars and the module-level unhealthy cache so each test starts clean."""
    for key in (
        "OPENROUTER_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_KEY",
        "OPENAI_MODEL", "LLM_MODEL", "NOUS_INFERENCE_BASE_URL",
        "ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN",
        "NVIDIA_API_KEY", "NVIDIA_BASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)
    aux._aux_unhealthy_until.clear()
    aux._aux_unhealthy_logged_at.clear()
    yield
    aux._aux_unhealthy_until.clear()
    aux._aux_unhealthy_logged_at.clear()


def _image_messages():
    return [{"role": "user", "content": [
        {"type": "text", "text": "Describe this image."},
        {"type": "image_url", "image_url": {"url": "https://image.example/photo.png"}},
    ]}]


def _completion(request, payload):
    return httpx.Response(200, request=request, json={
        "id": "vision-result", "object": "chat.completion", "created": 0,
        "model": payload["model"],
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "image described"},
                     "finish_reason": "stop"}],
    })


def _mock_http(monkeypatch, respond):
    """Mock only HTTP I/O: config, provider routing, SDKs, retry, quarantine and both chains run."""
    async def async_send(client, request, **kwargs):
        return respond(request)

    monkeypatch.setattr(httpx.Client, "send", lambda client, request, **kwargs: respond(request))
    monkeypatch.setattr(httpx.AsyncClient, "send", async_send)


async def _call(async_mode, **kwargs):
    return await async_call_llm(**kwargs) if async_mode else call_llm(**kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("primary_status", [429, 401], ids=["capacity", "auth"])
@pytest.mark.parametrize("policy", ["auto", "AUTO", " auto ", "explicit-argument", "explicit-config"])
@pytest.mark.parametrize("task_fallback", ["missing", "healthy", "stale"])
async def test_vision_recovery_preserves_fallback_policy(
    monkeypatch, async_mode, primary_status, policy, task_fallback,
):
    """Auto walks the task chain, then the main chain, after its concrete backend fails;
    explicit providers keep their own fallback rules."""
    primary = {"provider": "openrouter", "model": "openai/gpt-4o"}
    task_entry = {
        "provider": "custom", "model": "task-vision",
        "base_url": "https://task.example/v1", "api_key": "task-key",
        "api_mode": "chat_completions",
    }
    main_entry = {
        "provider": "custom", "model": "main-vision",
        "base_url": "https://main.example/v1", "api_key": "main-key",
        "api_mode": "chat_completions",
    }
    config = {
        "model": {
            "provider": primary["provider"], "default": primary["model"],
            "supports_vision": True,
        },
        "auxiliary": {"vision": {
            "provider": primary["provider"] if policy == "explicit-config" else "auto",
            "model": primary["model"],
            # A duplicate of the failed route must be skipped using its concrete identity.
            "fallback_chain": [primary] + ([] if task_fallback == "missing" else [task_entry]),
        }},
        "fallback_providers": [primary, main_entry],
    }
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-key")
    messages = _image_messages()
    original_messages = deepcopy(messages)
    route_info = {}
    requests = []
    primary_error, primary_exc = _PRIMARY_ERRORS[primary_status]

    def respond(request):
        payload = json.loads(request.content)
        requests.append((request, payload, dict(route_info)))
        if request.url.host == "openrouter.ai":
            return httpx.Response(primary_status, request=request, json={"error": primary_error})
        if request.url.host == "task.example" and task_fallback == "stale":
            return httpx.Response(401, request=request, json={"error": _PRIMARY_ERRORS[401][0]})
        assert request.url.host in {"task.example", "main.example"}
        return _completion(request, payload)

    _mock_http(monkeypatch, respond)
    kwargs: dict = dict(
        task="vision", messages=messages, route_info=route_info,
        provider=(primary["provider"] if policy == "explicit-argument" else
                  None if policy == "explicit-config" else policy),
        max_tokens=73, temperature=0.2, timeout=19,
    )
    auto_policy = policy in {"auto", "AUTO", " auto "}
    if auto_policy or task_fallback == "healthy":
        result = await _call(async_mode, **kwargs)
        assert result.choices[0].message.content == "image described"
    else:
        with pytest.raises(primary_exc):
            await _call(async_mode, **kwargs)

    fallbacks = []
    if task_fallback != "missing":
        fallbacks.append(("task.example", task_entry["model"], "custom", "task-key"))
    if auto_policy and task_fallback != "healthy":
        fallbacks.append(("main.example", main_entry["model"], "custom", "main-key"))
    # Exact counts also prove the chains skip their duplicate of the failed route.
    primary_attempt = ("openrouter.ai", primary["model"], "openrouter", "primary-key")
    expected = [primary_attempt] * _PRIMARY_ATTEMPTS[primary_status] + fallbacks
    assert len(requests) == len(expected)
    for (request, payload, observed_route), (host, model, provider, key) in zip(requests, expected):
        assert request.url.host == host
        assert request.url.path.endswith("/chat/completions")
        assert request.headers["authorization"] == f"Bearer {key}"
        assert payload["model"] == model
        assert payload["messages"] == original_messages
        # Native shaping budgets OpenRouter; custom vision routes omit the cap.
        assert payload.get("max_completion_tokens", payload.get("max_tokens")) == (
            73 if provider == "openrouter" else None
        )
        assert payload["temperature"] == 0.2
        assert (observed_route["provider"], observed_route["model"]) == (provider, model)
    assert messages == original_messages
    landed = fallbacks[-1] if auto_policy or task_fallback == "healthy" else expected[0]
    assert (route_info["provider"], route_info["model"]) == (landed[2], landed[1])
    if task_fallback == "stale":
        assert aux._is_provider_unhealthy("custom", task_entry["base_url"])
        assert not aux._is_provider_unhealthy("custom", main_entry["base_url"])


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("candidate_provider,configured_model,wire_model", [
    ("custom", "text-only", "text-only"),
    ("custom", "custom/text-only", "text-only"),
    ("openrouter", "gpt-4o-mini", "openai/gpt-4o-mini"),
], ids=["unchanged", "stripped-prefix", "added-prefix"])
@pytest.mark.parametrize("override_spelling", ["configured", "resolved"])
@pytest.mark.parametrize("override_source", ["providers", "model_overrides"], ids=["provider-models", "model-overrides"])
async def test_auto_vision_skips_text_only_main_fallback_and_uses_later_vision_model(
    monkeypatch, async_mode, candidate_provider, configured_model, wire_model, override_spelling, override_source,
):
    """Exact configured overrides survive wire normalization and take precedence over wire-key overrides."""
    text_entry = {
        "provider": candidate_provider, "model": configured_model, "base_url": "https://text.example/v1",
        "api_key": "text-key",
    }
    overrides = {wire_model: {"supports_vision": True}}
    override_model = configured_model if override_spelling == "configured" else wire_model
    overrides[override_model] = {"supports_vision": False}
    vision_entry = {
        "provider": "custom", "model": "vision-ok", "base_url": "https://vision.example/v1",
        "api_key": "vision-key",
    }
    config = {
        "model": {
            "provider": "openrouter",
            "default": "openai/gpt-4o",
            "supports_vision": True,
        },
        override_source: {candidate_provider: {"models": overrides} if override_source == "providers" else overrides},
        "auxiliary": {"vision": {"provider": "auto", "model": "openai/gpt-4o"}},
        "fallback_providers": [text_entry, vision_entry],
    }
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-key")
    messages = _image_messages()
    requests = []

    def respond(request):
        payload = json.loads(request.content)
        requests.append((request.url.host, payload["model"], payload["messages"]))
        if request.url.host == "openrouter.ai":
            return httpx.Response(429, request=request, json={"error": _PRIMARY_ERRORS[429][0]})
        if request.url.host == "text.example":
            return httpx.Response(400, request=request, json={"error": {
                "message": "Image input unsupported", "type": "invalid_request_error",
            }})
        assert request.url.host == "vision.example"
        assert request.headers["authorization"] == "Bearer vision-key"
        return _completion(request, payload)

    _mock_http(monkeypatch, respond)
    route_info = {}
    result = await _call(async_mode, task="vision", messages=messages, route_info=route_info, provider="auto")
    assert result.choices[0].message.content == "image described"
    assert requests == [("openrouter.ai", "openai/gpt-4o", messages)] * _PRIMARY_ATTEMPTS[429] + [
        ("vision.example", "vision-ok", messages),
    ]
    assert (route_info["provider"], route_info["model"]) == ("custom", "vision-ok")


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
async def test_auto_vision_capacity_failure_keeps_distinct_main_model_net(monkeypatch, async_mode):
    """Auto vision can run a model other than the main one; its capacity failure still reaches the main model."""
    config = {
        "model": {"provider": "openrouter", "default": "openai/gpt-4o-mini", "supports_vision": True},
        "auxiliary": {"vision": {"provider": "auto", "model": "openai/gpt-4o"}},
    }
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-key")
    messages = _image_messages()
    requests = []

    def respond(request):
        payload = json.loads(request.content)
        requests.append((request.url.host, payload["model"], payload["messages"]))
        if payload["model"] == "openai/gpt-4o":
            return httpx.Response(429, request=request, json={"error": _PRIMARY_ERRORS[429][0]})
        return _completion(request, payload)

    _mock_http(monkeypatch, respond)
    route_info = {}
    result = await _call(async_mode, task="vision", messages=messages, route_info=route_info, provider="auto")
    assert result.choices[0].message.content == "image described"
    assert requests == [("openrouter.ai", "openai/gpt-4o", messages)] * _PRIMARY_ATTEMPTS[429] + [
        ("openrouter.ai", "openai/gpt-4o-mini", messages),
    ]
    assert (route_info["provider"], route_info["model"]) == ("openrouter", "openai/gpt-4o-mini")


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("main_fallback", [False, True], ids=["no-fallbacks", "failed-main-fallback"])
async def test_auto_vision_recovery_skips_text_discovery(monkeypatch, async_mode, main_fallback):
    """Discovery resolves text models (DeepInfra's text default): an image must never be sent there."""
    config: dict = {"auxiliary": {"vision": {"provider": "auto"}}}
    if main_fallback:
        config["fallback_providers"] = [{
            "provider": "custom", "model": "vision-ok", "base_url": "https://vision.example/v1",
            "api_key": "vision-key",
        }]
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-key")
    monkeypatch.setenv("DEEPINFRA_API_KEY", "deepinfra-key")
    hosts = []

    def respond(request):
        hosts.append(request.url.host)
        if request.url.host in {"openrouter.ai", "vision.example"}:
            return httpx.Response(429, request=request, json={"error": _PRIMARY_ERRORS[429][0]})
        return _completion(request, json.loads(request.content))

    _mock_http(monkeypatch, respond)
    with pytest.raises(openai.RateLimitError):
        await _call(async_mode, task="vision", messages=_image_messages(), provider="auto")
    assert set(hosts) == {"openrouter.ai"} | ({"vision.example"} if main_fallback else set())


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
async def test_auto_vision_prefers_configured_backup_before_throttled_main_model(monkeypatch, async_mode):
    """The main-model net must not quarantine a provider before its configured backup runs."""
    config = {
        "model": {"provider": "openrouter", "default": "openai/gpt-4o-mini", "supports_vision": True},
        "auxiliary": {"vision": {"provider": "auto", "model": "openai/gpt-4o"}},
        "fallback_providers": [{"provider": "openrouter", "model": "openai/gpt-4.1"}],
    }
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-key")
    messages = _image_messages()
    requests = []

    def respond(request):
        payload = json.loads(request.content)
        requests.append((payload["model"], payload["messages"]))
        if payload["model"] in {"openai/gpt-4o", "openai/gpt-4o-mini"}:
            return httpx.Response(429, request=request, json={"error": _PRIMARY_ERRORS[429][0]})
        return _completion(request, payload)

    _mock_http(monkeypatch, respond)
    route_info = {}
    result = await _call(async_mode, task="vision", messages=messages, provider="auto", route_info=route_info)
    assert result.choices[0].message.content == "image described"
    assert requests == [("openai/gpt-4o", messages)] * _PRIMARY_ATTEMPTS[429] + [
        ("openai/gpt-4.1", messages),
    ]
    assert (route_info["provider"], route_info["model"]) == ("openrouter", "openai/gpt-4.1")


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
async def test_auto_vision_exhausted_configured_backup_reaches_main_model_net(monkeypatch, async_mode):
    """After a configured backup is quarantined, the distinct main model remains a last resort."""
    config = {
        "model": {"provider": "openrouter", "default": "openai/gpt-4o-mini", "supports_vision": True},
        "auxiliary": {"vision": {"provider": "auto", "model": "openai/gpt-4o"}},
        "fallback_providers": [{
            "provider": "custom", "model": "backup-vision", "base_url": "https://backup.example/v1",
            "api_key": "backup-key",
        }],
    }
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-key")
    messages = _image_messages()
    requests = []

    def respond(request):
        payload = json.loads(request.content)
        requests.append((payload["model"], payload["messages"]))
        if payload["model"] == "openai/gpt-4o":
            return httpx.Response(429, request=request, json={"error": _PRIMARY_ERRORS[429][0]})
        if payload["model"] == "backup-vision":
            return httpx.Response(401, request=request, json={"error": _PRIMARY_ERRORS[401][0]})
        return _completion(request, payload)

    _mock_http(monkeypatch, respond)
    route_info = {}
    result = await _call(async_mode, task="vision", messages=messages, provider="auto", route_info=route_info)
    assert result.choices[0].message.content == "image described"
    assert requests == [("openai/gpt-4o", messages)] * _PRIMARY_ATTEMPTS[429] + [
        ("backup-vision", messages), ("openai/gpt-4o-mini", messages),
    ]
    assert (route_info["provider"], route_info["model"]) == ("openrouter", "openai/gpt-4o-mini")


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("capabilities", [["completion"], ["completion", "vision"], None],
                         ids=["text-only", "vision", "unknown"])
async def test_auto_vision_probes_ollama_candidate_endpoint(monkeypatch, async_mode, capabilities):
    """Use the candidate's authenticated capabilities; unknown models remain eligible."""
    from agent import model_metadata

    monkeypatch.setattr(model_metadata, "_endpoint_probe_path_cache", {})
    config = {
        "model": {"provider": "openrouter", "default": "openai/gpt-4o", "supports_vision": True},
        "auxiliary": {"vision": {"provider": "auto", "model": "openai/gpt-4o"}},
        "fallback_providers": [
            {"provider": "custom", "model": "local-slug", "base_url": "http://127.0.0.1:11438/v1",
             "api_key": "candidate-key"},
            {"provider": "custom", "model": "vision-ok", "base_url": "https://vision.example/v1",
             "api_key": "vision-key"},
        ],
    }
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-key")
    messages = _image_messages()
    requests, probes = [], []

    def respond(request):
        if request.url.host == "127.0.0.1" and not request.url.path.endswith("/chat/completions"):
            probes.append(request)
            assert request.headers["authorization"] == "Bearer candidate-key"
            if request.url.path == "/api/tags":
                return httpx.Response(200, request=request, json={"models": []})
            if request.url.path == "/api/show":
                assert json.loads(request.content) == {"name": "local-slug"}
                return httpx.Response(200, request=request, json={"capabilities": capabilities})
            return httpx.Response(404, request=request)
        payload = json.loads(request.content)
        requests.append((request.url.host, payload["model"], payload["messages"]))
        if request.url.host == "openrouter.ai":
            return httpx.Response(429, request=request, json={"error": _PRIMARY_ERRORS[429][0]})
        if request.url.host == "127.0.0.1" and capabilities == ["completion"]:
            return httpx.Response(400, request=request, json={"error": {
                "message": "Image input unsupported", "type": "invalid_request_error",
            }})
        return _completion(request, payload)

    _mock_http(monkeypatch, respond)
    route_info = {}
    result = await _call(async_mode, task="vision", messages=messages, provider="auto", route_info=route_info)
    assert result.choices[0].message.content == "image described"
    text_only = capabilities == ["completion"]
    target = ("vision.example", "vision-ok") if text_only else ("127.0.0.1", "local-slug")
    assert requests == [("openrouter.ai", "openai/gpt-4o", messages)] * _PRIMARY_ATTEMPTS[429] + [
        (*target, messages),
    ]
    assert any(request.url.path == "/api/show" for request in probes)
    assert (route_info["provider"], route_info["model"]) == ("custom", target[1])


def test_main_fallback_vision_candidate_ignores_active_model_capability(monkeypatch):
    """The active model's text-only override must not hide an eligible fallback candidate."""
    vision_entry = {
        "provider": "custom",
        "model": "vision-ok",
        "base_url": "https://vision.example/v1",
        "api_key": "vision-key",
    }
    config = {
        "model": {"provider": "openrouter", "default": "text-main", "supports_vision": False},
        "providers": {"custom": {"models": {"vision-ok": {"supports_vision": True}}}},
        "fallback_providers": [vision_entry],
    }
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    client = object()
    monkeypatch.setattr(aux, "_resolve_fallback_entry", lambda entry: (client, entry["model"]))
    monkeypatch.setattr(aux, "_is_provider_unhealthy", lambda *_args, **_kwargs: False)

    resolved, model, provider = aux._try_main_fallback_chain(
        "vision", failed_provider="openrouter", failed_model="text-main", reason="capacity"
    )

    assert (resolved, model, provider) == (client, "vision-ok", "custom")
