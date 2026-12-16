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
async def test_auto_vision_skips_text_only_main_fallback_and_uses_later_vision_model(monkeypatch, async_mode):
    """A text-only main-chain entry must not consume or abort an image fallback."""
    text_entry = {
        "provider": "custom", "model": "text-only", "base_url": "https://text.example/v1",
        "api_key": "text-key",
    }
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
        "providers": {"custom": {"models": {
            "text-only": {"supports_vision": False},
            "vision-ok": {"supports_vision": True},
        }}},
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
@pytest.mark.parametrize("main_mode,last_status", [
    ("distinct", 400), ("already-attempted", 400), ("already-attempted", 401),
])
async def test_main_capability_exhaustion_reaches_eligible_main_model_net(
    monkeypatch, async_mode, main_mode, last_status,
):
    """Image refusals exhaust the backups before trying an eligible, untried main deployment."""
    main_model = "openai/gpt-4o-mini"
    backups = [{"provider": "custom", "model": name, "base_url": f"https://{name}.example/v1",
                "api_key": "backup-key"} for name in ("first", "last")]
    if main_mode == "already-attempted":
        backups.insert(0, {"provider": "openrouter", "model": main_model})
    config = {
        "model": {"provider": "openrouter", "default": main_model, "supports_vision": True},
        "auxiliary": {"vision": {"provider": "auto", "model": "openai/gpt-4o"}},
        "fallback_providers": backups,
    }
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-key")
    messages = _image_messages()
    original = deepcopy(messages)
    requests, route_info = [], {}

    def respond(request):
        payload = json.loads(request.content)
        requests.append((payload["model"], payload["messages"], payload["temperature"]))
        if payload["model"] == "openai/gpt-4o":
            return httpx.Response(429, request=request, json={"error": _PRIMARY_ERRORS[429][0]})
        if payload["model"] == main_model and main_mode == "distinct":
            assert (route_info["provider"], route_info["model"]) == ("openrouter", main_model)
            return _completion(request, payload)
        if payload["model"] == "last" and last_status == 401:
            return httpx.Response(401, request=request, json={"error": _PRIMARY_ERRORS[401][0]})
        return httpx.Response(400, request=request, json={"error": {"message": "image input unsupported"}})

    _mock_http(monkeypatch, respond)
    kwargs = dict(task="vision", messages=messages, temperature=0.2, route_info=route_info)
    if main_mode == "distinct":
        result = await _call(async_mode, **kwargs)
        assert result.choices[0].message.content == "image described"
        assert route_info["fallback_label"] == "main-agent(openrouter)"
    else:
        error, match = ((openai.RateLimitError, "Rate limit exceeded") if last_status == 401 else
                        (openai.BadRequestError, "image input unsupported"))
        with pytest.raises(error, match=match):
            await _call(async_mode, **kwargs)
    models = ["openai/gpt-4o"] * 2 + [entry["model"] for entry in backups]
    if main_mode == "distinct":
        models.append(main_model)
    assert requests == [(model, original, 0.2) for model in models]
    assert messages == original


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
async def test_main_vision_transport_failure_does_not_reroute(monkeypatch, async_mode):
    backup = {"provider": "custom", "model": "backup", "base_url": "https://backup.example/v1",
              "api_key": "backup-key"}
    config = {
        "model": {"provider": "openrouter", "default": "openai/gpt-4o-mini", "supports_vision": True},
        "auxiliary": {"vision": {"provider": "auto", "model": "openai/gpt-4o"}},
        "fallback_providers": [backup],
    }
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-key")
    models = []

    def respond(request):
        payload = json.loads(request.content)
        models.append(payload["model"])
        if payload["model"] == "openai/gpt-4o":
            return httpx.Response(429, request=request, json={"error": _PRIMARY_ERRORS[429][0]})
        raise httpx.ConnectError("connection lost: is not a multimodal model", request=request)

    _mock_http(monkeypatch, respond)
    with pytest.raises(openai.APIConnectionError):
        await _call(async_mode, task="vision", messages=_image_messages())
    assert models == ["openai/gpt-4o"] * 2 + ["backup"]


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

@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("status,message", [
    (400, "image_url unsupported; text-only model"),
    (415, "image input not supported"),
    (422, "unknown variant `image_url`, expected `text`"),
    (400, "This model is not supported when using this route"),
    (400, "Model local-text is not a multimodal model"),
])
async def test_main_capability_continuation_preserves_request(monkeypatch, async_mode, status, message):
    primary = {"provider": "openrouter", "default": "openai/gpt-4o", "supports_vision": True}
    first = {"provider": "custom", "model": "unknown-a", "base_url": "https://first.example/v1",
             "api_key": "first-key", "api_mode": "chat_completions"}
    # A same-backend alias cannot cause a second physical request.
    alias = {**first, "provider": "custom:alias"}
    last = {**first, "model": "unknown-b", "base_url": "https://last.example/v1", "api_key": "last-key"}
    config = {"model": primary, "auxiliary": {"vision": {"provider": "auto", "model": primary["default"]}},
              "fallback_providers": [first, alias, first, last]}
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-key")
    messages = _image_messages()
    tools = [{"type": "function", "function": {"name": "annotate", "parameters": {"type": "object"}}}]
    reasoning = {"enabled": True, "effort": "low"}
    original = deepcopy((messages, tools, reasoning))
    requests, route_info = [], {}

    def respond(request):
        payload = json.loads(request.content)
        requests.append((request, payload, dict(route_info)))
        if request.url.host == "openrouter.ai":
            return httpx.Response(429, request=request, json={"error": _PRIMARY_ERRORS[429][0]})
        if request.url.host == "first.example":
            return httpx.Response(status, request=request, json={"error": {"message": message}})
        assert request.url.host == "last.example"
        return _completion(request, payload)

    _mock_http(monkeypatch, respond)
    result = await _call(async_mode, task="vision", messages=messages, tools=tools, reasoning_config=reasoning,
                         temperature=0.2, timeout=19, max_tokens=73, extra_body={"test_marker": "kept"},
                         route_info=route_info)
    assert result.choices[0].message.content == "image described"
    assert [r.url.host for r, _, _ in requests] == ["openrouter.ai"] * 2 + ["first.example", "last.example"]
    for request, payload, observed in requests:
        assert payload["messages"] == original[0]
        assert payload["tools"] == original[1]
        assert payload["temperature"] == 0.2
        assert payload["test_marker"] == "kept"
        assert request.extensions["timeout"]["read"] == 19
        assert request.url.path.endswith("/chat/completions")
        assert observed["model"] == payload["model"]
        if request.url.host != "openrouter.ai":
            assert payload["reasoning_effort"] == "low"
            assert request.headers["authorization"] == (
                "Bearer first-key" if request.url.host == "first.example" else "Bearer last-key")
    assert (messages, tools, reasoning) == original
    assert (route_info["provider"], route_info["model"]) == ("custom", "unknown-b")
    assert not aux._is_provider_unhealthy("custom", first["base_url"])


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("origin", ["main", "task"])
@pytest.mark.parametrize("status,message", [
    (403, "Account disabled"), (402, "Payment required"), (429, "Rate limit exceeded"),
    (404, "Model not found"), (400, "image input unsupported; quota exceeded"),
    (400, "image input unsupported; authentication required"),
    (400, "image input unsupported; invalid token"),
    (422, "image input unsupported; token expired"),
    (400, "images unsupported: invalid png image"),
    (400, "image input unsupported; insufficient credits"),
    (400, "Unrecognized validation failure"), (503, "Service unavailable"),
    (400, "is not a multimodal model; authentication required"),
    (400, "is not a multimodal model; quota exceeded"),
    (503, "is not a multimodal model"),
])
async def test_vision_candidate_noncapability_error_propagates(monkeypatch, async_mode, origin, status, message):
    first = {"provider": "custom", "model": "candidate", "base_url": "https://first.example/v1",
             "api_key": "candidate-key"}
    last = {**first, "base_url": "https://last.example/v1"}
    config = {"model": {"provider": "openrouter", "default": "openai/gpt-4o", "supports_vision": True},
              "auxiliary": {"vision": {"provider": "auto", "model": "openai/gpt-4o"}},
              "fallback_providers": [first, last]}
    if origin == "task":
        config["auxiliary"]["vision"]["fallback_chain"] = [first, last]
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-key")
    hosts = []

    def respond(request):
        hosts.append(request.url.host)
        if request.url.host == "openrouter.ai":
            return httpx.Response(429, request=request, json={"error": _PRIMARY_ERRORS[429][0]})
        if request.url.host == "first.example":
            return httpx.Response(status, request=request, json={"error": {"message": message}})
        return _completion(request, json.loads(request.content))

    _mock_http(monkeypatch, respond)
    with pytest.raises(openai.APIStatusError) as caught:
        await _call(async_mode, task="vision", messages=_image_messages())
    assert caught.value.status_code == status
    assert message in str(caught.value)
    assert hosts == ["openrouter.ai"] * 2 + ["first.example"]
    assert not aux._is_provider_unhealthy("custom", first["base_url"])


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
async def test_task_capability_failure_does_not_enter_main_walk(monkeypatch, async_mode):
    entry = {"provider": "custom", "model": "unknown", "base_url": "https://task.example/v1",
             "api_key": "candidate-key"}
    config = {"model": {"provider": "openrouter", "default": "openai/gpt-4o", "supports_vision": True},
              "auxiliary": {"vision": {"provider": "auto", "model": "openai/gpt-4o", "fallback_chain": [entry]}},
              "fallback_providers": [{**entry, "base_url": "https://main.example/v1"}]}
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-key")
    hosts = []

    def respond(request):
        hosts.append(request.url.host)
        if request.url.host == "openrouter.ai":
            return httpx.Response(429, request=request, json={"error": _PRIMARY_ERRORS[429][0]})
        return httpx.Response(400, request=request, json={"error": {"message": "image input unsupported"}})

    _mock_http(monkeypatch, respond)
    with pytest.raises(openai.BadRequestError, match="image input unsupported"):
        await _call(async_mode, task="vision", messages=_image_messages())
    assert hosts == ["openrouter.ai"] * 2 + ["task.example"]


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("retry_status,message", [
    (200, "ok"), (401, "Invalid API key"), (400, "image input unsupported"),
    (429, "Rate limit exceeded"), (400, "Unrecognized validation failure"),
])
async def test_main_candidate_finishes_credential_recovery_before_continuation(
    monkeypatch, async_mode, retry_status, message,
):
    """The native refresh owns its retry; the outer walk sees only its ultimate outcome."""
    first = {"provider": "openrouter", "model": "openai/gpt-4.1"}
    last = {"provider": "custom", "model": "last", "base_url": "https://last.example/v1",
            "api_key": "last-key"}
    config = {"model": {"provider": "openrouter", "default": "openai/gpt-4o", "supports_vision": True},
              "auxiliary": {"vision": {"provider": "auto", "model": "openai/gpt-4o"}},
              "fallback_providers": [first, last]}
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("OPENROUTER_API_KEY", "stale-key")
    requests, refreshes = [], []

    def refresh(provider, **kwargs):
        refreshes.append(provider)
        monkeypatch.setenv("OPENROUTER_API_KEY", "fresh-key")
        aux._evict_cached_clients(provider)
        return True

    monkeypatch.setattr(aux, "_refresh_provider_credentials", refresh)

    def respond(request):
        payload = json.loads(request.content)
        requests.append((payload["model"], request.headers["authorization"], payload["messages"]))
        if payload["model"] == "openai/gpt-4o":
            return httpx.Response(429, request=request, json={"error": _PRIMARY_ERRORS[429][0]})
        if payload["model"] == first["model"]:
            if request.headers["authorization"] == "Bearer stale-key":
                return httpx.Response(401, request=request, json={"error": _PRIMARY_ERRORS[401][0]})
            if retry_status != 200:
                return httpx.Response(retry_status, request=request, json={"error": {"message": message}})
        return _completion(request, payload)

    _mock_http(monkeypatch, respond)
    messages = _image_messages()
    continues = retry_status == 401 or message == "image input unsupported"
    if retry_status == 200 or continues:
        result = await _call(async_mode, task="vision", messages=messages)
        assert result.choices[0].message.content == "image described"
    else:
        with pytest.raises(openai.APIStatusError) as caught:
            await _call(async_mode, task="vision", messages=messages)
        assert caught.value.status_code == retry_status
        assert message in str(caught.value)
    assert refreshes == ["openrouter"]
    assert requests == [("openai/gpt-4o", "Bearer stale-key", messages)] * 2 + [
        (first["model"], "Bearer stale-key", messages), (first["model"], "Bearer fresh-key", messages),
    ] + ([("last", "Bearer last-key", messages)] if continues else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
async def test_task_credential_quarantine_then_main_capability_continuation(monkeypatch, async_mode):
    """A task-chain credential failure must not hide the next candidate's main-chain origin."""
    entry = {"provider": "custom", "model": "unknown", "base_url": "https://task.example/v1",
             "api_key": "candidate-key"}
    config = {"model": {"provider": "openrouter", "default": "openai/gpt-4o", "supports_vision": True},
              "auxiliary": {"vision": {"provider": "auto", "model": "openai/gpt-4o", "fallback_chain": [entry]}},
              "fallback_providers": [{**entry, "base_url": "https://first.example/v1"},
                                     {**entry, "base_url": "https://last.example/v1"}]}
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-key")
    hosts = []

    def respond(request):
        hosts.append(request.url.host)
        if request.url.host == "openrouter.ai":
            return httpx.Response(429, request=request, json={"error": _PRIMARY_ERRORS[429][0]})
        if request.url.host == "task.example":
            return httpx.Response(401, request=request, json={"error": _PRIMARY_ERRORS[401][0]})
        if request.url.host == "first.example":
            return httpx.Response(400, request=request, json={"error": {"message": "image input unsupported"}})
        return _completion(request, json.loads(request.content))

    _mock_http(monkeypatch, respond)
    result = await _call(async_mode, task="vision", messages=_image_messages())
    assert result.choices[0].message.content == "image described"
    assert hosts == ["openrouter.ai"] * 2 + ["task.example", "first.example", "last.example"]


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
async def test_main_model_net_keeps_distinct_wire_api(monkeypatch, async_mode):
    """A Chat Completions image refusal cannot suppress Messages on the same deployment."""
    relay = {"name": "relay", "base_url": "https://relay.example/v1", "api_key": "relay-key",
             "api_mode": "anthropic_messages"}
    config = {
        "model": {"provider": "relay", "default": "vision-model", "supports_vision": True},
        "custom_providers": [relay],
        "auxiliary": {"vision": {"provider": "auto", "model": "primary-vision",
                                   "api_mode": "chat_completions"}},
        "fallback_providers": [{"provider": "relay", "model": "vision-model",
                                "base_url": relay["base_url"], "api_key": relay["api_key"],
                                "api_mode": "chat_completions"}],
    }
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    messages = _image_messages()
    original = deepcopy(messages)
    requests, route_info = [], {}

    def respond(request):
        payload = json.loads(request.content)
        requests.append((request.url.host, request.url.path, payload["model"]))
        assert request.url.host == "relay.example"
        if payload["model"] == "primary-vision":
            return httpx.Response(429, request=request, json={"error": _PRIMARY_ERRORS[429][0]})
        assert payload["model"] == "vision-model"
        if request.url.path.endswith("/chat/completions"):
            assert request.headers["authorization"] == "Bearer relay-key"
            assert payload["messages"] == original
            return httpx.Response(400, request=request, json={"error": {"message": "image input unsupported"}})
        assert request.url.path == "/v1/messages"
        assert request.headers["x-api-key"] == "relay-key"
        assert payload["messages"][0]["content"][1] == {
            "type": "image", "source": {"type": "url", "url": original[0]["content"][1]["image_url"]["url"]},
        }
        events = [
            {"type": "message_start", "message": {
                "id": "messages-result", "type": "message", "role": "assistant", "model": payload["model"],
                "content": [], "usage": {"input_tokens": 1, "output_tokens": 0}, "stop_reason": None,
            }},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0,
             "delta": {"type": "text_delta", "text": "image described"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
            {"type": "message_stop"},
        ]
        return httpx.Response(200, request=request, headers={"content-type": "text/event-stream"},
                              text="".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events))

    _mock_http(monkeypatch, respond)
    result = await _call(async_mode, task="vision", messages=messages, route_info=route_info)
    assert result.choices[0].message.content == "image described"
    assert requests == [("relay.example", "/v1/chat/completions", "primary-vision")] * 2 + [
        ("relay.example", "/v1/chat/completions", "vision-model"),
        ("relay.example", "/v1/messages", "vision-model"),
    ]
    assert (route_info["provider"], route_info["model"]) == ("relay", "vision-model")
    assert messages == original
    assert not aux._is_provider_unhealthy("relay", relay["base_url"])


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
async def test_skipped_custom_alias_keeps_later_credential_namespace(monkeypatch, async_mode):
    """An unattempted custom alias cannot bridge two registered credential namespaces."""
    first = {"provider": "openai-api", "model": "gpt-4.1", "base_url": "https://relay.example/v1",
             "api_key": "first-key", "api_mode": "chat_completions"}
    alias = {**first, "provider": "custom", "api_key": "alias-key"}
    last = {**first, "provider": "xai", "api_key": "last-key"}
    config = {"model": {"provider": "openrouter", "default": "openai/gpt-4o", "supports_vision": True},
              "auxiliary": {"vision": {"provider": "auto", "model": "openai/gpt-4o"}},
              "fallback_providers": [first, alias, last]}
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-key")
    monkeypatch.setenv("OPENAI_API_KEY", "registry-key")
    requests, route_info = [], {}

    def respond(request):
        payload = json.loads(request.content)
        key = request.headers["authorization"]
        requests.append((request.url.host, key))
        if request.url.host == "openrouter.ai":
            return httpx.Response(429, request=request, json={"error": _PRIMARY_ERRORS[429][0]})
        assert request.url.host == "relay.example"
        if key == "Bearer first-key":
            return httpx.Response(400, request=request, json={"error": {"message": "image input unsupported"}})
        assert key == "Bearer last-key"
        return _completion(request, payload)

    _mock_http(monkeypatch, respond)
    result = await _call(async_mode, task="vision", messages=_image_messages(), route_info=route_info)
    assert result.choices[0].message.content == "image described"
    assert requests == [("openrouter.ai", "Bearer primary-key")] * 2 + [
        ("relay.example", "Bearer first-key"), ("relay.example", "Bearer last-key"),
    ]
    assert (route_info["provider"], route_info["model"]) == ("xai", "gpt-4.1")


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("distinct_axis", ["endpoint", "credential-namespace"])
async def test_main_capability_walk_keeps_distinct_backends(monkeypatch, async_mode, distinct_axis):
    """An omitted default endpoint is not a wildcard; registered credential namespaces remain distinct."""
    first = {"provider": "openai-api", "model": "gpt-4.1", "api_key": "first-key"}
    monkeypatch.setenv("OPENAI_API_KEY", "registry-key")
    if distinct_axis == "credential-namespace":
        first["base_url"] = "https://relay.example/v1"
    last = {**first, "base_url": "https://relay.example/v1", "api_key": "last-key"}
    if distinct_axis == "credential-namespace":
        last["provider"] = "xai"
    config = {"model": {"provider": "openrouter", "default": "openai/gpt-4o", "supports_vision": True},
              "auxiliary": {"vision": {"provider": "auto", "model": "openai/gpt-4o"}},
              "fallback_providers": [first, first, last]}
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-key")
    requests = []

    def respond(request):
        payload = json.loads(request.content)
        key = request.headers["authorization"]
        requests.append((request.url.host, key))
        if payload["model"] == "openai/gpt-4o":
            return httpx.Response(429, request=request, json={"error": _PRIMARY_ERRORS[429][0]})
        if key == "Bearer first-key":
            return httpx.Response(400, request=request, json={"error": {"message": "image input unsupported"}})
        assert key == "Bearer last-key"
        return _completion(request, payload)

    _mock_http(monkeypatch, respond)
    result = await _call(async_mode, task="vision", messages=_image_messages())
    assert result.choices[0].message.content == "image described"
    assert requests == [("openrouter.ai", "Bearer primary-key")] * 2 + [
        ("api.openai.com" if distinct_axis == "endpoint" else "relay.example", "Bearer first-key"),
        ("relay.example", "Bearer last-key"),
    ]
