"""Vision capability and fallback behavior through the real auxiliary route."""
import json
import threading
from contextvars import ContextVar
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
@pytest.mark.parametrize("session", [False, True], ids=["configured", "session"])
async def test_explicit_vision_fallback_keeps_zai_coding_plan(monkeypatch, async_mode, session):
    model = "glm-5.3-flash"
    main = {"provider": "zai", "default": model, "supports_vision": True, "api_mode": "anthropic_messages",
            "base_url": "https://api.z.ai/api/anthropic", "api_key": "main-key"}
    primary = {"provider": "custom", "model": "primary", "base_url": "https://primary.example/v1",
               "api_key": "primary-key"}
    config = {"model": main, "auxiliary": {"vision": primary}}
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    runtime = {"provider": "zai", "model": model, "api_mode": "anthropic_messages",
               "base_url": "https://open.bigmodel.cn/api/anthropic/v1", "api_key": "session-key"} if session else None
    sent, route = [], {}

    def respond(request):
        if request.url.host == "primary.example":
            return httpx.Response(402, request=request, json={"error": {"message": "Insufficient credits"}})
        payload = json.loads(request.content)
        sent.append((request.url.host, request.url.path, request.headers.get("authorization"), payload["model"]))
        if request.url.path.endswith("/messages"):
            pytest.fail(f"ZAI vision used Messages: {request.url.path}")
        assert payload["messages"] == _image_messages()
        return _completion(request, payload)

    _mock_http(monkeypatch, respond)
    result = await _call(async_mode, task="vision", messages=_image_messages(), main_runtime=runtime, route_info=route)
    assert result.choices[0].message.content == "image described"
    host, auth = ("open.bigmodel.cn", "Bearer session-key") if session else ("api.z.ai", "Bearer main-key")
    assert sent == [(host, "/api/coding/paas/v4/chat/completions", auth, model)]
    assert route["fallback_label"] == "main-agent(zai)"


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
@pytest.mark.parametrize("stale_task", [False, True], ids=["direct", "after-quarantine"])
async def test_auto_vision_main_fallback_keeps_a_second_account(monkeypatch, async_mode, stale_task):
    """The primary's credential still identifies it after re-walking a stale task entry."""
    route = {"provider": "openrouter", "model": "openai/gpt-4o"}
    task_chain = [{**route, "api_key": "stale-key"}] if stale_task else []
    config = {
        "model": {"provider": "openrouter", "default": route["model"], "supports_vision": True},
        "auxiliary": {"vision": {"provider": "auto", "model": route["model"], "fallback_chain": task_chain}},
        "fallback_providers": [{**route, "api_key": "primary-key"}, {**route, "api_key": "second-key"}],
    }
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-key")
    attempts = []

    def respond(request):
        payload = json.loads(request.content)
        attempts.append(request.headers["authorization"])
        assert request.url.host == "openrouter.ai"
        assert payload["model"] == route["model"]
        if attempts[-1] == "Bearer second-key":
            return _completion(request, payload)
        return httpx.Response(401, request=request, json={"error": _PRIMARY_ERRORS[401][0]})

    _mock_http(monkeypatch, respond)
    result = await _call(async_mode, task="vision", messages=_image_messages())
    assert result.choices[0].message.content == "image described"
    assert attempts == ["Bearer primary-key"] + (["Bearer stale-key"] if stale_task else []) + ["Bearer second-key"]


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
        "fallback_providers": [
            {"provider": "openrouter", "model": "gpt-4o"},  # same wire deployment as primary
            {"provider": "openrouter", "model": "openai/gpt-4.1"},
        ],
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
@pytest.mark.parametrize("binding", ["default", "configured", "session", "keyless", "keyless-session"])
async def test_auto_vision_exhausted_configured_backup_reaches_main_model_net(monkeypatch, async_mode, binding):
    """After a configured backup is quarantined, the distinct main model remains a last resort."""
    config = {
        "model": {"provider": "openrouter", "default": "openai/gpt-4o-mini", "supports_vision": True},
        "auxiliary": {"vision": {"provider": "auto", "model": "openai/gpt-4o"}},
        "fallback_providers": [{
            "provider": "custom", "model": "backup-vision", "base_url": "https://backup.example/v1",
            "api_key": "backup-key",
        }],
    }
    runtime = None
    if binding != "default":
        config["model"].update(base_url="https://region.example/v1", api_key="region-key")
    if binding == "keyless":
        del config["model"]["api_key"]
    if binding in ("session", "keyless-session"):
        runtime = {"provider": "openrouter", "model": "openai/gpt-4o-mini",
                   "base_url": "https://session.example/v1", "api_key": "session-key"}
        if binding == "keyless-session":
            del runtime["api_key"]
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-key")
    messages = _image_messages()
    requests, main_routes = [], []

    def respond(request):
        payload = json.loads(request.content)
        requests.append((payload["model"], payload["messages"]))
        if payload["model"] == "openai/gpt-4o":
            return httpx.Response(429, request=request, json={"error": _PRIMARY_ERRORS[429][0]})
        if payload["model"] == "backup-vision":
            return httpx.Response(401, request=request, json={"error": _PRIMARY_ERRORS[401][0]})
        main_routes.append((request.url.host, request.headers["authorization"]))
        return _completion(request, payload)

    _mock_http(monkeypatch, respond)
    route_info = {}
    if binding.startswith("keyless"):
        with pytest.raises(openai.RateLimitError):
            await _call(async_mode, task="vision", messages=messages, provider="auto", main_runtime=runtime)
        assert requests == [("openai/gpt-4o", messages)] * _PRIMARY_ATTEMPTS[429] + [("backup-vision", messages)]
        assert not main_routes
        return
    result = await _call(async_mode, task="vision", messages=messages, provider="auto", route_info=route_info,
                         main_runtime=runtime)
    assert result.choices[0].message.content == "image described"
    assert requests == [("openai/gpt-4o", messages)] * _PRIMARY_ATTEMPTS[429] + [
        ("backup-vision", messages), ("openai/gpt-4o-mini", messages),
    ]
    assert (route_info["provider"], route_info["model"]) == ("openrouter", "openai/gpt-4o-mini")
    expected = {"default": ("openrouter.ai", "Bearer primary-key"),
                "configured": ("region.example", "Bearer region-key"),
                "session": ("session.example", "Bearer session-key")}
    assert main_routes == [expected[binding]]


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
    requests, probes, probe_contexts = [], [], []
    caller = threading.get_ident()
    session = ContextVar("vision_session", default="unset")
    session.set("request")

    def respond(request):
        if request.url.host == "127.0.0.1" and not request.url.path.endswith("/chat/completions"):
            probes.append(request)
            probe_contexts.append((threading.get_ident() == caller, session.get()))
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
    assert set(probe_contexts) == {(not async_mode, "request")}
    assert (route_info["provider"], route_info["model"]) == ("custom", target[1])


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("cooldown", [False, True], ids=["fresh", "after-timeout"])
async def test_chat_vision_fallback_honors_query_deployments(monkeypatch, async_mode, cooldown, caplog):
    relay = {"provider": "custom", "model": "backup", "api_key": "relay-key", "api_mode": "chat_completions"}
    first = {**relay, "base_url": "https://relay.example/v1?deployment=first"}
    second = {**relay, "base_url": "https://relay.example/v1?deployment=second"}
    primary = {"provider": "custom", "model": "primary", "api_key": "primary-key",
               "base_url": "https://primary.example/v1", "fallback_chain": [first, second]}
    config = {"auxiliary": {"vision": primary}}
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    sent, route = [], {}

    def respond(request):
        if request.url.host == "primary.example":
            return httpx.Response(402, request=request, json={"error": {"message": "Insufficient credits"}})
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer relay-key"
        sent.append(request.url.params.get("deployment"))
        if cooldown and len(sent) == 1:
            raise httpx.ReadTimeout("timed out", request=request)
        return _completion(request, json.loads(request.content))

    _mock_http(monkeypatch, respond)
    caplog.set_level("INFO", logger=aux.__name__)
    if cooldown:
        # The SDK sends the same path with or without a slash before the query.
        client, model = aux._resolve_fallback_entry({**relay, "base_url": "https://relay.example/v1/?deployment=first"})
        assert aux._call_fallback_candidate_sync(
            client, model, "custom", task="vision", messages=_image_messages(),
            temperature=None, max_tokens=None, tools=None, effective_timeout=5,
            effective_extra_body={}, reasoning_config=None) is None
    result = await _call(async_mode, task="vision", messages=_image_messages(), route_info=route)
    assert result.choices[0].message.content == "image described"
    assert sent == (["first", "second"] if cooldown else ["first"])
    assert "deployment=" not in caplog.text + str(route)


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
async def test_responses_vision_recovery_distinguishes_query_deployments(monkeypatch, async_mode, caplog):
    relay = {"name": "relay", "base_url": "https://relay.example/v1?deployment=first",
             "api_key": "relay-key", "api_mode": "codex_responses"}
    entry = {"provider": "relay", "model": "vision-model", "api_mode": "codex_responses"}
    config = {
        "model": {"provider": "relay", "default": entry["model"], "supports_vision": True},
        "custom_providers": [relay],
        "auxiliary": {"vision": {**entry, "provider": "auto"}},
        "fallback_providers": [entry, {**entry, "base_url": "https://relay.example/v1?deployment=second"}],
    }
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    sent, route = [], {}

    def respond(request):
        assert request.url.path == "/v1/responses"
        sent.append(request.url.params.get("deployment"))
        if sent[-1] == "first":
            return httpx.Response(429, request=request, json={"error": _PRIMARY_ERRORS[429][0]})
        return httpx.Response(400, request=request, json={"error": {"message": "Invalid image"}})

    _mock_http(monkeypatch, respond)
    caplog.set_level("INFO", logger=aux.__name__)
    with pytest.raises(openai.APIStatusError) as caught:
        await _call(async_mode, task="vision", messages=_image_messages(), route_info=route)
    assert sent == ["first"] * _PRIMARY_ATTEMPTS[429] + ["second"]
    assert caught.value.status_code == 400
    assert "deployment=" not in caplog.text + str(route)


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("same_account", [False, True], ids=["funded", "same"])
async def test_vision_quota_resolves_unpinned_backup_on_primary_provider(monkeypatch, async_mode, same_account):
    entry = {"provider": "openrouter", "model": "openai/gpt-4o"}
    task = {**entry, "api_key": "empty-key", "fallback_chain": [
        entry, {"provider": "custom", "base_url": "https://last.example/v1", "model": "last", "api_key": "last-key"},
    ]}
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps({"auxiliary": {"vision": task}}))
    monkeypatch.setenv("OPENROUTER_API_KEY", "empty-key" if same_account else "funded-key")
    sent = []

    def respond(request):
        sent.append((request.url.host, request.headers.get("authorization") == "Bearer empty-key"))
        if request.headers.get("authorization") == "Bearer empty-key":
            return httpx.Response(402, request=request, json={"error": {"message": "Insufficient credits"}})
        return _completion(request, json.loads(request.content))

    _mock_http(monkeypatch, respond)
    result = await _call(async_mode, task="vision", provider="openrouter", model=entry["model"],
                         api_key="empty-key", base_url="https://openrouter.ai/api/v1", messages=_image_messages())
    assert result.choices[0].message.content == "image described"
    assert sent == [("openrouter.ai", True), ("last.example" if same_account else "openrouter.ai", False)]


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("same_account", [False, True], ids=["funded", "same"])
@pytest.mark.parametrize("main_chain", [False, True], ids=["task", "main"])
async def test_vision_quota_checks_resolved_default_account(monkeypatch, async_mode, same_account, main_chain):
    entry = {"provider": "openrouter", "model": "openai/gpt-4o"}
    task = {"provider": "custom", "model": "vision-model", "base_url": "https://primary.example/v1",
            "api_key": "primary-key", "fallback_chain": [
                {**entry, "api_key": "empty-key"}, entry,
                {"provider": "custom", "base_url": "https://last.example/v1", "model": "last", "api_key": "last-key"},
            ]}
    config = {"auxiliary": {"vision": task}}
    if main_chain:
        config = {"model": {"provider": "primary-relay", "default": task["model"], "supports_vision": True},
                  "custom_providers": [{"name": "primary-relay", "base_url": task["base_url"], "api_key": task["api_key"]}],
                  "auxiliary": {"vision": {"provider": "auto", "model": task["model"]}},
                  "fallback_providers": task["fallback_chain"]}
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("OPENROUTER_API_KEY", "empty-key" if same_account else "funded-key")
    sent = []

    def respond(request):
        sent.append(request.url.host)
        if request.url.host == "primary.example" or request.headers.get("authorization") == "Bearer empty-key":
            return httpx.Response(402, request=request, json={"error": {"message": "Insufficient credits"}})
        return _completion(request, json.loads(request.content))

    _mock_http(monkeypatch, respond)
    result = await _call(async_mode, task="vision", messages=_image_messages())
    assert result.choices[0].message.content == "image described"
    assert sent == ["primary.example", "openrouter.ai", "last.example" if same_account else "openrouter.ai"]


def test_media_gates_respect_unavailable_explicit_vision_provider(monkeypatch):
    from tools import vision_tools

    monkeypatch.delenv("DEEPINFRA_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "other-account")
    config = {"auxiliary": {"vision": {"provider": "deepinfra"}}}
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setattr(vision_tools, "_should_use_native_vision_fast_path", lambda: False)
    assert not vision_tools.check_video_requirements()
    assert not vision_tools.check_vision_requirements()
    monkeypatch.setattr(vision_tools, "_should_use_native_vision_fast_path", lambda: True)
    assert vision_tools.check_vision_requirements()


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("matched", [True, False], ids=["owned", "other-path"])
async def test_vision_main_net_uses_only_matching_named_credentials(monkeypatch, async_mode, matched):
    relay = {"name": "relay", "base_url": "https://relay.example/v1", "key_env": "RELAY_TEST_KEY"}
    config = {
        "model": {"provider": "relay", "default": "main-vision", "supports_vision": True,
                  "base_url": relay["base_url"] if matched else "https://relay.example/other"},
        "custom_providers": [relay],
        "auxiliary": {"vision": {"provider": "auto", "model": "primary-vision"}},
    }
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("RELAY_TEST_KEY", "named-key")
    calls = []

    def respond(request):
        payload = json.loads(request.content)
        calls.append((payload["model"], request.url.path, request.headers["authorization"]))
        if payload["model"] == "primary-vision":
            return httpx.Response(429, request=request, json={"error": _PRIMARY_ERRORS[429][0]})
        return _completion(request, payload)

    _mock_http(monkeypatch, respond)
    if matched:
        result = await _call(async_mode, task="vision", messages=_image_messages())
        assert result.choices[0].message.content == "image described"
    else:
        with pytest.raises(openai.RateLimitError):
            await _call(async_mode, task="vision", messages=_image_messages())
    models = ["primary-vision"] * _PRIMARY_ATTEMPTS[429] + (["main-vision"] if matched else [])
    assert calls == [(model, "/v1/chat/completions", "Bearer named-key") for model in models]


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("second_route", ["net", "chain"])
@pytest.mark.parametrize("backup_limit", [False, True], ids=["primary", "backup"])
async def test_main_model_net_keeps_distinct_wire_api(monkeypatch, async_mode, second_route, backup_limit):
    """A Chat Completions rate limit cannot suppress Messages on the same deployment."""
    relay = {"name": "relay", "base_url": "https://relay.example/v1", "api_key": "relay-key",
             "api_mode": "anthropic_messages"}
    primary = "primary-vision" if backup_limit else "vision-model"
    config = {
        "model": {"provider": "relay", "default": "vision-model", "supports_vision": True},
        "custom_providers": [relay],
        "auxiliary": {"vision": {"provider": "auto", "model": primary,
                                   "api_mode": "chat_completions"}},
        "fallback_providers": [{"provider": "relay", "model": "vision-model",
                                "base_url": relay["base_url"], "api_key": relay["api_key"],
                                "api_mode": "chat_completions"}],
    }
    if second_route == "chain":
        config["fallback_providers"].append({**config["fallback_providers"][0], "api_mode": "anthropic_messages"})
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    messages = _image_messages()
    original = deepcopy(messages)
    requests, route_info = [], {}

    def respond(request):
        payload = json.loads(request.content)
        requests.append((request.url.host, request.url.path, payload["model"]))
        assert request.url.host == "relay.example"
        assert payload["model"] in (primary, "vision-model")
        if request.url.path.endswith("/chat/completions"):
            assert request.headers["authorization"] == "Bearer relay-key"
            assert payload["messages"] == original
            return httpx.Response(429, request=request, json={"error": _PRIMARY_ERRORS[429][0]})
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
    expected = [("relay.example", "/v1/chat/completions", primary)] * _PRIMARY_ATTEMPTS[429]
    if backup_limit:
        expected.append(("relay.example", "/v1/chat/completions", "vision-model"))
    assert requests == expected + [("relay.example", "/v1/messages", "vision-model")]
    assert (route_info["provider"], route_info["model"]) == ("relay", "vision-model")
    assert route_info["fallback_label"] == ("relay" if second_route == "chain" else "main-agent(relay)")
    assert messages == original
    assert not aux._is_provider_unhealthy("relay", relay["base_url"])


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("from_config", [False, True], ids=["argument", "config"])
async def test_unavailable_vision_binding_never_selects_another_account(monkeypatch, async_mode, from_config):
    monkeypatch.delenv("DEEPINFRA_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "other-account")
    config = {"auxiliary": {"vision": {"provider": "deepinfra" if from_config else "auto"}}}
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    sent = []

    def respond(request):
        sent.append(request.url.host)
        return _completion(request, json.loads(request.content))

    _mock_http(monkeypatch, respond)
    with pytest.raises(aux.AuxiliaryClientUnavailable):
        await _call(async_mode, task="vision", messages=_image_messages(), model="pinned-model",
                    provider=None if from_config else "deepinfra")
    assert sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("status", [401, 429])
async def test_explicit_vision_quarantine_never_discovers_text_account(monkeypatch, async_mode, status):
    config = {"auxiliary": {"vision": {"provider": "openrouter", "fallback_chain": [{
        "provider": "custom", "model": "backup", "base_url": "https://task.example/v1", "api_key": "task-key",
    }]}}}
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-key")
    monkeypatch.setenv("DEEPINFRA_API_KEY", "unrelated-key")
    sent = []

    def respond(request):
        sent.append(request.url.host)
        if request.url.host not in {"openrouter.ai", "task.example"}:
            return _completion(request, json.loads(request.content))
        code = status if request.url.host == "openrouter.ai" else 401
        return httpx.Response(code, request=request, json={"error": _PRIMARY_ERRORS[code][0]})

    _mock_http(monkeypatch, respond)
    with pytest.raises(_PRIMARY_ERRORS[status][1]):
        await _call(async_mode, task="vision", messages=_image_messages(), model="openai/gpt-4o")
    assert sent == ["openrouter.ai"] * _PRIMARY_ATTEMPTS[status] + ["task.example"]


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
async def test_vision_recovery_diagnostics_are_request_local(monkeypatch, caplog, async_mode):
    config = {
        "model": {"provider": "openrouter", "default": "openai/gpt-4o", "supports_vision": True},
        "auxiliary": {"vision": {"provider": " AUTO ", "fallback_chain": [{
            "provider": "custom", "model": "stale", "base_url": "https://task.example/v1", "api_key": "task-key",
        }]}},
        "fallback_providers": [{"provider": "custom", "model": "backup", "base_url": "https://main.example/v1",
                                "api_key": "backup-key"}],
    }
    (aux.get_hermes_home() / "config.yaml").write_text(json.dumps(config))
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-key")
    caplog.set_level("INFO", logger=aux.__name__)
    route = {"caller": "keep"}
    sent = []

    def respond(request):
        sent.append(request.url.host)
        if request.url.host == "main.example":
            return _completion(request, json.loads(request.content))
        code = 401 if len(sent) <= 2 else 400
        return httpx.Response(code, request=request, json={"error": {
            "message": "Invalid API key: private-echo" if code == 401 else "Invalid input",
            "type": "authentication_error" if code == 401 else "invalid_request_error",
        }})

    _mock_http(monkeypatch, respond)
    await _call(async_mode, task="vision", messages=_image_messages(), route_info=route)
    assert sent == ["openrouter.ai", "task.example", "main.example"]
    assert route["model"] == "backup" and route["failed_model"] == "openai/gpt-4o"
    assert "auth error" in route["failure"]
    prior = dict(route)
    with pytest.raises(openai.BadRequestError):
        await _call(async_mode, task="vision", messages=_image_messages(), route_info=route)
    assert sent[3:] == ["openrouter.ai"]
    assert "private-echo" not in str(prior) + caplog.text
    assert route == {"caller": "keep", "provider": "openrouter", "model": "openai/gpt-4o"}


def test_vision_probe_exception_keeps_unknown_eligible_without_disclosing_details(monkeypatch, caplog):
    from agent import image_routing

    def unavailable(*args):
        raise RuntimeError("private-probe-detail")

    monkeypatch.setattr(image_routing, "_probe_models_dev", unavailable)
    assert aux._candidate_model_supports_vision("custom", "unknown")
    assert "private-probe-detail" not in caplog.text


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
