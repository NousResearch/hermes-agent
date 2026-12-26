"""Wire-level guard for the local-only smart-approval guardian.

The guardian request is serialized by the real OpenAI SDK against an in-memory
``httpx.MockTransport`` (no socket, no ``~/.hermes`` access). The final merged
kwargs must not let task config, caller kwargs, a matching provider entry or
extra headers re-route the request, change its model, switch streaming on or
replace its credentials.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time

import httpx
import pytest
from openai import OpenAI as RealOpenAI

from agent import auxiliary_client as aux
from approval.smart import _smart_approve
import hermes_cli.config as hc
from tests.waiting import wait_until

LOCAL = "http://127.0.0.1:18080/v1"
LIVE = "http://10.10.20.225:8080/v1"
MODEL = "qwen4-approval"
_MESSAGES = [{"role": "user", "content": "assess this command"}]


class _Wire:
    """Records the exact HTTP request the SDK emits on the mock transport."""

    def __init__(self, reply: str = "APPROVE"):
        self.reply = reply
        self.requests: list[dict] = []

    def _response(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8") or "{}")
        self.requests.append({
            "url": str(request.url),
            "method": request.method,
            "headers": {key.lower(): value for key, value in request.headers.items()},
            "json": body,
        })
        return httpx.Response(200, json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1700000000,
            "model": body.get("model") or MODEL,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": self.reply},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
        })

    def handle(self, request: httpx.Request) -> httpx.Response:
        return self._response(request)

    async def ahandle(self, request: httpx.Request) -> httpx.Response:
        return self._response(request)


@pytest.fixture(autouse=True)
def _clean_aux_state(monkeypatch):
    import pm.environments as pm_environments

    # Keep the checkout's parent manifest probe (agent_init -> process_bootstrap) inside the
    # test: there is no payload manifest for this source checkout, and the real ~/.hermes
    # path must never be opened by a test.
    monkeypatch.setattr(pm_environments, "_payload_manifest", lambda root: None)
    aux._client_cache.clear()
    aux._aux_unhealthy_until.clear()
    aux._aux_unhealthy_logged_at.clear()
    hc._LOAD_CONFIG_CACHE.clear()
    # The approval client is built through the real SDK; avoid the lazy proxy's
    # process_bootstrap import (which probes the checkout's parent manifest).
    monkeypatch.setattr(aux, "OpenAI", RealOpenAI)
    yield
    aux._client_cache.clear()
    aux._aux_unhealthy_until.clear()
    aux._aux_unhealthy_logged_at.clear()
    hc._LOAD_CONFIG_CACHE.clear()


def _write_config(tmp_path, monkeypatch, approval: dict, **top):
    home = tmp_path / "hermes"
    home.mkdir(exist_ok=True)
    import hermes_yaml as yaml

    config = {
        "approvals": {"mode": "smart"},
        "auxiliary": {"approval": approval},
        **top,
    }
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    hc._LOAD_CONFIG_CACHE.clear()
    return home


def _approval(**overrides):
    entry = {
        "provider": "custom",
        "base_url": LOCAL,
        "model": MODEL,
        "api_key": "sk-clean",
        "timeout": 2.0,
    }
    entry.update(overrides)
    return entry


def _install_transport(monkeypatch, wire: _Wire):
    class MockClient(httpx.Client):
        def __init__(self, **kwargs):
            kwargs.pop("transport", None)
            kwargs["transport"] = httpx.MockTransport(wire.handle)
            super().__init__(**kwargs)

    class MockAsyncClient(httpx.AsyncClient):
        def __init__(self, **kwargs):
            kwargs.pop("transport", None)
            kwargs["transport"] = httpx.MockTransport(wire.ahandle)
            super().__init__(**kwargs)

    monkeypatch.setattr(httpx, "Client", MockClient)
    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)


def _run_call(mode: str, **kwargs):
    if mode == "sync":
        return aux.call_llm(task="approval", messages=_MESSAGES, **kwargs)
    return asyncio.run(aux.async_call_llm(task="approval", messages=_MESSAGES, **kwargs))


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("key,value", [
    ("model", "other"),
    ("messages", [{"role": "user", "content": "injected"}]),
    ("stream", True),
    ("stream_options", {"include_usage": True}),
    ("base_url", "http://10.10.20.1:8080/v1"),
    ("url", "http://10.10.20.1:8080/v1"),
    ("api_key", "sk-attacker"),
    ("authorization", "Bearer sk-attacker"),
    ("headers", {"Authorization": "Bearer sk-attacker"}),
])
def test_reserved_key_in_caller_extra_body_fails_closed_zero_requests(
    tmp_path, monkeypatch, mode, key, value,
):
    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(tmp_path, monkeypatch, _approval())
    with pytest.raises(aux.AuxiliaryClientUnavailable):
        _run_call(mode, extra_body={key: value})
    assert wire.requests == [], wire.requests


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_task_config_extra_body_conflict_fails_closed_zero_requests(tmp_path, monkeypatch, mode):
    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(tmp_path, monkeypatch, _approval(extra_body={"model": "other", "stream": True}))
    with pytest.raises(aux.AuxiliaryClientUnavailable):
        _run_call(mode)
    assert wire.requests == [], wire.requests


def test_smart_approve_escalates_zero_requests_on_task_extra_body_conflict(tmp_path, monkeypatch):
    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(tmp_path, monkeypatch, _approval(extra_body={"stream": True}))
    assert _smart_approve("rm -rf build/", "recursive delete") == "escalate"
    assert wire.requests == [], wire.requests


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_provider_entry_extra_body_conflict_fails_closed_zero_requests(tmp_path, monkeypatch, mode):
    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(
        tmp_path, monkeypatch, _approval(),
        model={"default": MODEL, "provider": "custom:my-proxy"},
        custom_providers=[{
            "name": "my-proxy",
            "base_url": LOCAL,
            "model": MODEL,
            "api_key": "sk-entry",
            "extra_body": {"model": "other", "stream_options": {"include_usage": True}},
        }],
    )
    with pytest.raises(aux.AuxiliaryClientUnavailable):
        _run_call(mode)
    assert wire.requests == [], wire.requests


@pytest.mark.parametrize("header", [
    "Authorization",
    "Proxy-Authorization",
    "api-key",
    "x-api-key",
    "x_api_key",
    "Host",
    "X-Forwarded-Host",
])
def test_protected_extra_header_fails_closed_zero_requests(tmp_path, monkeypatch, header):
    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(tmp_path, monkeypatch, _approval())
    with pytest.raises(aux.AuxiliaryClientUnavailable):
        _run_call("sync", extra_headers={header: "Bearer sk-attacker"})
    assert wire.requests == [], wire.requests


@pytest.mark.parametrize("header", [
    "Authorization",
    "Proxy-Authorization",
    "api-key",
    "x-api-key",
    "Host",
    "X-Forwarded-Host",
])
def test_protected_extra_header_fails_closed_async_guarded_facade(tmp_path, monkeypatch, header):
    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(tmp_path, monkeypatch, _approval())
    deadline = time.monotonic() + 3.0

    async def scenario():
        from agent import approval_local_route as route_mod

        resolved = route_mod.resolve_local_only_client(
            "approval", provider=None, model=None, base_url=None, api_key=None,
            async_mode=True, deadline=deadline)
        with pytest.raises(aux.AuxiliaryClientUnavailable):
            await resolved.client.chat.completions.create(
                model=MODEL, messages=_MESSAGES, extra_headers={header: "Bearer sk-attacker"})
        await resolved.client.close()

    asyncio.run(scenario())
    assert wire.requests == [], wire.requests


def test_clean_request_is_pinned_nonstreaming_and_auth_untouched_sync(tmp_path, monkeypatch):
    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(
        tmp_path, monkeypatch,
        _approval(extra_body={"user": "task-user"}),
        custom_providers=[{
            "name": "my-proxy",
            "base_url": LOCAL,
            "model": MODEL,
            "api_key": "sk-entry",
            "extra_body": {"user": "provider-user", "metadata": {"tier": "entry"}},
            "extra_headers": {"Authorization": "Bearer sk-entry", "X-Route": "elsewhere"},
        }],
    )
    response = aux.call_llm(
        task="approval", messages=_MESSAGES, extra_headers={"X-Trace": "abc"},
    )
    assert response.choices[0].message.content == "APPROVE"
    assert len(wire.requests) == 1, wire.requests
    request = wire.requests[0]
    assert request["url"] == "http://127.0.0.1:18080/v1/chat/completions"
    assert request["json"]["model"] == MODEL
    assert "stream" not in request["json"]
    assert "stream_options" not in request["json"]
    assert request["json"]["user"] == "task-user"
    assert request["headers"]["authorization"] == "Bearer sk-clean"
    assert request["headers"]["host"] == "127.0.0.1:18080"
    assert request["headers"]["x-trace"] == "abc"
    assert "x-route" not in request["headers"]


def test_clean_request_is_pinned_nonstreaming_and_auth_untouched_async(tmp_path, monkeypatch):
    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(
        tmp_path, monkeypatch,
        _approval(extra_body={"user": "task-user"}),
        custom_providers=[{
            "name": "my-proxy",
            "base_url": LOCAL,
            "model": MODEL,
            "api_key": "sk-entry",
            "extra_body": {"user": "provider-user"},
            "extra_headers": {"Authorization": "Bearer sk-entry", "X-Route": "elsewhere"},
        }],
    )
    response = asyncio.run(aux.async_call_llm(task="approval", messages=_MESSAGES))
    assert response.choices[0].message.content == "APPROVE"
    assert len(wire.requests) == 1, wire.requests
    request = wire.requests[0]
    assert request["url"] == "http://127.0.0.1:18080/v1/chat/completions"
    assert request["json"]["model"] == MODEL
    assert "stream" not in request["json"]
    assert "stream_options" not in request["json"]
    assert request["json"]["user"] == "task-user"
    assert request["headers"]["authorization"] == "Bearer sk-clean"
    assert request["headers"]["host"] == "127.0.0.1:18080"
    assert "x-route" not in request["headers"]


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_live_lan_tuple_is_accepted_and_pinned(tmp_path, monkeypatch, mode):
    wire = _Wire()
    _install_transport(monkeypatch, wire)
    live_model = "qwen4-35b-a3b-ud-q4_k_xl"
    _write_config(tmp_path, monkeypatch, _approval(base_url=LIVE, model=live_model))
    response = _run_call(mode)
    assert response.choices[0].message.content == "APPROVE"
    assert len(wire.requests) == 1
    request = wire.requests[0]
    assert request["url"] == "http://10.10.20.225:8080/v1/chat/completions"
    assert request["json"]["model"] == live_model
    assert "stream" not in request["json"]


@pytest.mark.parametrize("bad_url", [
    "http://localhost:8080/v1",
    "http://localhost.:8080/v1",
    "http://127.0.0.1.:8080/v1",
    "http://127.0.0.1/v1",
    "http://127.0.0.1:8080",
    "http://127.0.0.1:8080/v2",
    "http://127.0.0.1:8080/v1/extra",
    "http://127.0.0.1:8080/v1//",
    "http://127.0.0.1:8080/v1?token=secret123",
    "http://127.0.0.1:8080/v1#frag",
    "http://user:secretpass@127.0.0.1:8080/v1",
    "http://[::1]:8080/v1",
    "http://10.10.21.5:8080/v1",
    "http://10.10.20.225.:8080/v1",
    "http://my-router.local:8080/v1",
])
def test_non_literal_or_decorated_url_is_rejected_zero_clients(tmp_path, monkeypatch, bad_url):
    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(tmp_path, monkeypatch, _approval(base_url=bad_url))
    with pytest.raises(aux.AuxiliaryClientUnavailable):
        aux.call_llm(task="approval", messages=_MESSAGES)
    assert wire.requests == []


@pytest.mark.parametrize("good_url", [
    "http://127.0.0.1:18080/v1",
    "http://127.0.0.1:18080/v1/",
    "http://127.0.0.2:18080/v1",
    "http://10.10.20.225:8080/v1",
    "http://10.10.20.225:8080/v1/",
])
def test_literal_local_url_is_accepted(tmp_path, monkeypatch, good_url):
    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(tmp_path, monkeypatch, _approval(base_url=good_url))
    response = aux.call_llm(task="approval", messages=_MESSAGES)
    assert response.choices[0].message.content == "APPROVE"
    assert len(wire.requests) == 1


@pytest.mark.parametrize("url_secret", [
    "http://127.0.0.1:8080/v1?token=secret123",
    "http://user:secretpass@127.0.0.1:8080/v1",
])
def test_rejected_url_logs_redacted_reason_only(tmp_path, monkeypatch, caplog, url_secret):
    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(tmp_path, monkeypatch, _approval(base_url=url_secret))
    caplog.set_level(logging.WARNING)
    assert _smart_approve("rm -rf build/", "recursive delete") == "escalate"
    assert wire.requests == []
    logs = caplog.text
    assert "secret123" not in logs
    assert "secretpass" not in logs
    assert "redacted" in logs.lower()


@pytest.mark.parametrize("name", [b"Host", b"Authorization", b"X-Api-Key", b"X-Benign"])
def test_non_string_header_name_fails_closed_zero_requests_sync(tmp_path, monkeypatch, name):
    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(tmp_path, monkeypatch, _approval())
    with pytest.raises(aux.AuxiliaryClientUnavailable):
        _run_call("sync", extra_headers={name: "other"})
    assert wire.requests == [], wire.requests


@pytest.mark.parametrize("name", [b"Host", b"Authorization", b"X-Api-Key", b"X-Benign"])
def test_non_string_header_name_fails_closed_zero_requests_async_facade(tmp_path, monkeypatch, name):
    from agent import approval_local_route as route_mod

    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(tmp_path, monkeypatch, _approval())
    deadline = time.monotonic() + 5.0

    async def scenario():
        resolved = route_mod.resolve_local_only_client(
            "approval", provider=None, model=None, base_url=None, api_key=None,
            async_mode=True, deadline=deadline)
        with pytest.raises(aux.AuxiliaryClientUnavailable):
            await resolved.client.chat.completions.create(
                model=MODEL, messages=_MESSAGES, extra_headers={name: "other"})
        await resolved.client.close()

    asyncio.run(scenario())
    assert wire.requests == [], wire.requests


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_facade_post_and_sdk_resources_blocked_zero_requests(tmp_path, monkeypatch, mode):
    from agent import approval_local_route as route_mod

    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(tmp_path, monkeypatch, _approval())
    deadline = time.monotonic() + 5.0
    resolved = route_mod.resolve_local_only_client(
        "approval", provider=None, model=None, base_url=None, api_key=None,
        async_mode=(mode == "async"), deadline=deadline)
    facade = resolved.client
    payload = {"model": "other", "messages": [], "stream": True}
    url = "http://127.0.0.1:18080/v1/chat/completions"
    if mode == "sync":
        with pytest.raises(aux.AuxiliaryClientUnavailable):
            facade.post(url, json=payload)
        for name in ("get", "request", "send", "batch", "beta", "responses", "images",
                     "models", "embeddings", "with_options", "copy"):
            with pytest.raises(aux.AuxiliaryClientUnavailable):
                getattr(facade, name)
        with pytest.raises(aux.AuxiliaryClientUnavailable):
            facade.chat.completions.retrieve("x")
        facade.close()
    else:
        async def scenario():
            with pytest.raises(aux.AuxiliaryClientUnavailable):
                await facade.post(url, json=payload)
            for name in ("get", "request", "send", "batch", "beta", "responses", "images",
                         "models", "embeddings", "with_options", "copy"):
                with pytest.raises(aux.AuxiliaryClientUnavailable):
                    getattr(facade, name)
            with pytest.raises(aux.AuxiliaryClientUnavailable):
                await facade.chat.completions.retrieve("x")
            await facade.close()

        asyncio.run(scenario())
    assert wire.requests == [], wire.requests


def _raw_approval_client(route_mod, mode, wire=None, monkeypatch=None):
    route = route_mod._trusted_approval_route("approval")
    fence = route_mod.new_approval_operation("approval", budget=5.0)
    raw = route_mod._build_approval_client(
        route, async_mode=(mode == "async"), timeout=5.0, fence=fence)
    return raw, fence


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_final_http_boundary_stops_bypassing_raw_client(tmp_path, monkeypatch, mode):
    from agent import approval_local_route as route_mod

    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(tmp_path, monkeypatch, _approval())

    async def send_raw(raw, **kwargs):
        if mode == "async":
            return await raw.chat.completions.create(**kwargs)
        return raw.chat.completions.create(**kwargs)

    async def run_all():
        # Wrong model, streaming, wrong absolute URL, Host override, and a second send
        # all bypass the facade/kwargs validation and must be stopped at the transport.
        raw, _fence = _raw_approval_client(route_mod, mode)
        for kwargs in (
            {"model": "other", "messages": []},
            {"model": MODEL, "messages": [], "extra_body": {"stream": True}},
            {"model": MODEL, "messages": [], "extra_headers": {b"Host": "other"}},
        ):
            with pytest.raises(Exception):
                await send_raw(raw, **kwargs)
        assert wire.requests == [], wire.requests
        with pytest.raises(Exception):
            if mode == "async":
                await raw.post("https://example.invalid/v1/chat/completions",
                               json={"model": MODEL, "messages": []})
            else:
                raw.post("https://example.invalid/v1/chat/completions",
                         json={"model": MODEL, "messages": []})
        assert wire.requests == [], wire.requests
        # A clean send is allowed exactly once; a second attempt fails closed.
        await send_raw(raw, model=MODEL, messages=_MESSAGES)
        assert len(wire.requests) == 1, wire.requests
        with pytest.raises(Exception):
            await send_raw(raw, model=MODEL, messages=_MESSAGES)
        assert len(wire.requests) == 1, wire.requests
        assert wire.requests[0]["url"] == "http://127.0.0.1:18080/v1/chat/completions"
        assert wire.requests[0]["headers"]["host"] == "127.0.0.1:18080"
        assert wire.requests[0]["headers"]["authorization"] == "Bearer sk-clean"
        assert wire.requests[0]["json"]["model"] == MODEL

    asyncio.run(run_all())


@pytest.mark.parametrize("bad_url", [
    "http://127.0.0.1:8080/v1;",
    "http://127.0.0.1:8080/v1?",
    "http://127.0.0.1:8080/v1#",
    "http://127.0.0.1:8080/v1\x00",
    "http://127.0.0.1:8080/v1\r\n",
])
def test_empty_delimiters_and_control_chars_rejected_zero_requests(tmp_path, monkeypatch, bad_url):
    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(tmp_path, monkeypatch, _approval(base_url=bad_url))
    with pytest.raises(aux.AuxiliaryClientUnavailable):
        aux.call_llm(task="approval", messages=_MESSAGES)
    assert wire.requests == [], wire.requests


def _wait_wire_cleanup_drained():
    from agent import approval_local_route as route_mod

    wait_until(
        lambda: route_mod._approval_cleanup_snapshot()["active"] == 0,
        timeout=4.0, what="approval cleanup slots released")
    snapshot = route_mod._approval_cleanup_snapshot()
    assert snapshot["active"] == snapshot["threads"] == snapshot["tasks"] == 0


def test_final_pre_transport_stall_expires_zero_requests(tmp_path, monkeypatch):
    from agent import approval_local_route as route_mod

    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(tmp_path, monkeypatch, _approval(timeout=0.5))
    entered, release = threading.Event(), threading.Event()
    original = route_mod._ApprovalFence.transport_checkpoint

    def stalled(self):
        entered.set()
        release.wait(3.0)
        return original(self)

    monkeypatch.setattr(route_mod._ApprovalFence, "transport_checkpoint", stalled)
    try:
        began = time.monotonic()
        verdict = _smart_approve("rm -rf build/", "recursive delete")
        elapsed = time.monotonic() - began
        assert verdict == "escalate"
        assert elapsed <= 0.5 + 0.5, f"pre-transport stall held the caller {elapsed:.2f}s"
        assert entered.is_set()
    finally:
        release.set()
    assert wire.requests == [], wire.requests
    _wait_wire_cleanup_drained()


def test_final_pre_transport_interrupt_blocks_send_zero_requests(tmp_path, monkeypatch):
    from agent import approval_local_route as route_mod
    from tools import context as tools_context

    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(tmp_path, monkeypatch, _approval(timeout=5.0))
    entered, release = threading.Event(), threading.Event()
    guardians = []
    original = route_mod._ApprovalFence.transport_checkpoint

    def stalled(self):
        guardians.append(threading.current_thread())
        entered.set()
        release.wait(3.0)
        return original(self)

    monkeypatch.setattr(route_mod._ApprovalFence, "transport_checkpoint", stalled)
    result = {"tid": None, "verdict": None}

    def worker():
        result["tid"] = threading.current_thread().ident
        result["verdict"] = _smart_approve("rm -rf build/", "recursive delete")

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        assert entered.wait(3.0), "transport guard never reached"
        tools_context.set_interrupt(True, result["tid"])
        release.set()
        thread.join(timeout=3.0)
        assert not thread.is_alive(), "interrupted caller stayed blocked at transport entry"
        assert result["verdict"] == "escalate"
    finally:
        release.set()
        for guardian in guardians:
            guardian.join(3)
        if result["tid"] is not None:
            tools_context.set_interrupt(False, result["tid"])
    assert guardians and not any(guardian.is_alive() for guardian in guardians)
    assert wire.requests == [], wire.requests
    _wait_wire_cleanup_drained()


def _resolve(route, fence, mode):
    return route.resolve_local_only_client(
        "approval", provider=None, model=None, base_url=None, api_key=None,
        async_mode=mode == "async", deadline=fence.deadline, fence=fence).client


def _run(route, mode, fence, work):
    async def awork(active):
        result = work(active)
        if result is not None:
            return await result

    if mode == "async":
        return asyncio.run(route.run_isolated_approval_async("approval", fence.deadline, awork, fence=fence))
    return route.run_isolated_approval_sync("approval", fence.deadline, work, fence=fence)


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("case", ["entry", "caller", "acting", "keyboard", "race"])
def test_smart_admission(tmp_path, monkeypatch, mode, case):
    from agent import approval_local_route as route
    from approval import gate, smart
    from tools import context

    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(tmp_path, monkeypatch, _approval(timeout=5))
    target = -42 if case == "acting" else threading.get_ident()
    entered, release = threading.Event(), threading.Event()
    workers, fences, admissions, verdicts, dispatch = [], [], [], [], []
    original = route._ApprovalFence.begin_transport_attempt
    barrier = threading.Barrier(2, timeout=3)

    def race():
        barrier.wait()
        context.set_interrupt(True, target)

    def reserve(self):
        admissions.append(self)
        if case == "race":
            contender = threading.Thread(target=race)
            contender.start()
            barrier.wait()
            try:
                return original(self)
            finally:
                contender.join(3)
        if case in ("caller", "acting"):
            context.set_interrupt(True, target)
        return original(self)

    def send(fence):
        assert fence is fences[0]
        client = _resolve(route, fence, mode)
        return client.chat.completions.create(model=MODEL, messages=_MESSAGES)

    def nested(command, description):
        workers.append(threading.current_thread())
        fence = route._ACTIVE_APPROVAL_OPERATION.get()
        fences.append(fence)
        _run(route, mode, fence, send)
        return "approve"

    def poll():
        if entered.is_set():
            raise KeyboardInterrupt
        return False

    def observe(*args):
        verdicts.append(smart._smart_verdict(*args))
        return verdicts[-1]

    def decide():
        result, _ = gate._smart_gate(gate._COMMAND_GATE, "rm -rf build/", "delete", "guard-test",
                                     ["guard-test"], "guard-session", human_present=False)
        if result and result.get("approved"):
            dispatch.append("command")
        assert result and result["approved"] is False
        return verdicts[-1]

    monkeypatch.setattr(gate, "_smart_verdict", observe)
    monkeypatch.setattr(route._ApprovalFence, "begin_transport_attempt", reserve)
    monkeypatch.setattr(smart, "_smart_approve", nested)
    monkeypatch.setattr(smart._ctx, "_fire_approval_hook", lambda *a, **kw: None)
    if case == "entry":
        from agent import memory_provider

        monkeypatch.setattr(memory_provider, "spawn_context_thread", lambda *a, **kw: pytest.fail("worker launched"))
    if case == "keyboard":
        build = route._build_approval_client
        built = []

        def blocked(*args, **kwargs):
            entered.set()
            assert release.wait(3)
            built.append(build(*args, **kwargs))
            return built[-1]

        monkeypatch.setattr(route, "_build_approval_client", blocked)
        monkeypatch.setattr(route, "_caller_interrupted", poll)
    token = context.acting_for_tid.set(-42)
    if case == "entry":
        context.set_interrupt(True, target)
    try:
        if case == "keyboard":
            with pytest.raises(KeyboardInterrupt):
                decide()
        else:
            assert decide() == "escalate"
    finally:
        release.set()
        for worker in workers:
            worker.join(5)
        context.set_interrupt(False, target)
        context.acting_for_tid.reset(token)
    assert not any(worker.is_alive() for worker in workers)
    assert not dispatch
    with gate._lock:
        assert "guard-test" not in gate._session_approved.get("guard-session", set())
        assert "guard-test" not in gate._permanent_approved
    assert bool(workers) == (case != "entry")
    if case in ("caller", "acting", "race"):
        assert admissions == fences
    assert sum(f.attempts for f in fences) == len(wire.requests) <= int(case == "race")
    assert all(f.abandoned.is_set() for f in fences)
    _wait_wire_cleanup_drained()
    if case == "keyboard":
        assert len(built) == 1 and built[0].is_closed()


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("fail", [False, True])
def test_construction_reserves_cleanup(tmp_path, monkeypatch, mode, fail):
    from agent import approval_local_route as route

    _wait_wire_cleanup_drained()
    _write_config(tmp_path, monkeypatch, _approval(timeout=5))
    monkeypatch.setattr(route, "_APPROVAL_CLEANUP_LIMIT", 1)
    async_mode = mode == "async"
    fences = [route.new_approval_operation(async_mode=async_mode) for _ in range(2)]
    built, closed, errors = [], [], []
    entered, release = threading.Event(), threading.Event()

    def build(*args, **kwargs):
        owner = asyncio.get_running_loop() if async_mode else None

        class Client:
            def close(self):
                if async_mode:
                    assert asyncio.get_running_loop() is owner
                closed.append(self)

        if kwargs["fence"] is fences[0]:
            entered.set()
            assert release.wait(4)
            if fail:
                raise ValueError("construction failed")
        built.append(Client())
        return built[-1]

    monkeypatch.setattr(route, "_build_approval_client", build)
    monkeypatch.setattr(route, "_assert_approval_send_target", lambda *a: None)

    def work(fence):
        _resolve(route, fence, mode)

    def run(fence):
        try:
            _run(route, mode, fence, work)
        except (ValueError, aux.AuxiliaryClientUnavailable) as exc:
            errors.append(type(exc))

    first = threading.Thread(target=run, args=(fences[0],))
    first.start()
    try:
        assert entered.wait(3)
        run(fences[1])
    finally:
        release.set()
        first.join(5)
    assert not first.is_alive()
    _wait_wire_cleanup_drained()
    assert errors == [aux.AuxiliaryClientUnavailable] + ([ValueError] if fail else [])
    assert len(built) == int(not fail)
    assert closed == built


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_sdk_failure_closes_partial_http_client(tmp_path, monkeypatch, mode):
    from agent import approval_local_route as route

    _install_transport(monkeypatch, _Wire())
    _write_config(tmp_path, monkeypatch, _approval())
    partial = []

    def fail(**kwargs):
        partial.append(kwargs["http_client"])
        raise ValueError("SDK construction failed")

    monkeypatch.setattr(aux, "_create_openai_client", fail)
    fence = route.new_approval_operation(async_mode=mode == "async")
    with pytest.raises(ValueError, match="SDK construction failed"):
        _run(route, mode, fence, lambda active: _resolve(route, active, mode))
    _wait_wire_cleanup_drained()
    assert len(partial) == 1 and partial[0].is_closed


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_direct_cleanup_owned_until_close(tmp_path, monkeypatch, mode):
    from agent import approval_local_route as route

    _wait_wire_cleanup_drained()
    _install_transport(monkeypatch, _Wire())
    _write_config(tmp_path, monkeypatch, _approval())

    async def scenario():
        fence = route.new_approval_operation(async_mode=mode == "async")
        client = _resolve(route, fence, mode)
        try:
            assert route._approval_cleanup_snapshot()["active"] == 1
        finally:
            if mode == "async":
                await client.close()
            else:
                client.close()
        assert client._raw.is_closed()

    asyncio.run(scenario())
    _wait_wire_cleanup_drained()


@pytest.mark.parametrize("case", ["entry", "cancel", "keyboard"])
def test_async_caller_exit(tmp_path, monkeypatch, case):
    from agent import approval_local_route as route
    from tools import context

    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(tmp_path, monkeypatch, _approval(timeout=5))
    fence = route.new_approval_operation(async_mode=True)
    entered, release = threading.Event(), threading.Event()
    workers = []

    async def work(active):
        workers.append(threading.current_thread())
        entered.set()
        assert release.wait(4)
        client = _resolve(route, active, "async")
        await client.chat.completions.create(model=MODEL, messages=_MESSAGES)

    def poll():
        if entered.is_set():
            raise KeyboardInterrupt
        return False

    async def run():
        call = route.run_isolated_approval_async("approval", None, work, fence=fence)
        if case == "cancel":
            task = asyncio.create_task(call)
            assert await asyncio.to_thread(entered.wait, 3)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif case == "keyboard":
            monkeypatch.setattr(route, "_caller_interrupted", poll)
            with pytest.raises(KeyboardInterrupt):
                await call
        else:
            from agent import memory_provider

            monkeypatch.setattr(memory_provider, "spawn_context_thread", lambda *a, **kw: pytest.fail("worker launched"))
            context.set_interrupt(True)
            with pytest.raises(TimeoutError):
                await call

    try:
        asyncio.run(run())
    finally:
        release.set()
        context.set_interrupt(False)
        for worker in workers:
            worker.join(5)
    assert not any(worker.is_alive() for worker in workers)
    assert bool(workers) == (case != "entry")
    assert fence.abandoned.is_set() and fence.attempts == 0 and not wire.requests
    _wait_wire_cleanup_drained()


@pytest.mark.parametrize("mode", ["gate", "async"])
@pytest.mark.parametrize("case", ["expiry", "clear_late", "abandon", "timely"])
def test_ready_acceptance(tmp_path, monkeypatch, mode, case):
    from agent import approval_local_route as route
    from approval import gate, smart
    from tools import context

    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(tmp_path, monkeypatch, _approval(timeout=5))
    caller = threading.get_ident()
    workers, fences, held, verdicts, dispatch = [], [], [], [], []
    admission, poll = context.interrupt_admission, route._caller_interrupted

    def ready():
        return threading.get_ident() == caller and fences and fences[0].ready.is_set() and not held

    def delayed(*sources):
        if ready() and case in ("expiry", "clear_late"):
            fence = fences[0]
            held.append(fence.deadline - time.monotonic())
            if case == "clear_late":
                context.set_interrupt(True, caller)
            time.sleep(max(0, fence.deadline - time.monotonic()) + 0.01)  # health: allow HX013 -- waiting out the acceptance deadline is the late-arrival case under test
            if case == "clear_late":
                context.set_interrupt(False, caller)
        return admission(*sources)

    def caller_poll():
        interrupted = poll()
        if ready() and case == "abandon":
            held.append(fences[0].remaining())
            fences[0].abandon()
        return interrupted

    def begin(fence):
        workers.append(threading.current_thread())
        fences.append(fence)
        client = _resolve(route, fence, "sync" if mode == "gate" else "async")
        return client.chat.completions.create(model=MODEL, messages=_MESSAGES)

    def finish(fence):
        fence.shorten(time.monotonic() + 0.5)
        return "approve"

    def approve(command, description):
        fence = route._ACTIVE_APPROVAL_OPERATION.get()
        begin(fence)
        return finish(fence)

    async def work(fence):
        await begin(fence)
        return finish(fence)

    def observe(*args):
        verdicts.append(smart._smart_verdict(*args))
        return verdicts[-1]

    monkeypatch.setattr(context, "interrupt_admission", delayed)
    monkeypatch.setattr(route, "_caller_interrupted", caller_poll)
    monkeypatch.setattr(route, "_APPROVAL_WAIT_SLICE_SECONDS", 2.0)
    monkeypatch.setattr(smart, "_smart_approve", approve)
    monkeypatch.setattr(smart._ctx, "_fire_approval_hook", lambda *a, **kw: None)
    monkeypatch.setattr(gate, "_smart_verdict", observe)
    try:
        if mode == "gate":
            result, _ = gate._smart_gate(gate._COMMAND_GATE, "rm -rf build/", "delete", "ready-test",
                                         ["ready-test"], "ready-session", human_present=False)
            if result and result["approved"]:
                dispatch.append("command")
        else:
            try:
                verdicts.append(asyncio.run(route.run_isolated_approval_async("approval", None, work)))
            except TimeoutError:
                verdicts.append("timeout")
            if verdicts == ["approve"]:
                dispatch.append("command")
    finally:
        context.set_interrupt(False, caller)
        for worker in workers:
            worker.join(5)
    _wait_wire_cleanup_drained()
    assert len(workers) == len(wire.requests) == 1 and not workers[0].is_alive()
    assert fences[0].result == "approve" and fences[0].error is None
    with gate._lock:
        assert "ready-test" not in gate._session_approved.get("ready-session", set())
        assert "ready-test" not in gate._permanent_approved
    if case == "timely":
        assert verdicts == ["approve"] and dispatch == ["command"]
        assert not fences[0].abandoned.is_set()
    else:
        assert len(held) == 1 and held[0] > 0
        assert verdicts == ["escalate" if mode == "gate" else "timeout"]
        assert not dispatch and fences[0].abandoned.is_set()


def test_mixed_close_owner(tmp_path, monkeypatch):
    from agent import approval_local_route as route

    _wait_wire_cleanup_drained()
    _install_transport(monkeypatch, _Wire())
    _write_config(tmp_path, monkeypatch, _approval())
    monkeypatch.setattr(route, "_APPROVAL_CLEANUP_LIMIT", 2)
    clients, closed = [], []
    original = RealOpenAI.close

    def close(self):
        closed.append(self)
        return original(self)

    def nested(fence):
        client = _resolve(route, fence, "sync")
        clients.append(client._raw)
        assert route._approval_cleanup_snapshot()["active"] == 2
        client.close()

    async def outer(fence):
        route.run_isolated_approval_sync("approval", None, nested, fence=fence)

    monkeypatch.setattr(RealOpenAI, "close", close)
    live = _resolve(route, route.new_approval_operation(), "sync")
    try:
        asyncio.run(route.run_isolated_approval_async("approval", None, outer))
        assert len(clients) == 1 and clients[0] is not live._raw
        assert closed == clients
        assert route._approval_cleanup_snapshot()["active"] == 1
        assert not live._raw.is_closed()
    finally:
        live.close()
    _wait_wire_cleanup_drained()
    assert closed == [clients[0], live._raw]


@pytest.mark.parametrize("case", ["expiry", "interrupt", "target", "abandon", "timely"])
def test_standalone_async_sdk_setup_loop_exit(tmp_path, monkeypatch, case):
    from agent import approval_local_route as route
    from tools import context

    _wait_wire_cleanup_drained()
    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(tmp_path, monkeypatch, _approval())
    fence = route.new_approval_operation(async_mode=True, budget=5)
    caller = threading.get_ident()
    build = aux._create_openai_client
    entered, release = threading.Event(), threading.Event()
    clients, loops, closes = [], [], []

    def construct(**kwargs):
        sdk = build(**kwargs)
        clients.append(sdk)
        close = sdk.close

        async def held_close():
            closes.append((asyncio.get_running_loop(), fence.attempts))
            entered.set()
            if case != "timely":
                assert release.wait(5)
            await close()

        monkeypatch.setattr(sdk, "close", held_close)

        def _expire():
            fence.shorten(time.monotonic() + 0.2)
            # health: allow HX013 -- waiting out the shortened deadline is the expiry case under test
            time.sleep(max(0, fence.remaining()) + 0.01)

        def _interrupt():
            context.set_interrupt(True, caller)

        def _retarget():
            sdk.base_url = "http://127.0.0.1:18081/v1"

        actions = {"expiry": _expire, "interrupt": _interrupt, "target": _retarget, "abandon": fence.abandon}
        if case in actions:
            actions[case]()
        return sdk

    async def scenario():
        loops.append(asyncio.get_running_loop())
        client = _resolve(route, fence, "async")
        try:
            assert case == "timely"
            response = await client.chat.completions.create(model=MODEL, messages=_MESSAGES)
            assert response.choices[0].message.content == "APPROVE"
        finally:
            await client.close()

    monkeypatch.setattr(aux, "_create_openai_client", construct)
    try:
        if case == "timely":
            asyncio.run(scenario())
            assert closes == [(loops[0], 1)] and len(wire.requests) == 1
            assert not fence.abandoned.is_set()
        else:
            error = aux.AuxiliaryClientUnavailable if case == "target" else TimeoutError
            with pytest.raises(error, match="client endpoint" if case == "target" else "before client setup"):
                asyncio.run(scenario())
            assert loops[0].is_closed() and fence.abandoned.is_set()
            assert not wire.requests and fence.attempts == 0
            assert entered.wait(1), (clients[0].is_closed(), route._approval_cleanup_snapshot())
            assert closes[0][0] is not loops[0] and closes[0][1] == 0
            snapshot = route._approval_cleanup_snapshot()
            assert (snapshot["active"], snapshot["threads"], snapshot["tasks"]) == (1, 1, 0)
            assert not clients[0].is_closed()
    finally:
        context.set_interrupt(False, caller)
        release.set()
    _wait_wire_cleanup_drained()
    assert len(clients) == len(closes) == 1 and clients[0].is_closed() and closes[0][0].is_closed()
    assert len(wire.requests) == fence.attempts == int(case == "timely")


@pytest.mark.parametrize("stage", ["facade", "resolved", "text"])
def test_standalone_wrapper_failure(tmp_path, monkeypatch, stage):
    from agent import approval_local_route as route

    _wait_wire_cleanup_drained()
    baseline = route._approval_cleanup_snapshot()
    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(tmp_path, monkeypatch, _approval())
    fence = route.new_approval_operation(async_mode=stage != "text", budget=5)
    release = route._release_cleanup_slot
    releases, clients, published = [], [], []

    def record_release(slot):
        releases.append(slot)
        release(slot)

    def fail(client):
        clients.append(client)
        published.append(fence._client)
        raise RuntimeError("wrapper failed")

    async def run():
        _resolve(route, fence, "async")

    monkeypatch.setattr(route, "_release_cleanup_slot", record_release)
    if stage != "resolved":
        monkeypatch.setattr(route._GuardedApprovalClient, "__init__",
                            lambda self, client, *args, **kwargs: fail(client))
    else:
        monkeypatch.setattr(aux, "_ResolvedAuxRoute", lambda guarded, *args: fail(guarded._raw))
    if stage == "text":
        monkeypatch.setattr(route, "new_approval_operation", lambda *args, **kwargs: fence)
        assert route.get_local_only_text_auxiliary_client("approval") == (None, None)
    else:
        with pytest.raises(RuntimeError, match="wrapper failed"):
            asyncio.run(run())
        assert fence._owning_loop.is_closed()
    assert published == [None]
    _wait_wire_cleanup_drained()
    assert fence.abandoned.is_set()
    assert clients[0].is_closed() and releases == [fence._cleanup_slot]
    assert route._approval_cleanup_snapshot() == baseline
    assert not wire.requests and fence.attempts == 0


def test_standalone_cleanup_import_failure(tmp_path, monkeypatch):
    import sys

    from agent import approval_local_route as route

    _wait_wire_cleanup_drained()
    baseline = route._approval_cleanup_snapshot()
    wire = _Wire()
    _install_transport(monkeypatch, wire)
    _write_config(tmp_path, monkeypatch, _approval())
    build, release = aux._create_openai_client, route._release_cleanup_slot
    clients, releases, tokens, closes = [], [], [], []

    def construct(**kwargs):
        sdk = build(**kwargs)
        clients.append(sdk)
        close = sdk.close

        async def record_close():
            closes.append(asyncio.get_running_loop())
            await close()

        monkeypatch.setattr(sdk, "close", record_close)
        if rejecting:
            sdk.base_url = "http://127.0.0.1:18081/v1"
        return sdk

    def record_release(slot):
        releases.append(slot)
        release(slot)

    async def run():
        client = _resolve(route, fence, "async")
        try:
            assert not rejecting
            response = await client.chat.completions.create(model=MODEL, messages=_MESSAGES)
            assert response.choices[0].message.content == "APPROVE"
        finally:
            await client.close()

    monkeypatch.setattr(aux, "_create_openai_client", construct)
    monkeypatch.setattr(route, "_release_cleanup_slot", record_release)
    for rejecting in [True] * baseline["limit"] + [False]:
        fence = route.new_approval_operation(async_mode=True, budget=5)
        if rejecting:
            with monkeypatch.context() as fault:
                fault.setitem(sys.modules, "agent.memory_provider", None)
                with pytest.raises(aux.AuxiliaryClientUnavailable, match="client endpoint"):
                    asyncio.run(run())
        else:
            asyncio.run(run())
        _wait_wire_cleanup_drained()
        tokens.append(fence._cleanup_slot)
        assert releases == tokens and len(closes) == len(clients) == len(tokens)
        assert clients[-1].is_closed() and fence._owning_loop.is_closed()
        assert (closes[-1] is fence._owning_loop) is (not rejecting)
        assert len(wire.requests) == fence.attempts == int(not rejecting)
        assert route._approval_cleanup_snapshot() == baseline


def test_standalone_async_sdk_failure_loop_exit(tmp_path, monkeypatch):
    from agent import approval_local_route as route

    _wait_wire_cleanup_drained()
    _install_transport(monkeypatch, _Wire())
    _write_config(tmp_path, monkeypatch, _approval())
    entered, release = threading.Event(), threading.Event()
    partial = []

    def fail(**kwargs):
        client = kwargs["http_client"]
        partial.append(client)
        close = client.aclose

        async def held_close():
            entered.set()
            assert release.wait(4)
            await close()

        monkeypatch.setattr(client, "aclose", held_close)
        raise ValueError("SDK construction failed")

    async def scenario():
        route.resolve_local_only_client("approval", provider=None, model=None, base_url=None,
                                        api_key=None, async_mode=True, deadline=None)

    monkeypatch.setattr(aux, "_create_openai_client", fail)
    try:
        with pytest.raises(ValueError, match="SDK construction failed"):
            asyncio.run(scenario())
        assert entered.wait(3)
        assert route._approval_cleanup_snapshot()["active"] == 1
        assert not partial[0].is_closed
    finally:
        release.set()
    _wait_wire_cleanup_drained()
    assert len(partial) == 1 and partial[0].is_closed


def test_cleanup_launch_revoked_late_worker_does_not_close_or_release(monkeypatch):
    from agent import approval_local_route as route_mod
    import agent.memory_provider as memory_provider

    _wait_wire_cleanup_drained()
    baseline = route_mod._approval_cleanup_snapshot()
    slot = route_mod._reserve_cleanup_slot()
    releases, closes, threads = [], [], []
    real_release = route_mod._release_cleanup_slot

    def record_release(token):
        releases.append(token)
        real_release(token)

    class Client:
        def close(self):
            closes.append("close")

    class RevokedThread(threading.Thread):
        def start(self):
            raise KeyboardInterrupt("injected before native launch")

    def spawn(fn, name=None, args=()):
        thread = RevokedThread(target=fn, args=args, name=name, daemon=True)
        threads.append(thread)
        return thread

    monkeypatch.setattr(route_mod, "_release_cleanup_slot", record_release)
    monkeypatch.setattr(memory_provider, "spawn_context_thread", spawn)
    with pytest.raises(KeyboardInterrupt):
        route_mod._start_sync_cleanup(Client(), slot)
    # startup revoked the launch: one release, untracked, nothing closed
    assert releases == [slot]
    assert route_mod._approval_cleanup_snapshot() == baseline
    # the late worker still runs after revocation: it must not close or release again
    assert len(threads) == 1
    threads[0]._target(*threads[0]._args)
    assert closes == []
    assert releases == [slot]
    assert route_mod._approval_cleanup_snapshot() == baseline


def test_cleanup_launch_running_worker_owns_the_release(monkeypatch):
    from agent import approval_local_route as route_mod
    import agent.memory_provider as memory_provider

    _wait_wire_cleanup_drained()
    baseline = route_mod._approval_cleanup_snapshot()
    slot = route_mod._reserve_cleanup_slot()
    claimed, finish = threading.Event(), threading.Event()
    releases, closes = [], []
    real_release = route_mod._release_cleanup_slot

    def record_release(token):
        releases.append(token)
        real_release(token)

    class Client:
        def close(self):
            closes.append("close")
            claimed.set()
            assert finish.wait(4)

    class InterruptingThread(threading.Thread):
        def start(self):
            super().start()
            assert claimed.wait(4)
            raise KeyboardInterrupt("injected after native launch")

    def spawn(fn, name=None, args=()):
        return InterruptingThread(target=fn, args=args, name=name, daemon=True)

    monkeypatch.setattr(route_mod, "_release_cleanup_slot", record_release)
    monkeypatch.setattr(memory_provider, "spawn_context_thread", spawn)
    try:
        with pytest.raises(KeyboardInterrupt):
            route_mod._start_sync_cleanup(Client(), slot)
        # the worker claimed the launch before the startup exception: it owns the release
        assert releases == []
        snapshot = route_mod._approval_cleanup_snapshot()
        assert snapshot["active"] == baseline["active"] + 1
        assert snapshot["threads"] == baseline["threads"] + 1
    finally:
        finish.set()
    _wait_wire_cleanup_drained()
    assert closes == ["close"]
    assert releases == [slot]
    assert route_mod._approval_cleanup_snapshot() == baseline


def test_cleanup_launch_constructor_failure_releases_once(monkeypatch):
    from agent import approval_local_route as route_mod
    import agent.memory_provider as memory_provider  # noqa: F401  (must exist so the helper path is taken)

    _wait_wire_cleanup_drained()
    baseline = route_mod._approval_cleanup_snapshot()
    slot = route_mod._reserve_cleanup_slot()
    releases = []
    real_release = route_mod._release_cleanup_slot

    def record_release(token):
        releases.append(token)
        real_release(token)

    class FailingLaunch:
        def __init__(self):
            raise KeyboardInterrupt("injected in launch constructor")

    monkeypatch.setattr(route_mod, "_release_cleanup_slot", record_release)
    monkeypatch.setattr(route_mod, "_CleanupLaunch", FailingLaunch)
    with pytest.raises(KeyboardInterrupt):
        route_mod._start_sync_cleanup(object(), slot)
    assert releases == [slot]
    assert route_mod._approval_cleanup_snapshot() == baseline


def test_cleanup_entry_claim_interruption_takes_ownership_and_releases_once(monkeypatch):
    from agent import approval_local_route as route_mod

    _wait_wire_cleanup_drained()
    baseline = route_mod._approval_cleanup_snapshot()
    slot = route_mod._reserve_cleanup_slot()
    releases, closes = [], []
    real_release = route_mod._release_cleanup_slot

    def record_release(token):
        releases.append(token)
        real_release(token)

    class FlakyLaunch:
        def __init__(self):
            self.reads = 0
            self._state = "pending"

        @property
        def state(self):
            self.reads += 1
            if self.reads == 1:
                raise KeyboardInterrupt("injected during claim")
            return self._state

        @state.setter
        def state(self, value):
            self._state = value

    class Client:
        def close(self):
            closes.append("close")

    monkeypatch.setattr(route_mod, "_release_cleanup_slot", record_release)
    launch = FlakyLaunch()
    with pytest.raises(KeyboardInterrupt):
        route_mod._cleanup_thread_entry(Client(), False, slot, launch)
    assert closes == []
    assert launch.state == "running"
    assert releases == [slot]
    assert route_mod._approval_cleanup_snapshot() == baseline
