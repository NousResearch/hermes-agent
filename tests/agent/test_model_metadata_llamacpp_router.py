"""A llama.cpp router lists each model's trained window as ``context_length`` and answers the bare /props for
itself (``role: router``, n_ctx 0). Hermes must plan with the window the child is launched with: a 256K-trained
model served at --ctx-size 65536 was planned at 262,144, so it never compressed before the server's limit."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from tests.agent.metadata_transport import metadata_transport  # fixture, requested by name

_ROUTER_OWN_PROPS = {"role": "router", "model_alias": "llama-server",
                     "default_generation_settings": {"params": None, "n_ctx": 0}}


@pytest.fixture(autouse=True)
def _clear_endpoint_caches():
    from agent import model_metadata as mm

    mm._endpoint_model_metadata_cache.clear()
    mm._endpoint_model_metadata_cache_time.clear()
    yield
    mm._endpoint_model_metadata_cache.clear()
    mm._endpoint_model_metadata_cache_time.clear()


def _router_models(state: str, ctx_args: list[str], trained: int = 262144):
    return httpx.Response(200, json={"data": [{
        "id": "qwen", "owned_by": "llamacpp", "context_length": trained,
        "status": {"value": state, "args": ["llama-server", "--alias", "qwen", *ctx_args]},
    }]})


@pytest.mark.parametrize("ctx_args, planned", [
    (["--ctx-size", "65536", "--cache-ram", "0"], 65536),
    (["--ctx-size", "524288"], 524288),  # the launch args are the allocation — the listed window is never the basis
])
def test_resolver_plans_an_unloaded_router_model_at_its_launch_window(request, ctx_args, planned):
    from agent.model_metadata import get_model_context_length

    responses, requests = request.getfixturevalue("metadata_transport")
    responses.extend([
        _router_models("unloaded", ctx_args),
        httpx.Response(404, text="not found"),  # /v1/props
        httpx.Response(200, json=_ROUTER_OWN_PROPS),  # /props
        _router_models("unloaded", ctx_args),  # native /models
    ])

    assert get_model_context_length("qwen", base_url="http://localhost:8000/v1", provider="custom") == planned
    assert not [r for r in requests if r.url.params.get("model")]  # never probes (or autoloads) the child


@pytest.mark.parametrize("bare_props", [
    httpx.Response(200, json=_ROUTER_OWN_PROPS),  # current routers answer for themselves
    httpx.Response(400, json={"error": {"message": "model is not loaded"}}),  # older routers refuse
])
def test_loaded_router_child_reports_its_allocated_window(request, bare_props):
    from agent import model_metadata as mm

    responses, requests = request.getfixturevalue("metadata_transport")
    responses.extend([
        _router_models("loaded", ["--ctx-size", "131072"]),
        httpx.Response(404, text="not found"),  # /v1/props
        bare_props,  # /props
        _router_models("loaded", ["--ctx-size", "131072"]),  # native /models
        httpx.Response(404, text="not found"),  # /v1/props?model=qwen
        httpx.Response(200, json={"default_generation_settings": {"n_ctx": 65536}, "model_alias": "qwen"}),
    ])
    result = mm.fetch_endpoint_model_metadata("http://localhost:8000/v1", force_refresh=True)

    assert result["qwen"]["context_length"] == 65536  # the slot the child allocated, not its launch args
    child_reads = [r for r in requests if r.url.params.get("model") == "qwen"]
    assert child_reads and all(r.url.params.get("autoload") == "false" for r in child_reads)


@pytest.mark.parametrize("trained, planned", [(-1, 65536), (True, 65536), (None, 65536), (32768, 65536)])
def test_local_probe_uses_launch_args_as_the_allocation(trained, planned):
    """The launch args are the allocation — the model's listed window never caps them."""
    from agent.model_metadata_llamacpp import llamacpp_context

    entry = {"id": "qwen", "status": {"value": "unloaded", "args": ["llama-server", "--ctx-size", "65536"]}}
    if trained is not None:
        entry["context_length"] = trained

    def get(url):
        if url.endswith("/models"):
            return SimpleNamespace(status_code=200, json=lambda: {"data": [entry]})
        return SimpleNamespace(status_code=400, json=lambda: {"error": {"message": "model is not loaded"}})

    assert llamacpp_context(SimpleNamespace(get=get), "http://127.0.0.1:1", "qwen") == planned


@pytest.mark.parametrize("n_ctx, planned", [(4096, 4096), (True, 8192), (-1, 8192), ("4096", 8192)])
def test_child_failing_mid_probe_plans_at_launch_args_without_aborting_siblings(monkeypatch, n_ctx, planned):
    from agent import model_metadata_llamacpp as lc

    urls = []

    def get(url, params=None, **_):
        urls.append(url)
        if url.endswith("/models"):
            return httpx.Response(200, json={"data": [
                {"id": m, "status": {"value": "loaded", "args": ["llama-server", "--ctx-size=8192"]}} for m in ("gone", "live")]})
        if (params or {}).get("model") == "gone":
            raise httpx.ConnectError("unloaded since /models")
        if url.endswith("/v1/props"):
            return httpx.Response(200, json={"object": "list", "data": []})  # a proxy's 200, not /props
        return httpx.Response(200, json={"default_generation_settings": {"n_ctx": n_ctx if params else 0}})

    monkeypatch.setattr(lc.model_metadata_http, "get", get)
    cache = {"gone": {"context_length": 262144}, "live": {"context_length": 262144}}
    lc._apply_llamacpp_props(cache, "http://h/v1/proxy/v1", {}, None)

    assert cache == {"gone": {"context_length": 8192}, "live": {"context_length": planned}}
    assert all(u.startswith("http://h/v1/proxy/") for u in urls)  # only the trailing /v1 is the API suffix


def test_rejected_or_hung_child_and_many_unloaded_children_keep_their_launch_window(monkeypatch):
    from agent import model_metadata_llamacpp as lc
    from agent.deadline import DeadlineExpired

    loaded, unloaded = ["gone", "slow", "live"], [f"idle{i}" for i in range(17)]

    def get(url, params=None, **_):
        if url.endswith("/models"):
            return httpx.Response(200, json={"data": [
                {"id": m, "status": {"value": "loaded" if m in loaded else "unloaded", "args": ["--ctx-size", "8192"]}}
                for m in loaded + unloaded]})
        child = (params or {}).get("model")
        if child == "slow":
            raise DeadlineExpired("model metadata http://h", 15)
        if child != "live":  # an older router's bare /props, or a child gone since /models
            return httpx.Response(400, stream=httpx.ByteStream(b"{}"))  # unread, as the transport leaves it
        return httpx.Response(200, json={"default_generation_settings": {"n_ctx": 4096}})

    monkeypatch.setattr(lc.model_metadata_http, "get", get)
    cache = {m: {"context_length": 262144} for m in loaded + unloaded}
    lc._apply_llamacpp_props(cache, "http://h/v1", {}, None)

    assert cache == {m: {"context_length": 4096 if m == "live" else 8192} for m in loaded + unloaded}


@pytest.mark.parametrize("args, ctx", [(["--ctx-size=8192"], 8192), (["-c=4096"], 4096), (["-c", "2048"], 2048), (["-c=0"], None)])
def test_launch_args_accept_equals_syntax(args, ctx):
    from agent.model_metadata_llamacpp import launch_ctx_from_args

    assert launch_ctx_from_args(["llama-server", *args]) == ctx
