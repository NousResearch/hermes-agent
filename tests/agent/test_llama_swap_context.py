"""Context length behind llama-swap (#165607).

llama-swap answers bare ``/props`` with 404 ("no model id could be identified"): it serves only
``/props?model=<id>``. Server-type detection probes the bare paths, so the typed llama.cpp probe never
ran and the resolver fell through to the 256K fallback. ``/running`` (read-only, never loads a model)
identifies llama-swap and says whether the model is loaded; only then is ``/props?model=`` read, so the
probe cannot start a model even on llama-swap versions that ignore ``autoload=false``.
"""

from __future__ import annotations

import httpx
import pytest

from agent import model_metadata

N_CTX = 500_224


def _server(running, models=(), props_ok=True, profiles=None):
    """A llama-swap-shaped server; returns (transport, requested paths)."""
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.raw_path.decode()
        seen.append(path)
        if path == "/running":
            return httpx.Response(200, json={"running": list(running)})
        if path == "/api/profiles" and profiles is not None:
            return profiles if isinstance(profiles, httpx.Response) else httpx.Response(200, json=profiles)
        if path in ("/v1/models", "/models"):
            return httpx.Response(200, json={"object": "list", "data": list(models)})
        if path.startswith("/props?model=") and props_ok:
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": N_CTX}})
        return httpx.Response(404, json={"src": "llama-swap", "error": {"message": "no model id could be identified"}})

    return httpx.MockTransport(handler), seen


@pytest.fixture
def resolver(monkeypatch):
    """Run the real local resolver against a mock transport (bare /props 404s, so detection finds nothing)."""
    real_client = httpx.Client

    def run(transport, model="main"):
        monkeypatch.setattr(httpx, "Client", lambda *a, **kw: real_client(transport=transport))
        monkeypatch.setattr(model_metadata, "detect_local_server_type", lambda *a, **kw: None)
        monkeypatch.setattr(model_metadata, "_endpoint_blackholed", lambda *a, **kw: False)
        return model_metadata._query_local_context_length_uncached(model, "http://llama-swap:8080/v1")

    return run


def test_real_detection_leaves_llama_swap_unidentified_and_the_typed_probe_still_reads_it(monkeypatch):
    # No stubbed detection: the bare /v1/props and /props probes 404 on llama-swap (the #165607 failure),
    # detection returns None, and llama_swap_context still finds the loaded model's runtime window.
    monkeypatch.setattr(model_metadata, "_endpoint_probe_path_cache", {})
    monkeypatch.setattr(model_metadata, "_LOCAL_CTX_PROBE_CACHE", {})
    real_client = httpx.Client
    transport, seen = _server(running=[{"model": "main", "state": "ready"}])
    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: real_client(transport=transport))
    url = "http://llama-swap:8080/v1"
    assert model_metadata.detect_local_server_type(url) is None
    assert "/v1/props" in seen and "/props" in seen
    assert model_metadata._query_local_context_length_uncached("main", url) == N_CTX
    assert "/props?model=main&autoload=false" in seen


def test_a_loaded_model_behind_llama_swap_gets_its_runtime_window(resolver):
    transport, seen = _server(running=[{"model": "main", "state": "ready"}])
    assert resolver(transport) == N_CTX
    assert "/props?model=main&autoload=false" in seen


def test_an_alias_is_resolved_through_the_model_list(resolver):
    models = [{"id": "qwen4-35b", "object": "model", "owned_by": "llama-swap",
               "meta": {"llamaswap": {"type": "model", "aliases": ["main"]}}}]
    transport, seen = _server(running=[{"model": "qwen4-35b", "state": "ready"}], models=models)
    assert resolver(transport) == N_CTX
    assert "/props?model=main&autoload=false" in seen


def _profiles(active, pins):
    """GET /api/profiles as llama-swap returns it, with one profile ``coding``."""
    return {"active": active, "profiles": [{"id": "coding", "description": "", "pins": pins}]}


def test_an_active_profile_pin_is_resolved(resolver):
    # The reporter's case: "main" is a profile pin, listed in /v1/models with no target.
    models = [{"id": "main", "object": "model", "meta": {"llamaswap": {"type": "profile"}}}]
    transport, seen = _server(running=[{"model": "qwen4-35b", "state": "ready"}], models=models,
                              profiles=_profiles("coding", {"main": "qwen4-35b"}))
    assert resolver(transport) == N_CTX
    assert "/props?model=main&autoload=false" in seen


def test_a_pin_to_an_alias_is_resolved(resolver):
    models = [{"id": "qwen4-35b", "meta": {"llamaswap": {"type": "model", "aliases": ["fast"]}}}]
    transport, _ = _server(running=[{"model": "qwen4-35b", "state": "ready"}], models=models,
                           profiles=_profiles("coding", {"main": "fast"}))
    assert resolver(transport) == N_CTX


def test_a_pin_wins_over_a_loaded_model_of_the_same_name(resolver):
    # llama-swap rewrites "main" to the pin target before routing, so asking for /props?model=main would
    # load "qwen4-35b" on releases that ignore autoload=false, even though a model named "main" is loaded.
    transport, seen = _server(running=[{"model": "main", "state": "ready"}],
                              profiles=_profiles("coding", {"main": "qwen4-35b"}))
    assert resolver(transport) is None
    assert not any(p.startswith("/props?") for p in seen)


@pytest.mark.parametrize(
    "running,profiles",
    [
        ([{"model": "other", "state": "ready"}], _profiles("coding", {"main": "qwen4-35b"})),  # target not loaded
        ([{"model": "qwen4-35b", "state": "starting"}], _profiles("coding", {"main": "qwen4-35b"})),
        ([{"model": "qwen4-35b", "state": "ready"}], _profiles(None, {"main": "qwen4-35b"})),  # no active profile
        ([{"model": "qwen4-35b", "state": "ready"}], _profiles("coding", {"main": ""})),  # pin disabled
        ([{"model": "qwen4-35b", "state": "ready"}], {"active": "coding", "profiles": "oops"}),
    ],
)
def test_a_pin_is_only_read_when_its_target_is_loaded(resolver, running, profiles):
    transport, seen = _server(running=running, profiles=profiles)
    assert resolver(transport) is None
    assert not any(p.startswith("/props?") for p in seen)


@pytest.mark.parametrize("running", [[], [{"model": "main", "state": "starting"}], [{"model": "other", "state": "ready"}]])
def test_a_model_that_is_not_loaded_is_never_asked_for(resolver, running):
    transport, seen = _server(running=running)
    assert resolver(transport) is None
    assert not any(p.startswith("/props?") for p in seen)


@pytest.mark.parametrize(
    "profiles",
    [
        httpx.Response(500, text="internal error"),
        httpx.Response(200, text="not json"),
        {"active": "coding", "profiles": "oops"},
        {"active": "coding", "profiles": [{"id": "other", "pins": {}}]},  # the active profile is not listed
        {"active": "coding", "profiles": [{"id": "coding", "pins": ["main"]}]},
    ],
)
def test_an_unreadable_profile_mapping_is_not_taken_as_no_pin(resolver, profiles):
    # "main" is loaded, but if the active profile pins "main" elsewhere, /props?model=main would be routed
    # there (and load it on releases that ignore autoload=false). Without a readable mapping, don't ask.
    transport, seen = _server(running=[{"model": "main", "state": "ready"}], profiles=profiles)
    assert resolver(transport) is None
    assert "/api/profiles" in seen and not any(p.startswith("/props?") for p in seen)


def test_a_profile_lookup_that_cannot_connect_is_not_taken_as_no_pin(resolver):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.raw_path.decode() == "/api/profiles":
            raise httpx.ConnectError("refused", request=request)
        return _server(running=[{"model": "main", "state": "ready"}])[0].handle_request(request)

    seen: list[str] = []
    transport = httpx.MockTransport(lambda r: seen.append(r.url.raw_path.decode()) or handler(r))
    assert resolver(transport) is None
    assert not any(p.startswith("/props?") for p in seen)


@pytest.mark.parametrize("running", [[], [{"model": "main", "state": "starting"}]])
def test_with_no_ready_model_only_running_is_read(running):
    from agent.model_metadata_llamacpp import llama_swap_context

    transport, seen = _server(running=running, profiles=_profiles("coding", {"main": "qwen4-35b"}))
    with httpx.Client(transport=transport) as client:
        assert llama_swap_context(client, "http://llama-swap:8080", "main") is None
    assert seen == ["/running"]


def test_with_no_ready_model_the_resolver_reads_the_model_list_once(resolver):
    transport, seen = _server(running=[], profiles=_profiles("coding", {"main": "qwen4-35b"}))
    assert resolver(transport) is None
    assert "/api/profiles" not in seen and seen.count("/v1/models") <= 1


def test_a_server_that_is_not_llama_swap_only_sees_one_extra_get(resolver):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    seen: list[str] = []
    transport = httpx.MockTransport(lambda r: seen.append(r.url.raw_path.decode()) or handler(r))
    assert resolver(transport) is None
    assert "/running" in seen and not any(p.startswith("/props") for p in seen)


@pytest.mark.parametrize(
    "body",
    [["not", "an", "object"], {"running": "oops"}, {"running": [None, "x", {"state": "ready"}]}, {"other": []}],
)
def test_odd_running_bodies_are_ignored(body):
    from agent.model_metadata_llamacpp import llama_swap_context

    transport = httpx.MockTransport(lambda r: httpx.Response(200, json=body))
    with httpx.Client(transport=transport) as client:
        assert llama_swap_context(client, "http://llama-swap:8080", "main") is None
