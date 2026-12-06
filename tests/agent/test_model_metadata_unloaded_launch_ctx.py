"""Unloaded router children report their launch window, not the GGUF training context.

``_apply_llamacpp_props`` used to return unconditionally after a successful /props read — the
per-child /models probing below it was dead code whenever the router answered /props at all,
including the ``n_ctx=0`` "nothing loaded in the default slot" case — and it skipped unloaded
children entirely, leaving their seeded GGUF ``n_ctx_train`` on display. The fall-through now
happens only when the default slot yielded no usable window, and unloaded children fall back to
``router_launch_ctx()``: the router's ``--ctx-size`` from the /models launch args. /models is a
status read and the per-child /props keeps ``autoload=false``, so a refresh still cannot autoload
a model.
"""

from types import SimpleNamespace

import httpx

from agent import model_metadata as mm

BASE = "http://127.0.0.1:1"

_LOADED = {"id": "loaded-child", "status": {"value": "loaded"}}
_UNLOADED = {"id": "unloaded-child", "status": {"value": "unloaded",
                                                "args": ["llama-server.exe", "--ctx-size", "600000", "--jinja"]}}


class _Resp:
    """model_metadata_http-shaped response (is_error + json)."""

    def __init__(self, payload=None, is_error=False):
        self._payload = payload if payload is not None else {}
        self.is_error = is_error

    def json(self):
        return self._payload


class _Router:
    """Scripted fake of the model_metadata_http transport plus an httpx.Client for launch probes.

    ``props_default`` answers the bare /v1/props read, ``props_by_model`` answers per-child reads,
    and ``models`` is the /models payload served over both transports.
    """

    def __init__(self, props_default, models, props_by_model=None):
        self.props_default = props_default
        self.models = models
        self.props_by_model = props_by_model or {}
        self.http_urls = []
        self.client_gets = []

    def http_get(self, url, params=None, **kwargs):
        self.http_urls.append((url, params))
        if url.endswith("/models"):
            return _Resp(self.models)
        if params and params.get("model"):
            return _Resp(self.props_by_model.get(params["model"], {}))
        return _Resp(self.props_default)

    def client(self, *args, **kwargs):
        router = self

        class _Client:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def get(self, url):
                router.client_gets.append(url)
                return SimpleNamespace(status_code=200, json=lambda: router.models)

        return _Client()


def _install(monkeypatch, router):
    monkeypatch.setattr(mm, "model_metadata_http", SimpleNamespace(get=router.http_get))
    monkeypatch.setattr(httpx, "Client", router.client)


def _call(cache):
    mm._apply_llamacpp_props(cache, BASE + "/v1", {"Authorization": "***"}, False)


def test_empty_default_slot_falls_through_to_children(monkeypatch):
    router = _Router(
        props_default={"default_generation_settings": {"n_ctx": 0}, "model_alias": ""},
        models={"data": [_LOADED, _UNLOADED]},
        props_by_model={"loaded-child": {"default_generation_settings": {"n_ctx": 131072}}},
    )
    _install(monkeypatch, router)
    cache = {"loaded-child": {}, "unloaded-child": {}}
    _call(cache)
    assert cache["loaded-child"]["context_length"] == 131072
    assert cache["unloaded-child"]["context_length"] == 600000
    # the loaded child was probed without autoloading it
    assert any(p and p.get("autoload") == "false" for _, p in router.http_urls)
    # the launch-args probe went through the httpx client's /models read
    assert router.client_gets == [BASE + "/models"]


def test_usable_default_slot_short_circuits(monkeypatch):
    router = _Router(
        props_default={"default_generation_settings": {"n_ctx": 262144}, "model_alias": "default-child"},
        models={"data": [_UNLOADED]},
    )
    _install(monkeypatch, router)
    cache = {"default-child": {"context_length": 1048576}}
    _call(cache)
    assert cache["default-child"]["context_length"] == 262144
    assert not any(url.endswith("/models") for url, _ in router.http_urls)
    assert router.client_gets == []


def test_default_alias_outside_cache_falls_through(monkeypatch):
    router = _Router(
        props_default={"default_generation_settings": {"n_ctx": 262144}, "model_alias": "unknown-alias"},
        models={"data": [_UNLOADED]},
    )
    _install(monkeypatch, router)
    cache = {"default-child": {}}
    _call(cache)
    assert any(url.endswith("/models") for url, _ in router.http_urls)
    assert cache["default-child"] == {}


def test_unloaded_child_without_launch_args_keeps_its_seed(monkeypatch):
    child = {"id": "unloaded-child", "status": {"value": "unloaded"}}  # no args in the payload
    router = _Router(
        props_default={"default_generation_settings": {"n_ctx": 0}},
        models={"data": [child]},
    )
    _install(monkeypatch, router)
    cache = {"unloaded-child": {"context_length": 1048576}}  # the GGUF n_ctx_train seed
    _call(cache)
    assert cache["unloaded-child"]["context_length"] == 1048576


def test_child_outside_cache_is_skipped(monkeypatch):
    router = _Router(
        props_default={"default_generation_settings": {"n_ctx": 0}},
        models={"data": [{"id": "not-in-cache",
                          "status": {"value": "unloaded", "args": ["--ctx-size", "65536"]}}]},
    )
    _install(monkeypatch, router)
    cache = {"other": {}}
    _call(cache)
    assert "not-in-cache" not in cache


def test_transport_error_during_child_loop_is_contained(monkeypatch):
    class _Broken:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            raise httpx.ConnectError("boom")

        def __exit__(self, *exc):
            return False

    def get(url, **kwargs):
        if url.endswith("/props"):
            return _Resp({"default_generation_settings": {"n_ctx": 0}})
        return _Resp({"data": [_UNLOADED]})

    monkeypatch.setattr(mm, "model_metadata_http", SimpleNamespace(get=get))
    monkeypatch.setattr(httpx, "Client", _Broken)
    cache = {"unloaded-child": {}}
    mm._apply_llamacpp_props(cache, BASE + "/v1", {}, False)  # must not raise
    assert cache["unloaded-child"] == {}


def test_models_error_returns_before_any_client_use(monkeypatch):
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        if url.endswith("/props"):
            return _Resp({"default_generation_settings": {"n_ctx": 0}})
        return _Resp(is_error=True)

    def _no_client(*args, **kwargs):
        raise AssertionError("httpx.Client must not be used when /models errors")

    monkeypatch.setattr(mm, "model_metadata_http", SimpleNamespace(get=get))
    monkeypatch.setattr(httpx, "Client", _no_client)
    cache = {"unloaded-child": {}}
    mm._apply_llamacpp_props(cache, BASE + "/v1", {}, False)
    assert cache == {"unloaded-child": {}}
