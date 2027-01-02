"""Exact model IDs must win over publisher/slug aliases (regression for #181695)."""

import contextlib
import http.server
import json
import threading

import httpx
import pytest


@contextlib.contextmanager
def serve_catalog(routes):
    """Serve synthetic model metadata on a real loopback socket."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            payload = routes.get(self.path)
            data = json.dumps(payload if payload is not None else {"error": "not found"}).encode()
            self.send_response(200 if payload is not None else 404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("exact_first", [False, True])
@pytest.mark.parametrize("exact_window,alias_window", [(65_536, 131_072), (131_072, 65_536)])
def test_cached_local_context_prefers_exact_model_id(exact_first, exact_window, alias_window):
    from agent import model_metadata as mm

    model, key = "synthetic-collision-model", "dummy-test-key"
    rows = [
        {"id": f"vendor/{model}", "object": "model", "context_length": alias_window},
        {"id": model, "object": "model", "context_length": exact_window},
    ]
    if exact_first:
        rows.reverse()
    with serve_catalog({"/v1/models": {"object": "list", "data": rows}}) as root:
        base_url = root + "/v1"
        def resolve():
            return mm.get_model_context_length(model, base_url=base_url, api_key=key,
                                               provider="custom", custom_providers=[])

        initial = resolve()
        assert initial == exact_window
        mm.save_provider_context_length(model, base_url, initial, provider="custom", api_key=key)
        assert mm.get_cached_context_length(model, base_url, api_key=key) == exact_window
        assert resolve() == exact_window
        assert mm.get_cached_context_length(model, base_url, api_key=key) == exact_window


@pytest.mark.parametrize("exact_first", [False, True])
@pytest.mark.parametrize("identity_field", ["id", "key"])
def test_lmstudio_native_catalog_prefers_exact_model_id(exact_first, identity_field):
    from agent.model_metadata import _lmstudio_context

    model = "synthetic-collision-model"
    alias = {"id": f"vendor/{model}", "key": f"vendor/{model}",
             "loaded_instances": [{"config": {"context_length": 131_072}}]}
    exact = {identity_field: model, "loaded_instances": [{"config": {"context_length": 65_536}}]}
    rows = [exact, alias] if exact_first else [alias, exact]
    with serve_catalog({"/api/v1/models": {"models": rows}}) as root, httpx.Client() as client:
        assert _lmstudio_context(client, root, model) == 65_536


def test_lmstudio_does_not_use_alias_window_for_unloaded_exact_model():
    from agent.model_metadata import _lmstudio_context

    rows = [{"key": "vendor/model", "loaded_instances": [{"config": {"context_length": 131_072}}]},
            {"key": "model", "loaded_instances": []}]
    with serve_catalog({"/api/v1/models": {"models": rows}}) as root, httpx.Client() as client:
        assert _lmstudio_context(client, root, "model") is None


@pytest.mark.parametrize("exact_first", [False, True])
def test_llamacpp_router_launch_context_prefers_exact_model_id(exact_first):
    from agent.model_metadata_llamacpp import router_launch_ctx

    rows = [{"id": "vendor/model", "context_length": 262_144, "status": {"args": ["--ctx-size", "131072"]}},
            {"id": "model", "context_length": 262_144, "status": {"args": ["--ctx-size", "65536"]}}]
    if exact_first:
        rows.reverse()
    with serve_catalog({"/models": {"data": rows}}) as root, httpx.Client() as client:
        assert router_launch_ctx(client, root, "model") == 65_536


def test_llamacpp_router_does_not_use_alias_args_when_exact_args_missing():
    from agent.model_metadata_llamacpp import router_launch_ctx

    rows = [{"id": "vendor/model", "context_length": 262_144, "status": {"args": ["--ctx-size", "131072"]}},
            {"id": "model", "context_length": 65_536, "status": {"args": []}}]
    with serve_catalog({"/models": {"data": rows}}) as root, httpx.Client() as client:
        assert router_launch_ctx(client, root, "model") is None


def test_publisher_slug_fallback_is_preserved_when_no_exact_id_exists():
    from agent.model_metadata import _lmstudio_context, _openai_models_list_context
    from agent.model_metadata_llamacpp import router_launch_ctx

    routes = {
        "/v1/models": {"data": [{"id": "unrelated"}, {"id": "vendor/model", "context_length": 65_536}]},
        "/api/v1/models": {"models": [{"key": "vendor/model", "loaded_instances": [{"config": {"context_length": 65_536}}]}]},
        "/models": {"data": [{"id": "vendor/model", "status": {"args": ["--ctx-size", "65536"]}}]},
    }
    with serve_catalog(routes) as root, httpx.Client() as client:
        assert _openai_models_list_context(client, root, "model") == 65_536
        assert _lmstudio_context(client, root, "model") == 65_536
        assert router_launch_ctx(client, root, "model") == 65_536


def test_openai_models_list_does_not_borrow_alias_context_for_exact_id():
    from agent.model_metadata import _openai_models_list_context

    rows = [{"id": "vendor/model", "context_length": 131_072}, {"id": "model"}]
    with serve_catalog({"/v1/models": {"data": rows}}) as root, httpx.Client() as client:
        assert _openai_models_list_context(client, root, "model") is None
