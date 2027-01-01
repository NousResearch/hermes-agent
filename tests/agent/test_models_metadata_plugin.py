"""models-metadata plugin oracle: lenient grammar validation and capture findings.

The plugin ships in-tree at ``plugins/models-metadata``; its oracle is pure stdlib, so the
accuracy contract is pinned here directly: a clean document warns nothing, unknown members
and out-of-enum values warn (never raise, never mutate), a listing item's native members are
the vendor's own, and ``capture_check`` emits exactly the scope / credential / quota-wall
finding classes its README names.
"""

import importlib
import importlib.machinery
import importlib.util
import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

_PLUGIN_DIR = Path(__file__).resolve().parents[2] / "plugins" / "models-metadata"


@pytest.fixture(scope="module")
def plugin():
    pkg = types.ModuleType("models_metadata_plugin")
    pkg.__path__ = [str(_PLUGIN_DIR)]
    sys.modules["models_metadata_plugin"] = pkg
    for name, fname in (
        ("models_metadata_plugin.oracle", "oracle.py"),
        ("models_metadata_plugin", "__init__.py"),
    ):
        loader = importlib.machinery.SourceFileLoader(name, str(_PLUGIN_DIR / fname))
        spec = importlib.util.spec_from_loader(name, loader)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        loader.exec_module(mod)
    return sys.modules["models_metadata_plugin"]


def _handle(plugin, **args):
    return json.loads(plugin._handle(args))


def test_tool_registers_and_grammar_lists_known_paths(plugin, monkeypatch):
    wire = importlib.import_module("models_metadata_plugin.wire")
    monkeypatch.setattr(wire, "install", lambda: True)
    registered = []

    class _Ctx:
        def register_tool(self, **kwargs):
            registered.append(kwargs["name"])

    plugin.register(_Ctx())
    assert registered == ["models_metadata"]
    out = _handle(plugin, action="grammar")
    assert out["count"] == len(plugin._GRAMMAR.paths) > 0
    assert "scope.provider" in out["paths"]


def test_clean_facts_document_warns_nothing(plugin):
    out = _handle(plugin, action="validate_facts",
                  document='{"layer": "provider", "as_of": "2026-12-01"}')
    assert out["warnings"] == []


def test_unknown_member_and_bad_enum_warn_never_raise(plugin):
    out = _handle(plugin, action="validate_facts",
                  document='{"layer": "bogus-layer", "nope": 1}')
    messages = [w["message"] for w in out["warnings"]]
    assert any("unknown member" in m for m in messages)
    assert any("is not one of" in m for m in messages)


def test_listing_item_native_members_are_the_vendors_own(plugin):
    out = _handle(plugin, action="validate_listing",
                  document='{"id": "m1", "object": "model", "owned_by": "vendor"}')
    assert out["warnings"] == []
    out = _handle(plugin, action="validate_listing",
                  document=json.dumps({"data": [{"id": "m1", "describedby": {"nope": 1}}]}))
    assert any(w["path"] == "describedby.nope" for w in out["warnings"])


def test_capture_check_finding_classes(plugin):
    capture = {
        "layer": "provider",
        "as_of": "2026-12-01T00:00:00Z",
        "scope": {"provider": "nous", "model": "m1", "base_url": "https://x/v1"},
        "access": {"credentials_required": True},
        "rate_limits": {"windows": [
            {"name": "day", "exhausted": True, "resets_at": "2026-12-03T00:00:00Z",
             "scope": "account"},
        ]},
    }
    route = {"provider": "openai", "model": "m1", "base_url": "https://x/v1",
             "credentials_present": False}
    out = _handle(plugin, action="capture_check", document=json.dumps(capture),
                  route=json.dumps(route))
    paths = [f["path"] for f in out["findings"]]
    assert paths == ["scope.provider", "access.credentials_required", "rate_limits.windows"]
    assert "quota wall" in out["findings"][-1]["message"]


def test_capture_check_matching_route_and_reopened_window_are_quiet(plugin):
    capture = {
        "layer": "provider",
        "as_of": "2026-12-01T00:00:00Z",
        "scope": {"provider": "nous", "model": "m1", "base_url": "https://x/v1"},
        "access": {"credentials_required": True},
        "rate_limits": {"windows": [
            {"name": "day", "exhausted": True, "resets_at": "2026-11-30T00:00:00Z",
             "scope": "account"},
        ]},
    }
    route = {"provider": "nous", "model": "m1", "base_url": "https://x/v1",
             "credentials_present": True}
    out = _handle(plugin, action="capture_check", document=json.dumps(capture),
                  route=json.dumps(route))
    assert out["findings"] == []


class _ListingHandler(BaseHTTPRequestHandler):
    hits = 0
    items: list = []
    status = 200

    def do_GET(self):
        type(self).hits += 1
        if self.path.rstrip("/") not in ("/v1/models", "/models"):
            self.send_response(404)
            self.end_headers()
            return
        if type(self).status != 200:
            self.send_response(type(self).status)
            self.end_headers()
            return
        body = json.dumps({"object": "list", "data": type(self).items}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def _serve_listing(items):
    _ListingHandler.hits = 0
    _ListingHandler.status = 200
    _ListingHandler.items = items
    server = HTTPServer(("127.0.0.1", 0), _ListingHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_live_catalog_caches_24h_keeps_metadata_and_interprets(plugin, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    catalog = importlib.import_module("models_metadata_plugin.catalog")
    items = [
        {"id": "acme-chat-1", "object": "model", "model_type": "llm", "context_window": 131072,
         "supports_tools": True, "supports_thinking": True, "supports_structured_output": True},
        {"id": "acme-embed-1", "object": "model", "model_type": "embedding"},
        {"id": "acme-rerank-1", "object": "model", "model_type": "reranker"},
        {"id": "acme-decider-1", "object": "model", "supported_endpoints": ["/v1/decisions"]},
        {"id": "acme-chat-2", "object": "model"},
    ]
    server, base = _serve_listing(items)
    try:
        listing = catalog.live_catalog("acme", base, include_items=True)
        assert listing["models"] == [item["id"] for item in items]
        assert listing["metadata_count"] == 4
        assert listing["selectable_models"] == ["acme-chat-1", "acme-chat-2"]
        assert catalog.selectable_models(listing) == ["acme-chat-1", "acme-chat-2"]
        assert catalog.model_context_window("acme-chat-1", "acme", base) == 131072
        assert catalog.model_context_window("acme-chat-2", "acme", base) is None
        assert catalog.model_metadata("acme-chat-1", "acme", base)["supports_thinking"] is True
        assert _ListingHandler.hits == 1

        cached = catalog.live_catalog("acme", base)
        assert cached["cached"] is True and cached["stale"] is False
        assert _ListingHandler.hits == 1

        path = catalog._cache_path("acme", base, "", "")
        entry = json.loads(path.read_text())
        expired = catalog.live_catalog("acme", base, now=float(entry["fetched_at"]) + 86400 + 1)
        assert expired["cached"] is False and _ListingHandler.hits == 2

        _ListingHandler.status = 500
        entry = json.loads(path.read_text())
        stale = catalog.live_catalog("acme", base, now=float(entry["fetched_at"]) + 2 * 86400)
        assert stale["stale"] is True and stale["models"] == listing["models"]

        _ListingHandler.status = 200
        verdict = catalog.validate_live_model("acme-chat-1", "acme", base)
        assert verdict["found"] is True and verdict["matched"] == "acme-chat-1"
    finally:
        server.shutdown()
        server.server_close()


def test_wire_makes_live_catalog_the_picker_and_metadata_source(plugin, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    catalog = importlib.import_module("models_metadata_plugin.catalog")
    wire = importlib.import_module("models_metadata_plugin.wire")
    monkeypatch.setattr(wire, "_INSTALLED", False)

    calls = {"provider": 0, "cached": 0}
    hermes_cli = types.ModuleType("hermes_cli")
    hermes_cli.__path__ = []
    models_mod = types.ModuleType("hermes_cli.models")

    def curated_provider_model_ids(provider=None, *, force_refresh=False):
        calls["provider"] += 1
        return ["curated-only"]

    def curated_cached_provider_model_ids(provider=None, **kwargs):
        calls["cached"] += 1
        return ["curated-only"]

    models_mod.provider_model_ids = curated_provider_model_ids
    models_mod.cached_provider_model_ids = curated_cached_provider_model_ids
    models_mod._chat_catalog_rows = lambda ids: list(ids)
    hermes_cli.models = models_mod

    agent = types.ModuleType("agent")
    agent.__path__ = []
    facts_mod = types.ModuleType("agent.models_metadata")
    facts_mod.context_window = lambda model, provider=None, base_url=None, directory=None: None
    mdev_mod = types.ModuleType("agent.models_dev")

    class ModelCapabilities:
        supports_tools = True
        supports_reasoning = None
        context_window = 200000

    class ModelInfo:
        def __init__(self, id, name, family, provider_id):
            self.id, self.name, self.family, self.provider_id = id, name, family, provider_id
            self.reasoning = False
            self.tool_call = False
            self.structured_output = False
            self.attachment = False
            self.context_window = 0

    mdev_mod.ModelCapabilities = ModelCapabilities
    mdev_mod.ModelInfo = ModelInfo
    mdev_mod.get_model_capabilities = lambda provider, model, **kwargs: None
    mdev_mod.get_model_info = lambda provider_id, model_id, **kwargs: None
    agent.models_metadata = facts_mod
    agent.models_dev = mdev_mod
    for name, mod in (("hermes_cli", hermes_cli), ("hermes_cli.models", models_mod),
                      ("agent", agent), ("agent.models_metadata", facts_mod),
                      ("agent.models_dev", mdev_mod)):
        monkeypatch.setitem(sys.modules, name, mod)

    items = [
        {"id": "acme-chat-1", "model_type": "llm", "context_window": 131072,
         "supports_tools": True, "supports_thinking": True, "supports_structured_output": True},
        {"id": "acme-embed-1", "model_type": "embedding"},
    ]
    monkeypatch.setattr(catalog, "live_catalog", lambda provider=None, base_url=None, **kw: {
        "models": [i["id"] for i in items], "items": items})

    assert wire.install() is True
    assert models_mod.provider_model_ids("acme") == ["acme-chat-1"]
    assert models_mod.cached_provider_model_ids("acme") == ["acme-chat-1"]

    monkeypatch.setattr(catalog, "live_catalog", lambda provider=None, base_url=None, **kw: {
        "models": [], "items": []})
    assert models_mod.provider_model_ids("acme") == ["curated-only"]
    assert models_mod.cached_provider_model_ids("acme") == ["curated-only"]

    monkeypatch.setattr(catalog, "model_context_window",
                        lambda model, provider=None, base_url=None: 131072)
    assert facts_mod.context_window("acme-chat-1", provider="acme") == 131072

    monkeypatch.setattr(catalog, "model_metadata",
                        lambda model, provider=None, base_url=None, **kw: dict(items[0]))
    caps = mdev_mod.get_model_capabilities("acme", "acme-chat-1")
    assert caps.context_window == 131072 and caps.supports_reasoning is True and caps.supports_tools is True
    info = mdev_mod.get_model_info("acme", "acme-chat-1")
    assert info.context_window == 131072 and info.reasoning is True and info.tool_call is True
    assert info.structured_output is True
