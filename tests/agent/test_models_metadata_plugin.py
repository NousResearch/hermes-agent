"""models-metadata plugin oracle: lenient grammar validation and capture findings.

The plugin ships in-tree at ``plugins/models-metadata``; its oracle is pure stdlib, so the
accuracy contract is pinned here directly: a clean document warns nothing, unknown members
and out-of-enum values warn (never raise, never mutate), a listing item's native members are
the vendor's own, and ``capture_check`` emits exactly the scope / credential / quota-wall
finding classes its README names.
"""

import importlib.machinery
import importlib.util
import json
import sys
import types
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


def test_tool_registers_and_grammar_lists_known_paths(plugin):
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
