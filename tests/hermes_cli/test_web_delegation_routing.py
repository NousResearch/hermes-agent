"""Settings › Subagents routes: ``delegation.backend`` and ``delegation.backends.*`` are read, validated and
written in the TARGET profile (``?profile=``). Real plugin directory registering real delegation providers, the
real loader and real config files under a temp home.
"""

from __future__ import annotations

import hermes_yaml as yaml
import pytest

pytest.importorskip("fastapi")
from starlette.testclient import TestClient

ROUTES_PLUGIN = '''
from agent.delegation_provider import DelegationProvider


class _Routes(DelegationProvider):
    def __init__(self, name, route_keys=()):
        self._name = name
        self._route_keys = route_keys

    @property
    def name(self):
        return self._name

    @property
    def route_keys(self):
        return self._route_keys

    def route_task(self, task, config):
        return dict(config)


def register(ctx):
    ctx.register_delegation_provider(_Routes("model_map", ("daybreak", "", 3, "daybreak")))
    ctx.register_delegation_provider(_Routes("profile_routes"))
'''

SECRET = "sk-route-secret-0123456789abcdef"


@pytest.fixture
def homes(tmp_path, monkeypatch):
    from hermes_cli import plugins as plugins_mod

    root = tmp_path / "hermes_home"
    work = root / "profiles" / "work"
    plugin_dir = work / "plugins" / "routes"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(yaml.safe_dump({"name": "routes", "version": "1.0"}), encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(ROUTES_PLUGIN, encoding="utf-8")
    (work / "config.yaml").write_text(yaml.safe_dump({
        "plugins": {"enabled": ["routes"]},
        "delegation": {"backend": "model_map", "backends": {"model_map": {"options": [
            {"name": "fast", "description": "Quick", "provider": "openrouter", "model": "m-fast", "api_key": SECRET,
             "request_overrides": {"extra_body": {"seed": 7}}},
            {"name": "deep", "description": "Careful", "provider": "anthropic", "model": "m-deep"},
        ], "default": "deep"}}},
    }), encoding="utf-8")
    # The launch profile saved a plugin backend it does not have: configured, but nothing can run it.
    (root / "config.yaml").write_text(yaml.safe_dump({"delegation": {"backend": "model_map"}}), encoding="utf-8")
    empty_bundled = tmp_path / "bundled"
    empty_bundled.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: empty_bundled)
    from agent import secret_scope
    from tui_gateway import launch_profile_policy as lpp
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", False)
    monkeypatch.setattr(lpp, "_snapshot", None)
    plugins_mod._reset_plugin_managers_for_tests()
    yield root, work
    plugins_mod._reset_plugin_managers_for_tests()


@pytest.fixture
def client(homes):
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    c = TestClient(app)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return c


def _delegation(home) -> dict:
    return (yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8")) or {}).get("delegation") or {}


def test_routing_reads_the_target_profile_and_never_returns_a_route_key(client):
    work = client.get("/api/delegation/routing?profile=work").json()
    assert {b["name"] for b in work["backends"]} == {"default", "model_map", "profile_routes"}
    assert (work["configured"], work["blocked_reason"]) == ("model_map", None)
    assert [o["name"] for o in work["model_map"]["options"]] == ["fast", "deep"]
    assert work["model_map"]["default"] == "deep"
    assert SECRET not in str(work) and work["model_map"]["options"][0]["api_key"]
    assert {"default", "work"} <= set(work["profiles"])

    # Core fails closed on a saved backend no plugin provides: the page must say why, not show Default.
    launch = client.get("/api/delegation/routing").json()
    assert [b["name"] for b in launch["backends"]] == ["default"]
    assert launch["configured"] == "model_map" and "not installed" in launch["blocked_reason"]


def test_a_backend_can_only_be_chosen_where_its_plugin_is_registered(client, homes):
    root, work = homes
    resp = client.put("/api/delegation/backend?profile=work", json={"backend": "profile_routes"})
    assert resp.status_code == 200, resp.text
    assert _delegation(work)["backend"] == "profile_routes"

    before = (root / "config.yaml").read_text(encoding="utf-8")
    resp = client.put("/api/delegation/backend", json={"backend": "profile_routes"})
    assert resp.status_code == 400
    assert "not installed" in resp.json()["detail"]
    assert (root / "config.yaml").read_text(encoding="utf-8") == before


@pytest.mark.parametrize(("path", "body"), [
    ("/api/delegation/backend", {"backend": "default"}),
    ("/api/delegation/backends/model_map", {"options": []}),
    ("/api/delegation/backends/profile_routes", {"profiles": []}),
])
def test_a_managed_install_refuses_every_routing_write_with_the_reason(client, homes, monkeypatch, path, body):
    """config.yaml of a package-manager-managed install is not ours: each write is a 409 naming the manager,
    never a silent ``ok`` over an untouched file."""
    _root, work = homes
    before = (work / "config.yaml").read_text(encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED", "nixos")
    resp = client.put(f"{path}?profile=work", json=body)
    assert resp.status_code == 409, resp.text
    assert "managed by nixos" in resp.json()["detail"] and "\n" not in resp.json()["detail"]
    assert (work / "config.yaml").read_text(encoding="utf-8") == before


@pytest.mark.parametrize(("options", "problem"), [
    ([{"name": "a", "description": "x", "provider": "p", "model": "m"},
      {"name": "a", "description": "y", "provider": "p", "model": "m"}], "unique"),
    ([{"name": "a", "provider": "p", "model": "m"}], "description"),
    ([{"name": "a", "description": "x", "model": "m"}], "provider"),
    ([{"name": "a", "description": "x", "provider": "p", "model": "m", "service_tier": "warp"}], "service tier"),
    ([{"name": "a", "description": "x", "provider": "p", "model": "m", "reasoning_effort": "huge"}], "reasoning"),
])
def test_invalid_model_routes_are_refused_before_anything_is_written(client, homes, options, problem):
    _root, work = homes
    before = (work / "config.yaml").read_text(encoding="utf-8")
    resp = client.put("/api/delegation/backends/model_map?profile=work", json={"options": options})
    assert resp.status_code == 400
    assert problem in resp.json()["detail"]
    assert (work / "config.yaml").read_text(encoding="utf-8") == before


def test_saving_model_routes_replaces_the_block_and_keeps_the_stored_key(client, homes):
    root, work = homes
    shown = client.get("/api/delegation/routing?profile=work").json()["model_map"]["options"][0]
    # Rename and edit "fast" as the renderer would (preview key and untouched fields sent back, the old name in
    # original_name), delete "deep", add "local".
    body = {"options": [{**shown, "name": "speedy", "original_name": "fast", "model": "m-faster",
                         "reasoning_effort": "low"},
                        {"name": "local", "description": "Private", "base_url": "http://127.0.0.1:8080/v1",
                         "model": "qwen", "service_tier": "fast"}],
            "default": "local"}
    resp = client.put("/api/delegation/backends/model_map?profile=work", json=body)
    assert resp.status_code == 200, resp.text
    assert SECRET not in resp.text

    block = _delegation(work)["backends"]["model_map"]
    assert block["default"] == "local"
    assert [o["name"] for o in block["options"]] == ["speedy", "local"]
    assert block["options"][0] == {"name": "speedy", "description": "Quick", "provider": "openrouter",
                                   "model": "m-faster", "reasoning_effort": "low", "api_key": SECRET,
                                   "request_overrides": {"extra_body": {"seed": 7}}}
    assert "backends" not in _delegation(root)


def test_routing_lists_each_backends_declared_route_keys(client):
    backends = {b["name"]: b["route_keys"] for b in client.get("/api/delegation/routing?profile=work").json()["backends"]}
    # Blank, non-string and repeated declarations are dropped; a backend that declares nothing lists nothing.
    assert backends == {"default": [], "model_map": ["daybreak"], "profile_routes": []}


def test_a_declared_route_key_round_trips_and_removing_it_turns_it_off(client, homes):
    _root, work = homes
    route = {"name": "daybreak", "description": "Sol, reduced guardrails", "provider": "openai-codex",
             "model": "gpt-6-sol", "service_tier": "fast"}
    resp = client.put("/api/delegation/backends/model_map?profile=work", json={"options": [{**route, "daybreak": True}]})
    assert resp.status_code == 200, resp.text
    assert _delegation(work)["backends"]["model_map"]["options"][0]["daybreak"] is True
    # Re-saving what the renderer was shown keeps it (an unrelated edit must never silently drop it).
    shown = client.get("/api/delegation/routing?profile=work").json()["model_map"]["options"]
    resp = client.put("/api/delegation/backends/model_map?profile=work",
                      json={"options": [{**shown[0], "original_name": "daybreak", "reasoning_effort": "high"}]})
    assert resp.status_code == 200, resp.text
    assert _delegation(work)["backends"]["model_map"]["options"][0]["daybreak"] is True
    # The editor turns it off by leaving the key out.
    assert client.put("/api/delegation/backends/model_map?profile=work", json={"options": [route]}).status_code == 200
    assert "daybreak" not in _delegation(work)["backends"]["model_map"]["options"][0]


def test_a_route_that_follows_a_model_alias_round_trips_without_a_provider(client, homes):
    _root, work = homes
    route = {"name": "coder", "description": "Code", "model_alias": "lab"}

    def save(**extra):
        return client.put("/api/delegation/backends/model_map?profile=work", json={"options": [{**route, **extra}]})

    assert save().status_code == 200
    shown = client.get("/api/delegation/routing?profile=work").json()["model_map"]["options"][0]
    assert shown == route
    assert save(**{**shown, "original_name": "coder"}, reasoning_effort="high").status_code == 200
    stored = {**route, "reasoning_effort": "high"}
    assert _delegation(work)["backends"]["model_map"]["options"] == [stored]
    # The alias decides the route, so a provider, endpoint or key beside it is refused before anything is written.
    for own in ({"model": "m", "provider": "p"}, {"base_url": "http://127.0.0.1:9/v1"}, {"api_key": "k"}):
        resp = save(**own)
        assert resp.status_code == 400 and "model alias 'lab'" in resp.json()["detail"]
    assert _delegation(work)["backends"]["model_map"]["options"] == [stored]


def test_an_undeclared_key_survives_only_an_untouched_round_trip(client, homes):
    _root, work = homes
    stored = {"name": "deep", "description": "Careful", "provider": "anthropic", "model": "m-deep", "legacy": {"a": 1}}
    assert client.put("/api/delegation/backends/model_map?profile=work", json={"options": [stored]}).status_code == 200
    # A key nobody stored (no backend declares it) is dropped, however the renderer sends it.
    assert "legacy" not in _delegation(work)["backends"]["model_map"]["options"][0]

    block = _delegation(work)
    block["backends"]["model_map"]["options"][0]["legacy"] = {"a": 1}  # hand-written in config.yaml
    (work / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": ["routes"]}, "delegation": block}),
                                      encoding="utf-8")
    shown = client.get("/api/delegation/routing?profile=work").json()["model_map"]["options"][0]
    resp = client.put("/api/delegation/backends/model_map?profile=work",
                      json={"options": [{**shown, "original_name": "deep", "model": "m-deeper"}]})
    assert resp.status_code == 200, resp.text
    assert _delegation(work)["backends"]["model_map"]["options"][0]["legacy"] == {"a": 1}
    changed = {**shown, "legacy": {"a": 2}}
    assert client.put("/api/delegation/backends/model_map?profile=work", json={"options": [changed]}).status_code == 200
    assert "legacy" not in _delegation(work)["backends"]["model_map"]["options"][0]


def test_a_null_extra_key_is_a_value_and_leaving_it_out_removes_it(client, homes):
    _root, work = homes
    route = {"name": "deep", "description": "Careful", "provider": "anthropic", "model": "m-deep"}

    def save(**extra):
        resp = client.put("/api/delegation/backends/model_map?profile=work", json={"options": [{**route, **extra}]})
        assert resp.status_code == 200, resp.text
        return _delegation(work)["backends"]["model_map"]["options"][0]

    # A declared key sent as null is kept as sent; leaving it out removes it.
    assert save(daybreak=None) == {**route, "daybreak": None}
    assert "daybreak" not in save()

    # A stored null in an undeclared key survives a save that sends it back, and goes when the save leaves it out.
    block = _delegation(work)
    block["backends"]["model_map"]["options"][0]["legacy"] = None  # hand-written in config.yaml
    (work / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": ["routes"]}, "delegation": block}),
                                      encoding="utf-8")
    assert save(legacy=None) == {**route, "legacy": None}
    assert "legacy" not in save()


def test_profile_routes_only_name_existing_profiles(client, homes):
    _root, work = homes
    before = (work / "config.yaml").read_text(encoding="utf-8")
    resp = client.put("/api/delegation/backends/profile_routes?profile=work",
                      json={"profiles": [{"name": "ghost"}]})
    assert resp.status_code == 400 and "does not exist" in resp.json()["detail"]
    assert (work / "config.yaml").read_text(encoding="utf-8") == before

    resp = client.put("/api/delegation/backends/profile_routes?profile=work",
                      json={"profiles": [{"name": "default", "description": "  The main one  "}], "default": "default"})
    assert resp.status_code == 200, resp.text
    assert _delegation(work)["backends"]["profile_routes"] == {
        "profiles": [{"name": "default", "description": "The main one"}], "default": "default"}


def _write_work_routes(work, options, default="fast"):
    (work / "config.yaml").write_text(yaml.safe_dump({
        "plugins": {"enabled": ["routes"]},
        "delegation": {"backend": "model_map", "backends": {"model_map": {
            "options": options, "default": default,
        }}},
    }), encoding="utf-8")


def test_fallback_api_keys_are_redacted_and_survive_reorder_removal_and_clear(client, homes, monkeypatch):
    """GET and PUT never expose expanded or raw fallback api_keys; reordering, double-reordering from the
    PUT response, removing rows above keyed ones and clearing to [] preserve raw ${VAR} and literal keys."""
    from hermes_cli.web_routers._common import is_redacted_credential_preview

    _root, work = homes
    expanded_secret = "synthetic-expanded-fallback-secret-9001"
    literal_secret = "synthetic-literal-fallback-secret-9002"
    (work / ".env").write_text(
        f"H1_TEST_REF={expanded_secret}\nH1_TEST_URL=https://gw.example/v1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("H1_TEST_REF", expanded_secret)
    monkeypatch.setenv("H1_TEST_URL", "https://gw.example/v1")

    _write_work_routes(work, [{
        "name": "fast", "description": "Quick", "provider": "openrouter", "model": "m-fast",
        "fallback_providers": [
            {"provider": "openai", "model": "m-a"},
            {"provider": "custom", "model": "m-b", "base_url": "${H1_TEST_URL}", "api_key": "${H1_TEST_REF}"},
            {"provider": "custom", "model": "m-c", "base_url": "https://other.example/v1", "api_key": literal_secret},
        ],
    }])

    shown = client.get("/api/delegation/routing?profile=work").json()["model_map"]["options"][0]
    shown_text = str(shown)
    for forbidden in (expanded_secret, "${H1_TEST_REF}", literal_secret):
        assert forbidden not in shown_text
    fbs = shown["fallback_providers"]
    assert fbs[1]["base_url"] == "https://gw.example/v1"
    assert is_redacted_credential_preview(fbs[1]["api_key"])
    assert is_redacted_credential_preview(fbs[2]["api_key"])

    # Reorder: move both keyed entries above the unkeyed one.
    reordered = [fbs[1], fbs[2], fbs[0]]
    resp = client.put("/api/delegation/backends/model_map?profile=work",
                      json={"options": [{**shown, "original_name": "fast", "fallback_providers": reordered}]})
    assert resp.status_code == 200, resp.text
    for forbidden in (expanded_secret, "${H1_TEST_REF}", literal_secret):
        assert forbidden not in resp.text
    stored_fbs = _delegation(work)["backends"]["model_map"]["options"][0]["fallback_providers"]
    assert [f["model"] for f in stored_fbs] == ["m-b", "m-c", "m-a"]
    assert stored_fbs[0]["api_key"] == "${H1_TEST_REF}"
    assert stored_fbs[0]["base_url"] == "${H1_TEST_URL}"
    assert stored_fbs[1]["api_key"] == literal_secret

    # Reorder again using the cached PUT response (what Desktop keeps in query cache).
    cached_route = resp.json()["model_map"]["options"][0]
    cached_fbs = cached_route["fallback_providers"]
    resp2 = client.put("/api/delegation/backends/model_map?profile=work",
                       json={"options": [{**cached_route, "original_name": "fast",
                                          "fallback_providers": [cached_fbs[2], cached_fbs[1], cached_fbs[0]]}]})
    assert resp2.status_code == 200, resp2.text
    stored_fbs = _delegation(work)["backends"]["model_map"]["options"][0]["fallback_providers"]
    assert [f["model"] for f in stored_fbs] == ["m-a", "m-c", "m-b"]
    assert stored_fbs[1]["api_key"] == literal_secret
    assert stored_fbs[2]["api_key"] == "${H1_TEST_REF}"

    # Remove the row above the keyed rows.
    cached_route = resp2.json()["model_map"]["options"][0]
    cached_fbs = cached_route["fallback_providers"]
    resp3 = client.put("/api/delegation/backends/model_map?profile=work",
                       json={"options": [{**cached_route, "original_name": "fast",
                                          "fallback_providers": [cached_fbs[1], cached_fbs[2]]}]})
    assert resp3.status_code == 200, resp3.text
    stored_fbs = _delegation(work)["backends"]["model_map"]["options"][0]["fallback_providers"]
    assert stored_fbs[0]["api_key"] == literal_secret
    assert stored_fbs[1]["api_key"] == "${H1_TEST_REF}"

    # Clear the chain to [].
    cached_route = resp3.json()["model_map"]["options"][0]
    resp4 = client.put("/api/delegation/backends/model_map?profile=work",
                       json={"options": [{**cached_route, "original_name": "fast", "fallback_providers": []}]})
    assert resp4.status_code == 200, resp4.text
    assert _delegation(work)["backends"]["model_map"]["options"][0]["fallback_providers"] == []


def test_fallback_key_survives_model_change_and_rename_but_never_transplants_across_provider_or_endpoint(
    client, homes, monkeypatch,
):
    """A model-only change and route rename keep the stored fallback api_key; switching provider or base_url
    while sending a redacted preview fails closed with 400 and leaves config.yaml untouched."""
    _root, work = homes
    (work / ".env").write_text("GW_KEY_ONE=synthetic-gw-secret-1111\n", encoding="utf-8")
    monkeypatch.setenv("GW_KEY_ONE", "synthetic-gw-secret-1111")

    _write_work_routes(work, [{
        "name": "fast", "description": "Quick", "provider": "openrouter", "model": "m-fast",
        "fallback_providers": [
            {"provider": "custom", "model": "m-old", "base_url": "https://gw1.example/v1", "api_key": "${GW_KEY_ONE}"},
        ],
    }])

    shown = client.get("/api/delegation/routing?profile=work").json()["model_map"]["options"][0]
    fb = shown["fallback_providers"][0]

    # Model-only change + route rename keeps the stored ${VAR} template.
    resp = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [{
            **shown, "name": "speedy", "original_name": "fast",
            "fallback_providers": [{**fb, "model": "m-new"}],
        }],
    })
    assert resp.status_code == 200, resp.text
    stored_fb = _delegation(work)["backends"]["model_map"]["options"][0]["fallback_providers"][0]
    assert stored_fb["model"] == "m-new"
    assert stored_fb["api_key"] == "${GW_KEY_ONE}"

    # Provider switch with redacted preview fails closed.
    shown = resp.json()["model_map"]["options"][0]
    fb = shown["fallback_providers"][0]
    before = (work / "config.yaml").read_text(encoding="utf-8")
    bad_provider = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [{**shown, "original_name": "speedy",
                     "fallback_providers": [{**fb, "provider": "openai"}]}],
    })
    assert bad_provider.status_code == 400
    assert (work / "config.yaml").read_text(encoding="utf-8") == before

    # Endpoint (base_url) switch with redacted preview fails closed.
    bad_endpoint = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [{**shown, "original_name": "speedy",
                     "fallback_providers": [{**fb, "base_url": "https://gw2.example/v1"}]}],
    })
    assert bad_endpoint.status_code == 400
    assert (work / "config.yaml").read_text(encoding="utf-8") == before

    # Brand-new route submitting a redacted fallback preview fails closed.
    bad_new = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [shown, {
            "name": "brandnew", "description": "New", "provider": "openrouter", "model": "m-x",
            "fallback_providers": [fb],
        }],
    })
    assert bad_new.status_code == 400
    assert (work / "config.yaml").read_text(encoding="utf-8") == before


@pytest.mark.parametrize(("stored", "picked"), [
    ("custom:Gateway", "gateway"),
    ("gateway", "custom:gateway"),
    ("custom", "custom:box"),
])
def test_fallback_key_survives_re_picking_the_same_provider_under_its_catalog_name(client, homes, stored, picked):
    """The Desktop editor treats `custom:<key>`, `<key>` and a bare `custom` row on the same endpoint as one
    provider and keeps the row's settings; the save keeps its stored key."""
    _root, work = homes
    _write_work_routes(work, [{
        "name": "fast", "description": "Quick", "provider": "openrouter", "model": "m-fast",
        "fallback_providers": [
            {"provider": stored, "model": "m", "base_url": "https://Box.example/v1/", "api_key": "synthetic-box-token-12345678"},
        ],
    }])
    shown = client.get("/api/delegation/routing?profile=work").json()["model_map"]["options"][0]
    fb = shown["fallback_providers"][0]
    resp = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [{**shown, "original_name": "fast",
                     "fallback_providers": [{**fb, "provider": picked, "base_url": "https://box.example/v1"}]}],
    })
    assert resp.status_code == 200, resp.text
    stored_fb = _delegation(work)["backends"]["model_map"]["options"][0]["fallback_providers"][0]
    assert stored_fb["provider"] == picked
    assert stored_fb["api_key"] == "synthetic-box-token-12345678"


def test_an_untouched_hand_written_fallback_without_an_endpoint_keeps_its_key(client, homes):
    _root, work = homes
    _write_work_routes(work, [{
        "name": "fast", "description": "Quick", "provider": "openrouter", "model": "m-fast",
        "fallback_providers": [{"model": "m", "api_key": "synthetic-noep-token-1234"}],
    }])
    shown = client.get("/api/delegation/routing?profile=work").json()["model_map"]["options"][0]
    resp = client.put("/api/delegation/backends/model_map?profile=work",
                      json={"options": [{**shown, "original_name": "fast"}]})
    assert resp.status_code == 200, resp.text
    stored_fb = _delegation(work)["backends"]["model_map"]["options"][0]["fallback_providers"][0]
    assert stored_fb == {"model": "m", "api_key": "synthetic-noep-token-1234"}


def test_duplicate_fallback_endpoints_match_safely_and_fail_closed_when_ambiguous(client, homes, monkeypatch):
    """Duplicate endpoints with distinct models or distinct previews reorder safely; identical stored keys
    dedupe cleanly; truly ambiguous colliding-preview keys fail closed instead of guessing by position."""
    _root, work = homes
    (work / ".env").write_text("K1=synthetic-k1-val\nK2=synthetic-k2-val\n", encoding="utf-8")
    monkeypatch.setenv("K1", "synthetic-k1-val")
    monkeypatch.setenv("K2", "synthetic-k2-val")

    # 1) Same (provider, base_url), different models, short keys that share the same "***" preview.
    _write_work_routes(work, [{
        "name": "fast", "description": "Quick", "provider": "openrouter", "model": "m-fast",
        "fallback_providers": [
            {"provider": "custom", "model": "m1", "base_url": "https://gw.example/v1", "api_key": "${K1}"},
            {"provider": "custom", "model": "m2", "base_url": "https://gw.example/v1", "api_key": "${K2}"},
        ],
    }])
    shown = client.get("/api/delegation/routing?profile=work").json()["model_map"]["options"][0]
    fbs = shown["fallback_providers"]
    assert fbs[0]["api_key"] == fbs[1]["api_key"]  # both collapse to «redacted:***»

    # Reordering keeps the key attached to its original row.
    resp = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [{**shown, "original_name": "fast", "fallback_providers": [fbs[1], fbs[0]]}],
    })
    assert resp.status_code == 200, resp.text
    stored_fbs = _delegation(work)["backends"]["model_map"]["options"][0]["fallback_providers"]
    assert [(f["model"], f["api_key"]) for f in stored_fbs] == [("m2", "${K2}"), ("m1", "${K1}")]

    # The row identity survives a model edit.
    shown = resp.json()["model_map"]["options"][0]
    fbs = shown["fallback_providers"]
    resp = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [{**shown, "original_name": "fast",
                     "fallback_providers": [fbs[0], {**fbs[1], "model": "m3"}]}],
    })
    assert resp.status_code == 200, resp.text
    stored_fbs = _delegation(work)["backends"]["model_map"]["options"][0]["fallback_providers"]
    assert [(f["model"], f["api_key"]) for f in stored_fbs] == [("m2", "${K2}"), ("m3", "${K1}")]

    # Changing BOTH models simultaneously succeeds via server-issued row identity and strips it before saving.
    shown = resp.json()["model_map"]["options"][0]
    fbs = shown["fallback_providers"]
    resp = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [{**shown, "original_name": "fast",
                     "fallback_providers": [{**fbs[0], "model": "m4"}, {**fbs[1], "model": "m5"}]}],
    })
    assert resp.status_code == 200, resp.text
    stored_fbs = _delegation(work)["backends"]["model_map"]["options"][0]["fallback_providers"]
    assert [(f["model"], f["api_key"]) for f in stored_fbs] == [("m4", "${K2}"), ("m5", "${K1}")]
    assert all("_fallback_key_id" not in f for f in stored_fbs)

    # Without row identity, colliding previews at the same endpoint fail closed instead of guessing.
    shown = resp.json()["model_map"]["options"][0]
    fbs = [{k: v for k, v in fb.items() if k != "_fallback_key_id"} for fb in shown["fallback_providers"]]
    before = (work / "config.yaml").read_text(encoding="utf-8")
    ambig = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [{**shown, "original_name": "fast",
                     "fallback_providers": [{**fbs[0], "model": "m6"}, {**fbs[1], "model": "m7"}]}],
    })
    assert ambig.status_code == 400
    assert (work / "config.yaml").read_text(encoding="utf-8") == before

    # 2) Identical (provider, base_url, model) with the SAME raw key succeeds.
    _write_work_routes(work, [{
        "name": "fast", "description": "Quick", "provider": "openrouter", "model": "m-fast",
        "fallback_providers": [
            {"provider": "custom", "model": "m1", "base_url": "https://gw.example/v1", "api_key": "${K1}"},
            {"provider": "custom", "model": "m1", "base_url": "https://gw.example/v1", "api_key": "${K1}"},
        ],
    }])
    shown = client.get("/api/delegation/routing?profile=work").json()["model_map"]["options"][0]
    resp = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [{**shown, "original_name": "fast"}],
    })
    assert resp.status_code == 200, resp.text
    stored_fbs = _delegation(work)["backends"]["model_map"]["options"][0]["fallback_providers"]
    assert [f["api_key"] for f in stored_fbs] == ["${K1}", "${K1}"]

    # 3) Identical (provider, base_url, model) with DIFFERENT keys and DISTINCT previews reorders safely.
    _write_work_routes(work, [{
        "name": "fast", "description": "Quick", "provider": "openrouter", "model": "m-fast",
        "fallback_providers": [
            {"provider": "custom", "model": "m1", "base_url": "https://gw.example/v1",
             "api_key": "synthetic-alpha-token-1111"},
            {"provider": "custom", "model": "m1", "base_url": "https://gw.example/v1",
             "api_key": "synthetic-bravo-token-2222"},
        ],
    }])
    shown = client.get("/api/delegation/routing?profile=work").json()["model_map"]["options"][0]
    fbs = shown["fallback_providers"]
    resp = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [{**shown, "original_name": "fast", "fallback_providers": [fbs[1], fbs[0]]}],
    })
    assert resp.status_code == 200, resp.text
    stored_fbs = _delegation(work)["backends"]["model_map"]["options"][0]["fallback_providers"]
    assert [f["api_key"] for f in stored_fbs] == ["synthetic-bravo-token-2222", "synthetic-alpha-token-1111"]

    # 4) Identical (provider, base_url, model) with DIFFERENT keys and COLLIDING previews:
    #    reorders safely with server-issued row identity, and fails closed if row identity is stripped.
    _write_work_routes(work, [{
        "name": "fast", "description": "Quick", "provider": "openrouter", "model": "m-fast",
        "fallback_providers": [
            {"provider": "custom", "model": "m1", "base_url": "https://gw.example/v1", "api_key": "${K1}"},
            {"provider": "custom", "model": "m1", "base_url": "https://gw.example/v1", "api_key": "${K2}"},
        ],
    }])
    shown = client.get("/api/delegation/routing?profile=work").json()["model_map"]["options"][0]
    fbs = shown["fallback_providers"]
    resp = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [{**shown, "original_name": "fast", "fallback_providers": [fbs[1], fbs[0]]}],
    })
    assert resp.status_code == 200, resp.text
    stored_fbs = _delegation(work)["backends"]["model_map"]["options"][0]["fallback_providers"]
    assert [f["api_key"] for f in stored_fbs] == ["${K2}", "${K1}"]
    assert all("_fallback_key_id" not in f for f in stored_fbs)

    shown = resp.json()["model_map"]["options"][0]
    fbs_no_id = [{k: v for k, v in fb.items() if k != "_fallback_key_id"} for fb in shown["fallback_providers"]]
    before = (work / "config.yaml").read_text(encoding="utf-8")
    ambig_dup = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [{**shown, "original_name": "fast", "fallback_providers": [fbs_no_id[1], fbs_no_id[0]]}],
    })
    assert ambig_dup.status_code == 400
    assert (work / "config.yaml").read_text(encoding="utf-8") == before


def test_deleting_colliding_fallback_and_editing_remaining_model_keeps_original_key(client, homes, monkeypatch):
    """Deleting a same-endpoint colliding-preview row and renaming the remaining row's model to the deleted
    row's model must keep the surviving row's original key (never transplant the deleted row's key), strip
    the opaque row identity before saving, and fail closed when row identity is missing, forged, or reused."""
    _root, work = homes
    (work / ".env").write_text("K1=synthetic-k1-val\nK2=synthetic-k2-val\n", encoding="utf-8")
    monkeypatch.setenv("K1", "synthetic-k1-val")
    monkeypatch.setenv("K2", "synthetic-k2-val")

    _write_work_routes(work, [{
        "name": "fast", "description": "Quick", "provider": "openrouter", "model": "m-fast",
        "fallback_providers": [
            {"provider": "custom", "model": "m1", "base_url": "https://gw.example/v1", "api_key": "${K1}"},
            {"provider": "custom", "model": "m2", "base_url": "https://gw.example/v1", "api_key": "${K2}"},
        ],
    }])
    shown = client.get("/api/delegation/routing?profile=work").json()["model_map"]["options"][0]
    fbs = shown["fallback_providers"]
    assert fbs[0]["api_key"] == fbs[1]["api_key"]
    assert isinstance(fbs[0].get("_fallback_key_id"), str) and fbs[0]["_fallback_key_id"]
    assert isinstance(fbs[1].get("_fallback_key_id"), str) and fbs[1]["_fallback_key_id"]
    assert fbs[0]["_fallback_key_id"] != fbs[1]["_fallback_key_id"]
    for forbidden in ("${K1}", "${K2}", "synthetic-k1-val", "synthetic-k2-val"):
        assert forbidden not in str(shown)

    # Without row identity, deleting row 1 and renaming row 0's model to m2 must fail closed (not copy ${K2}).
    before = (work / "config.yaml").read_text(encoding="utf-8")
    row0_no_id = {k: v for k, v in fbs[0].items() if k != "_fallback_key_id"}
    ambig = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [{**shown, "original_name": "fast",
                     "fallback_providers": [{**row0_no_id, "model": "m2"}]}],
    })
    assert ambig.status_code == 400
    assert (work / "config.yaml").read_text(encoding="utf-8") == before

    # An invalid row ID must not fall back to guessing from the model.
    for invalid in (None, "é", 1):
        invalid_save = client.put("/api/delegation/backends/model_map?profile=work", json={
            "options": [{**shown, "fallback_providers": [{**fbs[0], "_fallback_key_id": invalid}]}],
        })
        assert invalid_save.status_code == 400
        assert (work / "config.yaml").read_text(encoding="utf-8") == before

    # Forged / unknown row identity fails closed.
    forged = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [{**shown, "original_name": "fast",
                     "fallback_providers": [{**fbs[0], "_fallback_key_id": "forged-token", "model": "m2"}]}],
    })
    assert forged.status_code == 400
    assert (work / "config.yaml").read_text(encoding="utf-8") == before

    # Duplicating the same row identity across two rows fails closed.
    duped = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [{**shown, "original_name": "fast",
                     "fallback_providers": [fbs[0], {**fbs[0], "model": "m2"}]}],
    })
    assert duped.status_code == 400
    assert (work / "config.yaml").read_text(encoding="utf-8") == before

    # With server-issued row identity, deleting row 1 (m2/${K2}) and editing row 0 (m1 -> m2) keeps ${K1}.
    resp = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [{**shown, "original_name": "fast",
                     "fallback_providers": [{**fbs[0], "model": "m2"}]}],
    })
    assert resp.status_code == 200, resp.text
    stored_fbs = _delegation(work)["backends"]["model_map"]["options"][0]["fallback_providers"]
    assert stored_fbs == [{
        "provider": "custom", "model": "m2", "base_url": "https://gw.example/v1", "api_key": "${K1}",
    }]


def test_unkeyed_fallback_keeps_its_endpoint_template_after_removal_and_model_edit(client, homes):
    _, work = homes
    (work / ".env").write_text("FIRST_URL=https://gw.example/v1\nSECOND_URL=https://gw.example/v1\n", encoding="utf-8")
    _write_work_routes(work, [{
        "name": "fast", "description": "Quick", "provider": "openrouter", "model": "main",
        "fallback_providers": [
            {"provider": "local", "model": "a", "base_url": "${FIRST_URL}"},
            {"provider": "local", "model": "b", "base_url": "${SECOND_URL}"},
        ],
    }])
    block = client.get("/api/delegation/routing?profile=work").json()["model_map"]
    rows = block["options"][0]["fallback_providers"]
    assert rows[1]["base_url"] == "https://gw.example/v1"
    rows.pop(0)
    rows[0]["model"] = "new"
    response = client.put("/api/delegation/backends/model_map?profile=work", json=block)
    assert response.status_code == 200, response.text
    saved = _delegation(work)["backends"]["model_map"]["options"][0]
    assert saved["fallback_providers"] == [
        {"provider": "local", "model": "new", "base_url": "${SECOND_URL}"},
    ]


def test_env_referenced_effort_and_tier_display_effectively_allow_unrelated_edits_and_preserve_raw_refs(
    client, homes, monkeypatch,
):
    """Valid ${VAR} references in reasoning_effort/service_tier/base_url display their effective values,
    allow unrelated edits without 400, preserve unedited raw templates on disk (including across renames),
    write edited values literally, and still reject invalid or unresolved references."""
    from hermes_cli.web_routers._common import is_redacted_credential_preview

    _root, work = homes
    route_secret = "synthetic-route-secret-4242"
    (work / ".env").write_text(
        f"TEST_EFFORT=low\nTEST_TIER=fast\nTEST_ROUTE_URL=https://route.example/v1\nTEST_ROUTE_KEY={route_secret}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TEST_EFFORT", "low")
    monkeypatch.setenv("TEST_TIER", "fast")
    monkeypatch.setenv("TEST_ROUTE_URL", "https://route.example/v1")
    monkeypatch.setenv("TEST_ROUTE_KEY", route_secret)

    _write_work_routes(work, [
        {
            "name": "fast", "description": "Quick", "provider": "openrouter", "model": "m-fast",
            "base_url": "${TEST_ROUTE_URL}", "api_key": "${TEST_ROUTE_KEY}",
            "reasoning_effort": "${TEST_EFFORT}", "service_tier": "${TEST_TIER}",
        },
        {"name": "deep", "description": "Careful", "provider": "anthropic", "model": "m-deep"},
    ], default="fast")

    shown = client.get("/api/delegation/routing?profile=work").json()["model_map"]
    shown_fast, shown_deep = shown["options"]
    assert shown_fast["reasoning_effort"] == "low"
    assert shown_fast["service_tier"] == "fast"
    assert shown_fast["base_url"] == "https://route.example/v1"
    assert is_redacted_credential_preview(shown_fast["api_key"])
    for forbidden in (route_secret, "${TEST_ROUTE_KEY}"):
        assert forbidden not in str(shown)

    # Unrelated description edit on another route + rename of the templated route succeeds and keeps raw refs.
    resp = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [
            {**shown_fast, "name": "speedy", "original_name": "fast"},
            {**shown_deep, "original_name": "deep", "description": "Careful v2"},
        ],
        "default": "speedy",
    })
    assert resp.status_code == 200, resp.text
    for forbidden in (route_secret, "${TEST_ROUTE_KEY}"):
        assert forbidden not in resp.text
    resp_fast = resp.json()["model_map"]["options"][0]
    assert resp_fast["reasoning_effort"] == "low"
    assert resp_fast["service_tier"] == "fast"
    assert resp_fast["base_url"] == "https://route.example/v1"

    stored_opts = _delegation(work)["backends"]["model_map"]["options"]
    assert stored_opts[0]["reasoning_effort"] == "${TEST_EFFORT}"
    assert stored_opts[0]["service_tier"] == "${TEST_TIER}"
    assert stored_opts[0]["base_url"] == "${TEST_ROUTE_URL}"
    assert stored_opts[0]["api_key"] == "${TEST_ROUTE_KEY}"
    assert stored_opts[1]["description"] == "Careful v2"

    # Editing reasoning_effort overwrites only that field; untouched service_tier keeps its raw template.
    resp2 = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [
            {**resp_fast, "original_name": "speedy", "reasoning_effort": "high"},
            resp.json()["model_map"]["options"][1],
        ],
        "default": "speedy",
    })
    assert resp2.status_code == 200, resp2.text
    stored_opts = _delegation(work)["backends"]["model_map"]["options"]
    assert stored_opts[0]["reasoning_effort"] == "high"
    assert stored_opts[0]["service_tier"] == "${TEST_TIER}"

    # Direct raw valid ref is accepted; invalid or unresolved env refs are rejected with 400.
    before = (work / "config.yaml").read_text(encoding="utf-8")
    monkeypatch.setenv("BAD_TIER", "warp")
    for bad_fields in (
        {"reasoning_effort": "${UNSET_EFFORT_VAR}"},
        {"service_tier": "${BAD_TIER}"},
    ):
        bad = client.put("/api/delegation/backends/model_map?profile=work", json={
            "options": [{**resp2.json()["model_map"]["options"][0], "original_name": "speedy", **bad_fields}],
        })
        assert bad.status_code == 400
        assert (work / "config.yaml").read_text(encoding="utf-8") == before

    direct_raw = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [{**resp2.json()["model_map"]["options"][0], "original_name": "speedy",
                     "reasoning_effort": "${TEST_EFFORT}"}],
    })
    assert direct_raw.status_code == 200, direct_raw.text
    assert _delegation(work)["backends"]["model_map"]["options"][0]["reasoning_effort"] == "${TEST_EFFORT}"


def test_managed_default_override_is_displayed_and_not_persisted_to_user_config(
    client, homes, tmp_path, monkeypatch,
):
    """A managed ``delegation.backends.model_map.default`` override is shown on GET/PUT responses
    while saving user route edits never persists the managed default into user config.yaml."""
    from hermes_cli import managed_scope

    _root, work = homes
    managed_dir = tmp_path / "managed"
    managed_dir.mkdir()
    (managed_dir / "config.yaml").write_text(yaml.safe_dump({
        "delegation": {"backends": {"model_map": {"default": "fast"}}},
    }), encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed_dir))
    managed_scope.invalidate_managed_cache()
    try:
        shown = client.get("/api/delegation/routing?profile=work").json()["model_map"]
        assert shown["default"] == "fast"
        assert [o["name"] for o in shown["options"]] == ["fast", "deep"]

        resp = client.put("/api/delegation/backends/model_map?profile=work", json={
            "options": [
                {**shown["options"][0], "original_name": "fast"},
                {**shown["options"][1], "original_name": "deep", "description": "Careful v2"},
            ],
            "default": shown["default"],
        })
        assert resp.status_code == 200, resp.text
        assert resp.json()["model_map"]["default"] == "fast"

        stored_block = _delegation(work)["backends"]["model_map"]
        assert stored_block["options"][1]["description"] == "Careful v2"
        assert "default" not in stored_block
    finally:
        managed_scope.invalidate_managed_cache()


def test_managed_full_model_map_override_is_masked_from_raw_templates_and_never_persisted(
    client, homes, tmp_path, monkeypatch,
):
    """A full managed ``delegation.backends.model_map`` override displays effective routes, masks keys
    from raw managed templates (never touching expanded secrets), and never persists managed values or
    empty backend stubs into user config.yaml."""
    from hermes_cli import managed_scope
    from hermes_cli.web_routers._common import redacted_credential_preview

    _root, work = homes
    route_secret = "synthetic-corp-route-secret-7777"
    fb_secret = "synthetic-corp-fb-secret-8888"
    monkeypatch.setenv("CORP_ROUTE_KEY", route_secret)
    monkeypatch.setenv("CORP_FB_KEY", fb_secret)
    monkeypatch.setenv("CORP_FB_URL", "https://corp.example/v1")

    managed_dir = tmp_path / "managed-full"
    managed_dir.mkdir()
    (managed_dir / ".env").write_text(
        f"CORP_ROUTE_KEY={route_secret}\nCORP_FB_KEY={fb_secret}\nCORP_FB_URL=https://corp.example/v1\n",
        encoding="utf-8",
    )
    (managed_dir / "config.yaml").write_text(yaml.safe_dump({
        "delegation": {"backends": {"model_map": {
            "options": [{
                "name": "corp", "description": "Managed corp route",
                "provider": "openrouter", "model": "m-corp",
                "api_key": "${CORP_ROUTE_KEY}",
                "fallback_providers": [{
                    "provider": "custom", "model": "m-corp-fb",
                    "base_url": "${CORP_FB_URL}", "api_key": "${CORP_FB_KEY}",
                }],
            }],
            "default": "corp",
        }}},
    }), encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed_dir))
    managed_scope.invalidate_managed_cache()
    try:
        # 1) User config has no delegation.backends at all.
        (work / "config.yaml").write_text(yaml.safe_dump({
            "plugins": {"enabled": ["routes"]},
            "delegation": {"backend": "model_map"},
        }), encoding="utf-8")

        shown = client.get("/api/delegation/routing?profile=work").json()["model_map"]
        assert shown["default"] == "corp"
        assert [o["name"] for o in shown["options"]] == ["corp"]
        corp = shown["options"][0]
        fb = corp["fallback_providers"][0]
        assert fb["base_url"] == "https://corp.example/v1"
        assert corp["api_key"] == redacted_credential_preview("${CORP_ROUTE_KEY}")
        assert fb["api_key"] == redacted_credential_preview("${CORP_FB_KEY}")
        for forbidden in (route_secret, fb_secret, "${CORP_ROUTE_KEY}", "${CORP_FB_KEY}"):
            assert forbidden not in str(shown)

        resp = client.put("/api/delegation/backends/model_map?profile=work", json={
            "options": [{**corp, "original_name": "corp"}],
            "default": shown["default"],
        })
        assert resp.status_code == 200, resp.text
        for forbidden in (route_secret, fb_secret, "${CORP_ROUTE_KEY}", "${CORP_FB_KEY}"):
            assert forbidden not in resp.text
        assert resp.json()["model_map"]["default"] == "corp"
        assert resp.json()["model_map"]["options"][0]["api_key"] == redacted_credential_preview("${CORP_ROUTE_KEY}")
        assert "backends" not in _delegation(work)

        # 2) User config has a shadowed model_map; full managed override still wins and leaves no empty stub.
        _write_work_routes(work, [
            {"name": "fast", "description": "Quick", "provider": "openrouter", "model": "m-fast"},
        ], default="fast")
        resp2 = client.put("/api/delegation/backends/model_map?profile=work", json={
            "options": [{**resp.json()["model_map"]["options"][0], "original_name": "corp"}],
            "default": "corp",
        })
        assert resp2.status_code == 200, resp2.text
        assert "backends" not in _delegation(work)
    finally:
        managed_scope.invalidate_managed_cache()


def test_single_mapping_fallback_normalizes_on_read_preserves_shape_on_untouched_save_and_handles_edits(
    client, homes, monkeypatch,
):
    """A hand-written single-mapping ``fallback_providers`` normalizes to one list row on GET, keeps its
    original mapping shape and raw ``${VAR}`` templates/extra keys on untouched saves, preserves keys and
    templates on partial edits, saves ``[]`` when cleared, and leaves absent routes absent."""
    from hermes_cli.web_routers._common import is_redacted_credential_preview

    _root, work = homes
    fb_secret = "synthetic-f7-mapping-secret-5050"
    (work / ".env").write_text(
        f"F7_FB_PROVIDER=custom\nF7_FB_URL=https://f7.example/v1\nF7_FB_KEY={fb_secret}\n"
        "F7_LOCAL_URL=https://local-f7.example/v1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("F7_FB_PROVIDER", "custom")
    monkeypatch.setenv("F7_FB_URL", "https://f7.example/v1")
    monkeypatch.setenv("F7_FB_KEY", fb_secret)
    monkeypatch.setenv("F7_LOCAL_URL", "https://local-f7.example/v1")

    keyed_mapping = {
        "provider": "${F7_FB_PROVIDER}",
        "model": "m-fb-1",
        "base_url": "${F7_FB_URL}",
        "api_key": "${F7_FB_KEY}",
        "transport": "responses",
    }
    unkeyed_mapping = {
        "provider": "local",
        "model": "m-local-1",
        "base_url": "${F7_LOCAL_URL}",
        "extra_note": "keep-me",
    }
    _write_work_routes(work, [
        {
            "name": "fast", "description": "Quick", "provider": "openrouter", "model": "m-fast",
            "fallback_providers": keyed_mapping,
        },
        {
            "name": "local_route", "description": "Local", "provider": "openrouter", "model": "m-main",
            "fallback_providers": unkeyed_mapping,
        },
        {"name": "plain", "description": "Plain", "provider": "anthropic", "model": "m-plain"},
    ], default="fast")

    # 1) GET normalizes valid single mappings to 1-element lists, redacts keys, keeps extra fields & absence.
    shown = client.get("/api/delegation/routing?profile=work").json()["model_map"]
    for forbidden in (fb_secret, "${F7_FB_KEY}"):
        assert forbidden not in str(shown)
    shown_fast, shown_local, shown_plain = shown["options"]
    assert isinstance(shown_fast["fallback_providers"], list) and len(shown_fast["fallback_providers"]) == 1
    assert shown_fast["fallback_providers"][0]["provider"] == "custom"
    assert shown_fast["fallback_providers"][0]["model"] == "m-fb-1"
    assert shown_fast["fallback_providers"][0]["base_url"] == "https://f7.example/v1"
    assert shown_fast["fallback_providers"][0]["transport"] == "responses"
    assert is_redacted_credential_preview(shown_fast["fallback_providers"][0]["api_key"])
    assert isinstance(shown_local["fallback_providers"], list) and len(shown_local["fallback_providers"]) == 1
    assert shown_local["fallback_providers"][0]["base_url"] == "https://local-f7.example/v1"
    assert shown_local["fallback_providers"][0]["extra_note"] == "keep-me"
    assert "fallback_providers" not in shown_plain

    # 2) Untouched save (unrelated description edit + rename) preserves original single-mapping dict shape.
    resp = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [
            {**shown_fast, "name": "speedy", "original_name": "fast", "description": "Quick v2"},
            {**shown_local, "original_name": "local_route", "description": "Local v2"},
            {**shown_plain, "original_name": "plain"},
        ],
        "default": "speedy",
    })
    assert resp.status_code == 200, resp.text
    for forbidden in (fb_secret, "${F7_FB_KEY}"):
        assert forbidden not in resp.text
    stored_opts = _delegation(work)["backends"]["model_map"]["options"]
    assert stored_opts[0]["fallback_providers"] == keyed_mapping
    assert stored_opts[1]["fallback_providers"] == unkeyed_mapping
    assert "fallback_providers" not in stored_opts[2]

    # 3) Partial edit on the fallback row (model change) keeps key, templates and extra fields in list form.
    cached_fast, cached_local, cached_plain = resp.json()["model_map"]["options"]
    resp2 = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [
            {
                **cached_fast, "original_name": "speedy",
                "fallback_providers": [{**cached_fast["fallback_providers"][0], "model": "m-fb-2"}],
            },
            {
                **cached_local, "original_name": "local_route",
                "fallback_providers": [{**cached_local["fallback_providers"][0], "model": "m-local-2"}],
            },
            cached_plain,
        ],
        "default": "speedy",
    })
    assert resp2.status_code == 200, resp2.text
    stored_opts = _delegation(work)["backends"]["model_map"]["options"]
    assert stored_opts[0]["fallback_providers"] == [{**keyed_mapping, "model": "m-fb-2"}]
    assert stored_opts[1]["fallback_providers"] == [{**unkeyed_mapping, "model": "m-local-2"}]
    assert "fallback_providers" not in stored_opts[2]

    # 4) Removing the last row from a stored single-mapping route writes explicit [].
    _write_work_routes(work, [
        {
            "name": "speedy", "description": "Quick", "provider": "openrouter", "model": "m-fast",
            "fallback_providers": keyed_mapping,
        },
    ], default="speedy")
    shown_again = client.get("/api/delegation/routing?profile=work").json()["model_map"]["options"][0]
    resp3 = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [{**shown_again, "original_name": "speedy", "fallback_providers": []}],
        "default": "speedy",
    })
    assert resp3.status_code == 200, resp3.text
    assert _delegation(work)["backends"]["model_map"]["options"][0]["fallback_providers"] == []


def test_single_mapping_fallback_legacy_dict_put_and_non_valid_mapping(client, homes, monkeypatch):
    """A legacy client submitting a mapping directly on PUT keeps its key/templates instead of dropping
    the fallback, fails closed on endpoint mismatch, and blank/incomplete mappings are not wrapped."""
    _root, work = homes
    fb_secret = "synthetic-f7-legacy-secret-6060"
    (work / ".env").write_text(
        f"F7_LEG_URL=https://legacy.example/v1\nF7_LEG_KEY={fb_secret}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("F7_LEG_URL", "https://legacy.example/v1")
    monkeypatch.setenv("F7_LEG_KEY", fb_secret)

    raw_mapping = {
        "provider": "custom", "model": "m-leg-1", "base_url": "${F7_LEG_URL}", "api_key": "${F7_LEG_KEY}",
    }
    _write_work_routes(work, [
        {
            "name": "fast", "description": "Quick", "provider": "openrouter", "model": "m-fast",
            "fallback_providers": raw_mapping,
        },
        {
            "name": "empty_map", "description": "Empty", "provider": "openrouter", "model": "m-e",
            "fallback_providers": {},
        },
        {
            "name": "partial_map", "description": "Partial", "provider": "openrouter", "model": "m-p",
            "fallback_providers": {"provider": "openai"},
        },
    ], default="fast")

    shown = client.get("/api/delegation/routing?profile=work").json()["model_map"]["options"]
    shown_fast, shown_empty, shown_partial = shown
    assert shown_empty["fallback_providers"] == {}
    assert shown_partial["fallback_providers"] == {"provider": "openai"}

    # Legacy client sends fallback_providers back as a single dict (without _fallback_key_id).
    legacy_fb = {k: v for k, v in shown_fast["fallback_providers"][0].items() if k != "_fallback_key_id"}
    resp = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [
            {**shown_fast, "original_name": "fast", "fallback_providers": legacy_fb},
            {**shown_empty, "original_name": "empty_map"},
            {**shown_partial, "original_name": "partial_map"},
        ],
        "default": "fast",
    })
    assert resp.status_code == 200, resp.text
    stored_opts = _delegation(work)["backends"]["model_map"]["options"]
    assert stored_opts[0]["fallback_providers"] == raw_mapping
    assert stored_opts[1]["fallback_providers"] == {}
    assert stored_opts[2]["fallback_providers"] == {"provider": "openai"}

    # Legacy client editing model via dict preserves key/template and does not drop fallback_providers.
    resp2 = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [
            {**shown_fast, "original_name": "fast", "fallback_providers": {**legacy_fb, "model": "m-leg-2"}},
        ],
        "default": "fast",
    })
    assert resp2.status_code == 200, resp2.text
    assert _delegation(work)["backends"]["model_map"]["options"][0]["fallback_providers"] == [
        {**raw_mapping, "model": "m-leg-2"},
    ]

    # Legacy client switching endpoint with redacted preview still fails closed (400).
    before = (work / "config.yaml").read_text(encoding="utf-8")
    bad = client.put("/api/delegation/backends/model_map?profile=work", json={
        "options": [
            {
                **shown_fast, "original_name": "fast",
                "fallback_providers": {**legacy_fb, "base_url": "https://other.example/v1"},
            },
        ],
        "default": "fast",
    })
    assert bad.status_code == 400
    assert (work / "config.yaml").read_text(encoding="utf-8") == before
