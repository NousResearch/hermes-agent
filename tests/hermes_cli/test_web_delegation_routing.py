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


def test_device_links_need_two_matching_grants_and_can_be_revoked(client, homes, tmp_path, monkeypatch):
    from agent.subagents.cluster.policy import membership
    from hermes_cli.web_server_profiles import _config_profile_scope
    from tests.agent.subagents.test_subagent_worktree import _make_repo

    base = "/api/delegation/devices"
    directory = _make_repo(tmp_path)
    common = {"project": "example", "root": str(directory), "terminal": False, "url": "http://127.0.0.1:1234"}
    left = dict(common, name="west", peer="east")
    right = dict(common, name="east", peer="west")
    work = "?profile=work"
    launch = "?profile=default"
    assert client.post(base + "/offer" + work, json=dict(left, url="http://untrusted.example")).status_code == 400
    a = client.post(base + "/offer" + work, json=left).json()["code"]
    assert not client.get(base + launch).json()["devices"]
    with _config_profile_scope("work"):
        assert membership() is None
    assert client.post(base + "/link" + work, json={"code": a, "other": a}).status_code == 400
    different = client.post(base + "/offer" + launch, json=dict(right, terminal=True)).json()["code"]
    assert client.post(base + "/link" + work, json={"code": a, "other": different}).status_code == 400
    b = client.post(base + "/offer" + launch, json=right).json()["code"]
    assert client.post(base + "/link" + launch, json={"code": different, "other": a}).status_code == 400
    for owner, mine, other in ((launch, b, a), (work, a, b)):
        payload = {"code": mine, "other": other}
        assert client.post(base + "/link" + owner, json=payload).status_code == 200
        assert client.post(base + "/link" + owner, json=payload).status_code == 400
        state = client.get(base + owner).json()["devices"]
        assert len(state) == 1 and state[0]["linked"]
        assert set(state[0]) == {*common, "name", "peer", "linked", "code", "expires"}
    with _config_profile_scope("default"):
        east = membership()
    with _config_profile_scope("work"):
        west = membership()
    assert east is not None and west is not None
    assert east.peers["west"].key == west.peers["east"].key and west.toolsets == ("file",)
    monkeypatch.setenv("HERMES_MANAGED", "nixos")
    assert client.get(base + work).json()["blocked"] is True
    with _config_profile_scope("work"):
        assert membership() is None
    assert client.post(base + "/remove" + work, json={"code": a}).status_code == 200
    monkeypatch.delenv("HERMES_MANAGED")
    with _config_profile_scope("work"):
        assert membership() is None
    assert not client.get(base + work).json()["devices"]
    assert client.get(base + launch).json()["devices"][0]["linked"]


def test_join_creates_a_reply_only_for_the_reviewed_grant(client, homes, tmp_path):
    from agent.subagents.cluster.policy import membership
    from hermes_cli.web_server_profiles import _config_profile_scope
    from tests.agent.subagents.test_subagent_worktree import _make_repo

    base = "/api/delegation/devices"
    root = str(_make_repo(tmp_path))
    left = dict(name="spark-0", peer="spark-1", project="demo", root=root, terminal=True, url="https://right.example")
    invitation = client.post(base + "/offer?profile=work", json=left).json()["code"]
    right = dict(left, name="spark-1", peer="spark-0", url="https://left.example", invitation=invitation)
    join = base + "/offer?profile=default"
    for change in ({"terminal": False}, {"project": "other"}, {"url": ""}, {"invitation": "invalid"}):
        assert client.post(join, json=right | change).status_code == 400
        assert not client.get(base + "?profile=default").json()["devices"]
    answer = client.post(join, json=right)
    assert answer.status_code == 200
    assert set(answer.json()) == {"code"}
    reply = answer.json()["code"]
    assert root not in reply and "left.example" not in reply
    with _config_profile_scope("default"):
        joined = membership()
        assert joined is not None
        assert joined.peers["spark-0"].url == right["url"]
    with _config_profile_scope("work"):
        assert membership() is None
    assert client.post(join, json=right).status_code == 400
    finish = {"code": invitation, "other": reply}
    assert client.post(base + "/link?profile=work", json=finish).status_code == 200
    with _config_profile_scope("work"):
        finished = membership()
        assert finished is not None
        assert finished.peers["spark-1"].key == joined.peers["spark-0"].key


def test_device_project_suggestion_belongs_to_the_settings_owner(client, homes, tmp_path):
    from hermes_cli import projects_db
    from hermes_cli.web_server_profiles import _config_profile_scope

    root = str(tmp_path / "checkout")
    with _config_profile_scope("work"), projects_db.connect_closing() as db:
        project = projects_db.create_project(db, name="My project", primary_path=root)
        projects_db.set_active(db, project)
    base = "/api/delegation/devices?profile="
    assert client.get(base + "work").json().get("suggestion") == {"project": "my-project", "root": root}
    assert not client.get(base + "default").json().get("suggestion")


def test_expired_or_misdirected_offers_never_grant_access(client, monkeypatch, tmp_path):
    from types import SimpleNamespace

    from agent import secret_scope
    from agent.subagents.cluster import store
    from tests.agent.subagents.test_subagent_worktree import _make_repo

    base = "/api/delegation/devices"
    grant = {"name": "west", "peer": "east", "project": "demo", "root": str(_make_repo(tmp_path)),
             "terminal": False, "url": "https://east.example"}
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", True)
    assert client.post(base + "/offer", json=grant).status_code == 400
    invite = client.post(base + "/offer?profile=work", json=grant).json()["code"]
    monkeypatch.setattr(store, "time", SimpleNamespace(time=lambda: int(invite.split(".")[-2]) + 1))
    assert client.get(base + "?profile=work").json()["devices"] == []
    assert client.post(base + "/link?profile=work", json={"code": invite, "other": invite}).status_code == 400


DEVICES = "/api/delegation/devices"


@pytest.fixture
def machines(homes):
    from fastapi import FastAPI

    from hermes_cli import web_server
    from hermes_cli.web_routers import devices

    app = FastAPI()
    app.state.ui_surface = "webapp"
    app.include_router(devices.router)
    with TestClient(app) as client:
        client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
        yield client


def test_saved_machine_alone_never_enables_delegation(machines, homes, tmp_path):
    from agent.subagents.cluster.policy import membership, project_revision
    from hermes_cli import gateway_connections, projects_db
    from hermes_cli.web_server_profiles import _config_profile_scope
    from tests.agent.subagents.test_subagent_worktree import _make_repo

    root = _make_repo(tmp_path)
    peer, _ = gateway_connections.save_connection({
        "kind": "remote", "label": "Lab", "url": "https://lab.example", "token": SECRET,
    })
    with _config_profile_scope("work"), projects_db.connect_closing() as db:
        projects_db.set_active(db, projects_db.create_project(db, name="First app", primary_path=str(root)))
        assert membership() is None
    state = machines.get(DEVICES + "?profile=work")
    assert state.status_code == 200 and SECRET not in state.text and "lab.example" not in state.text
    data = state.json()
    assert data["connections"] == []  # named profiles cannot borrow the machine registry
    assert data["projects"] == [{"root": str(root), "project": "first-app", "revision": project_revision(root)}]
    assert data["requests"] == [] and not data["balance"]
    owner = machines.get(DEVICES + "?profile=default").json()
    assert not owner["projects"] and owner["connections"] == [{"id": peer["id"], "name": "Lab"}]
    body = {"root": str(root), "connectionId": peer["id"], "url": "https://other.example", "terminal": False}
    assert machines.post(DEVICES + "/request?profile=default", json=body).status_code == 422
    del body["url"]
    assert machines.post(DEVICES + "/request?profile=work", json=body).status_code == 400


def test_automatic_distribution_is_an_independent_profile_preference(machines, homes, monkeypatch):
    launch, work = homes
    url = DEVICES + "/balance?profile=work"
    before = _delegation(work)
    assert machines.post(url, json={"enabled": True}).status_code == 200
    assert machines.get(DEVICES + "?profile=work").json()["balance"] is True
    assert _delegation(work) == dict(before, balance_linked_devices=True)
    assert "balance_linked_devices" not in _delegation(launch)
    assert machines.post(url, json={"enabled": "no"}).status_code == 422
    assert machines.post(url, json={"enabled": False}).json() == {"balance": False}
    monkeypatch.setenv("HERMES_MANAGED", "nixos")
    assert machines.post(url, json={"enabled": True}).status_code == 409
    assert _delegation(work)["balance_linked_devices"] is False


def test_saved_credential_cannot_approve_its_own_request(machines, monkeypatch):
    from hermes_cli import web_server

    remote = "provisioned-test-gateway"
    monkeypatch.setattr(machines.app.state, "provisioned_session_token", remote, raising=False)
    headers = {web_server._SESSION_HEADER_NAME: remote}
    assert machines.post(DEVICES + "/exchange?profile=default", headers=headers,
                         json={"action": "info"}).status_code == 200
    assert machines.post(DEVICES + "/approve?profile=default", headers=headers, json={
        "id": "a" * 64, "root": "/", "terminal": False,
    }).status_code == 403
    assert machines.post(DEVICES + "/balance?profile=default", headers=headers,
                         json={"enabled": True}).status_code == 403
    assert machines.post(DEVICES + "/link?profile=default", headers=headers,
                         json={"code": "a", "other": "b"}).status_code == 403
    assert machines.get(DEVICES + "?profile=default", headers=headers).json().get("connections") == []
    assert machines.post(DEVICES + "/exchange?profile=work", headers=headers,
                         json={"action": "info"}).status_code == 400


def test_saved_link_requires_specific_approval_and_is_directional(machines, homes, tmp_path, monkeypatch):
    from contextlib import contextmanager

    from agent.subagents.cluster import saved, transport
    from agent.subagents.cluster.policy import membership
    from hermes_cli import gateway_connections, profiles
    from hermes_cli.web_server_profiles import _config_profile_scope
    from hermes_constants import get_hermes_home
    from tests.agent.subagents.test_subagent_worktree import _make_repo

    west, _ = homes
    east = tmp_path / "east"
    east.mkdir()
    (east / "config.yaml").write_text("{}", encoding="utf-8")

    @contextmanager
    def on(host):
        # Two machines, each with its own default home. Don't share credentials across profiles.
        with monkeypatch.context() as local:
            local.setattr(profiles, "_get_default_hermes_home", lambda: host)
            yield

    monkeypatch.setattr(saved, "machine_name", lambda: "west" if get_hermes_home() == west else "east")
    repo = _make_repo(tmp_path)
    peer, _ = gateway_connections.save_connection({
        "kind": "remote", "label": "East", "url": "https://east.example", "token": SECRET,
    })

    def post(action, data, host=west):
        with on(host):
            return machines.post(f"{DEVICES}/{action}?profile=default", json=data)

    def state(host):
        with on(host):
            res = machines.get(f"{DEVICES}?profile=default")
        assert res.status_code == 200 and "H1." not in res.text and SECRET not in res.text
        return res.json()["requests"]

    def forward(client, connection_id, fingerprint, method, path, body, headers):
        assert connection_id == peer["id"] and fingerprint == transport.fingerprint(connection_id)
        assert str(repo).encode() not in body
        with on(east):
            return machines.request(method, f"{DEVICES}/{path}?profile=default", headers=headers, content=body)

    monkeypatch.setattr(transport, "send", forward)
    request = {"root": str(repo), "connectionId": peer["id"], "terminal": True}
    key = post("request", request).json()
    assert set(key) == {"id"}
    assert state(west)[0]["peer"] == "east"
    incoming, = state(east)
    assert incoming["direction"] == "incoming" and incoming["id"] == key["id"]
    assert incoming["peer"] == "west" and incoming["root"] == ""
    assert post("exchange", dict(key, action="withdraw", proof="0" * 64), east).status_code == 400
    assert post("refresh", key).json() == {"status": "pending"}
    with on(east), _config_profile_scope("default"):
        assert membership(incoming=True) is None
    approval = dict(key, root=str(repo), terminal=True)
    assert post("approve", approval).status_code == 400
    assert post("approve", dict(approval, terminal=False), east).status_code == 400
    (repo / "draft").touch()
    assert post("approve", approval, east).status_code == 400
    (repo / "draft").unlink()
    assert post("approve", approval, east).json() == {"status": "linked"}
    assert post("approve", approval, east).status_code == 400
    with _config_profile_scope("default"):
        assert membership() is None  # no sender authority before signed confirmation
    assert post("refresh", key).json() == {"status": "ready"}
    with on(east), _config_profile_scope("default"):
        assert membership() is None
        receive = membership(incoming=True).peers["west"]
        assert receive.accept and not receive.url
    with _config_profile_scope("default"):
        assert membership(incoming=True) is None
        send = membership().outgoing["east"]
        assert not send.accept and send.saved and send.key == receive.key
    assert post("dismiss", key, east).json() == {"removed": True}
    assert post("refresh", key).json() == {"status": "denied"}
    with _config_profile_scope("default"):
        assert membership() is None
    assert not state(east) and state(west)[0]["status"] == "denied"
    assert post("dismiss", key).is_success
    second = post("request", dict(request, terminal=False)).json()
    assert second != key
    assert post("dismiss", second).is_success
    assert not state(east) and not state(west)


def test_pending_request_expires_without_creating_a_grant(machines, homes, monkeypatch):
    import hashlib
    import time
    from types import SimpleNamespace

    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

    from agent.subagents.cluster import pairing, saved, store
    from agent.subagents.cluster.policy import membership

    monkeypatch.setattr(saved, "machine_name", lambda: "east")
    expires = int(time.time()) + 600
    public = X25519PrivateKey.generate().public_key().public_bytes_raw()
    code = pairing._code("west", "east", "demo", False, expires, public)
    endpoint = DEVICES + "/exchange?profile=default"
    body = {"action": "offer", "code": code, "revision": "a" * 40, "commitment": hashlib.sha256(b"test").hexdigest()}
    request = machines.post(endpoint, json=body).json()
    assert set(request) == {"id"} and machines.post(endpoint, json=body).json() == request
    assert machines.post(endpoint, json=dict(request, action="status")).json() == {"status": "pending"}
    monkeypatch.setattr(store, "time", SimpleNamespace(time=lambda: expires))
    assert machines.post(endpoint, json=dict(request, action="status")).json() == {"status": "denied"}
    assert machines.get(DEVICES + "?profile=default").json()["requests"] == []
    assert membership(incoming=True) is None
