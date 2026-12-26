"""Dashboard /api/webhooks under gateway multiplexing: secondary profiles served by the shared
host gateway read/write the launch gateway's webhook_subscriptions.json with ``profile`` bound
and return ``/p/<profile>/webhooks/<name>`` URLs, while standalone profiles keep their own store."""

import json

import pytest
import hermes_yaml as yaml


@pytest.fixture
def env(tmp_path, monkeypatch, _isolate_hermes_home):
    from hermes_constants import get_hermes_home
    from hermes_cli import profiles

    launch_home = get_hermes_home()
    profiles_root = launch_home / "profiles"
    support = profiles_root / "nous-support"
    support.mkdir(parents=True, exist_ok=True)
    (support / ".env").write_text("SUPPORT=1\n", encoding="utf-8")
    (support / "config.yaml").write_text(yaml.safe_dump({}), encoding="utf-8")
    (launch_home / "config.yaml").write_text(yaml.safe_dump({
        "platforms": {"webhook": {"enabled": True, "extra": {"host": "127.0.0.1", "port": 8644}}},
    }), encoding="utf-8")

    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: launch_home)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: profiles_root)
    return {"launch": launch_home, "support": support}


@pytest.fixture
def client(env):
    try:
        from starlette.testclient import TestClient
    except ImportError:
        pytest.skip("fastapi/starlette not installed")

    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

    c = TestClient(app)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return c


def test_multiplexed_secondary_profile_writes_host_store_with_profile_prefix(client, env, monkeypatch):
    monkeypatch.setattr("hermes_cli.web_server_gateway._profile_is_multiplexed", lambda p: p == "nous-support")
    monkeypatch.setattr("hermes_cli.web_server_gateway._has_own_gateway", lambda _d: False)

    # Seed a default-owned route in the host gateway store
    r_def = client.post("/api/webhooks", json={"name": "ops-hook", "deliver": "log"})
    assert r_def.status_code == 200
    assert r_def.json()["url"].endswith("/webhooks/ops-hook")
    assert r_def.json()["profile"] == "default"

    # Creating from the secondary profile writes to launch store with profile='nous-support'
    r_sup = client.post("/api/webhooks?profile=nous-support", json={"name": "plain", "deliver": "log"})
    assert r_sup.status_code == 200, r_sup.text
    body = r_sup.json()
    assert body["profile"] == "nous-support"
    assert body["url"].endswith("/p/nous-support/webhooks/plain")

    # Secondary profile's own file was NOT created; launch store has both routes
    assert not (env["support"] / "webhook_subscriptions.json").exists()
    host_subs = json.loads((env["launch"] / "webhook_subscriptions.json").read_text())
    assert host_subs["plain"]["profile"] == "nous-support"
    assert "ops-hook" in host_subs

    # Secondary profile GET sees only its own routes and sees host gateway as enabled
    listed = client.get("/api/webhooks?profile=nous-support").json()
    assert listed["enabled"] is True
    assert [s["name"] for s in listed["subscriptions"]] == ["plain"]
    assert listed["subscriptions"][0]["url"].endswith("/p/nous-support/webhooks/plain")

    # Host GET shows /p/nous-support/webhooks/plain for the routed subscription too
    host_listed = {s["name"]: s for s in client.get("/api/webhooks").json()["subscriptions"]}
    assert host_listed["plain"]["url"].endswith("/p/nous-support/webhooks/plain")
    assert host_listed["ops-hook"]["url"].endswith("/webhooks/ops-hook")


def test_multiplexed_secondary_profile_cannot_overwrite_toggle_or_delete_other_profile_routes(
    client, env, monkeypatch
):
    monkeypatch.setattr("hermes_cli.web_server_gateway._profile_is_multiplexed", lambda p: p == "nous-support")
    monkeypatch.setattr("hermes_cli.web_server_gateway._has_own_gateway", lambda _d: False)

    assert client.post("/api/webhooks", json={"name": "shared-name", "deliver": "log"}).status_code == 200
    assert client.post("/api/webhooks?profile=nous-support", json={"name": "mine", "deliver": "log"}).status_code == 200

    # Collision with default-owned route is rejected with 409
    assert client.post(
        "/api/webhooks?profile=nous-support", json={"name": "shared-name", "deliver": "log"}
    ).status_code == 409
    # Toggle and delete on default-owned route return 404
    assert client.put(
        "/api/webhooks/shared-name/enabled?profile=nous-support", json={"enabled": False}
    ).status_code == 404
    assert client.delete("/api/webhooks/shared-name?profile=nous-support").status_code == 404

    # Own route can be toggled and deleted cleanly
    assert client.put(
        "/api/webhooks/mine/enabled?profile=nous-support", json={"enabled": False}
    ).status_code == 200
    host_subs = json.loads((env["launch"] / "webhook_subscriptions.json").read_text())
    assert host_subs["mine"]["enabled"] is False
    assert host_subs["shared-name"].get("enabled", True) is True

    assert client.delete("/api/webhooks/mine?profile=nous-support").status_code == 200
    host_subs = json.loads((env["launch"] / "webhook_subscriptions.json").read_text())
    assert "mine" not in host_subs
    assert "shared-name" in host_subs


def test_multiplexed_enable_targets_host_gateway_config(client, env, monkeypatch):
    (env["launch"] / "config.yaml").write_text(yaml.safe_dump({}), encoding="utf-8")
    monkeypatch.setattr("hermes_cli.web_server_gateway._profile_is_multiplexed", lambda p: p == "nous-support")
    monkeypatch.setattr("hermes_cli.web_server_gateway._has_own_gateway", lambda _d: False)
    restarted = []
    monkeypatch.setattr(
        "hermes_cli.web_routers.ops._restart_gateway_after",
        lambda profile, **_kw: (restarted.append(profile), {"restart_started": True})[1],
    )

    r = client.post("/api/webhooks/enable?profile=nous-support")
    assert r.status_code == 200, r.text
    assert restarted == ["default"]
    launch_cfg = yaml.safe_load((env["launch"] / "config.yaml").read_text())
    support_cfg = yaml.safe_load((env["support"] / "config.yaml").read_text())
    assert launch_cfg["platforms"]["webhook"]["enabled"] is True
    assert "platforms" not in (support_cfg or {})


def test_standalone_secondary_profile_keeps_its_own_store(client, env, monkeypatch):
    (env["support"] / "config.yaml").write_text(yaml.safe_dump({
        "platforms": {"webhook": {"enabled": True, "extra": {"host": "127.0.0.1", "port": 8645}}},
    }), encoding="utf-8")
    monkeypatch.setattr("hermes_cli.web_server_gateway._profile_is_multiplexed", lambda _p: False)

    r = client.post("/api/webhooks?profile=nous-support", json={"name": "local-hook", "deliver": "log"})
    assert r.status_code == 200, r.text
    assert (env["support"] / "webhook_subscriptions.json").exists()
    assert not (env["launch"] / "webhook_subscriptions.json").exists()
