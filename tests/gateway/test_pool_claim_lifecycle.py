"""A hosted gateway acquires the same owner at boot or by claim, and keeps it on restart."""
import json

import httpx
import pytest

from tests.gateway.test_normal_runtime_boot import control
from tests.gateway.test_pool_claim import AUTH, ROUTE, SECRET
from tests.hermes_cli import test_cloud_machines as cloud
from tests.hermes_cli.live_gateway import launch_gateway, live_gateway
from tests.waiting import wait_until

portal = cloud.portal


def _fleet(server, peer):
    server.listings[cloud.INSTALL] = (200, {"org": cloud.TEAM_A, "agents": [
        cloud._machine("self", "https://self.example.test"),
        cloud._machine(peer, f"https://{peer}.example.test")]})


def _assert_owned(gateway, server, peer):
    home = gateway.home
    # Read the saved connections directly: opening Machines would trigger discovery itself.
    def discovered():
        return (home / "gateway-connections.json").exists() and any(
            row.get("cloudMachineId") == peer for row in cloud._rows(home).values())

    wait_until(discovered, timeout=20, what=f"automatic discovery of {peer}")
    assert [row["cloudMachineId"] for row in cloud._rows(home).values()] == [peer]
    assert len(cloud._listings(server)) == 1
    wait_until(lambda: any(r["path"] == "/relay/provision" and r["auth"] == f"Bearer {cloud.INSTALL}"
                           for r in server.seen), what="relay provisioning with the owner's login")
    # Chronos, unlike the built-in ticker, requires a signed fire.
    assert control(home, "cron-fire", {"job_id": "probe"})["status"] == 401
    status = control(home, "webapp-status", {"pool": True})
    assert status["state"] == "serving" and not status.get("pool_claim")
    with httpx.Client(base_url=f"http://127.0.0.1:{gateway.port}", trust_env=False) as http:
        assert "test webapp" in http.get("/").text
        assert http.post(ROUTE, headers=AUTH, json={}).status_code == 404
        assert http.get("/api/config", headers=AUTH).status_code == 401
    assert gateway.process.poll() is None


@pytest.mark.platforms("linux", "macos")
@pytest.mark.parametrize("warm", [False, True], ids=["cold", "claim-and-restart"])
def test_owner_services_without_opening_machines(tmp_path, portal, warm):
    server, url = portal
    auth = cloud.install_auth(url)
    config = {"cron": {"provider": "chronos", "chronos": {
        "portal_url": url, "callback_url": "https://self.example.test/api/cron/fire"}}}
    dist = tmp_path / "webapp"
    dist.mkdir()
    (dist / "index.html").write_text("test webapp")

    def prepare(home, env):
        env.update(HERMES_WEBAPP_DIST=str(dist), HERMES_PORTAL_BASE_URL=url,
                   HERMES_DASHBOARD_OAUTH_CLIENT_ID="agent:self", GATEWAY_RELAY_URL=url.replace("http:", "ws:") + "/relay")
        if warm:
            env["HERMES_POOL_CLAIM_SECRET"] = SECRET
        else:
            (home / "auth.json").write_text(json.dumps(auth))

    _fleet(server, "peer")
    with live_gateway(tmp_path, prepare=prepare, config={} if warm else config) as gateway:
        if warm:
            assert control(gateway.home, "webapp-status", {"pool": True})["pool_claim"]
            assert control(gateway.home, "cron-fire", {"job_id": "probe"})["body"]["status"] == "gone"
            assert not cloud._listings(server)
            assert not any(r["path"] == "/relay/provision" for r in server.seen)
            response = httpx.post(f"http://127.0.0.1:{gateway.port}{ROUTE}", headers=AUTH,
                                  json={"auth_json": auth, "config": config}, trust_env=False, timeout=20)
            assert response.status_code == 200, response.text
        _assert_owned(gateway, server, "peer")

    if warm:
        server.seen.clear()
        _fleet(server, "new-peer")  # yesterday's saved row cannot satisfy a fresh listing
        with launch_gateway(gateway.home, gateway.user, gateway.port, gateway.env) as restarted:
            _assert_owned(restarted, server, "new-peer")
