"""A platform rebuilt because its settings changed still knows the messages it already handled.

A provider that got no answer in time sends the same message again. The reconcile replaces the live
adapter on a ``.env`` or ``config.yaml`` edit; its replacement must drop that redelivery, as the one a
reconnect builds does.
"""
import hashlib
import hmac
import json
import time

import httpx
import pytest

from gateway.config import Platform, load_gateway_config
from tests.loopback_ports import listen_port

_SENDER = "13557825698"


def _write_settings(home, port, verify_token):
    (home / ".env").write_text(
        "WHATSAPP_CLOUD_PHONE_NUMBER_ID=779\nWHATSAPP_CLOUD_ACCESS_TOKEN=tok-TEST\nWHATSAPP_CLOUD_APP_SECRET=key\n"
        f"WHATSAPP_CLOUD_VERIFY_TOKEN={verify_token}\nWHATSAPP_CLOUD_WEBHOOK_PORT={port}\n"
        "WHATSAPP_CLOUD_WEBHOOK_HOST=127.0.0.1\nWHATSAPP_CLOUD_ALLOW_ALL_USERS=true\n", encoding="utf-8")


async def _deliver(url, message_id):
    message = {"from": _SENDER, "id": message_id, "timestamp": str(int(time.time())), "type": "text", "text": {"body": "Hi"}}
    value = {"metadata": {"phone_number_id": "779"}, "contacts": [], "messages": [message]}
    body = json.dumps({"object": "whatsapp_business_account",
                       "entry": [{"id": "w", "changes": [{"field": "messages", "value": value}]}]}).encode()
    signature = "sha256=" + hmac.new(b"key", body, hashlib.sha256).hexdigest()
    async with httpx.AsyncClient(trust_env=False) as client:
        response = await client.post(url, content=body, headers={"X-Hub-Signature-256": signature})
    assert response.status_code == 200


async def _handled_across_a_settings_change(monkeypatch, profile, *, claim_released):
    """Deliver a message, change a setting, deliver it again and then a new one; return what was handled.
    *claim_released*: the adapter is one that gives a claimed ID back (a delivery refused for a retry),
    and does so for the first message once its replacement is built."""
    from gateway.run import GatewayRunner
    from hermes_cli.plugins import discover_plugins
    from hermes_constants import get_hermes_home

    discover_plugins()
    root, port = get_hermes_home(), listen_port()
    (root / "config.yaml").write_text(f"gateway:\n  multiplex_profiles: {str(bool(profile)).lower()}\n", encoding="utf-8")
    home, path = root, "/whatsapp/webhook"
    if profile:  # a named profile has no listener of its own: it is served on the default profile's
        home, path = root / "profiles" / profile, f"/p/{profile}/whatsapp/webhook"
        home.mkdir(parents=True)
        (home / "config.yaml").write_text("{}\n", encoding="utf-8")
        (root / ".env").write_text(f"WEBHOOK_ENABLED=true\nWEBHOOK_PORT={port}\n", encoding="utf-8")
        monkeypatch.setattr("hermes_cli.profiles.profiles_to_serve", lambda *a, **k: [("default", root), (profile, home)])
    else:
        (root / ".env").write_text("", encoding="utf-8")

    handled = []

    async def record(_adapter, event):
        handled.append(event.message_id)

    runner = GatewayRunner(load_gateway_config())
    runner._running = True
    monkeypatch.setattr(runner, "_ensure_reconnect_watcher_running", lambda: None)

    async def apply():
        if profile:
            await runner.reconcile_served_profiles(reason="test")
        else:
            await runner.reconcile_profile_platforms(None, reason="test")
        adapters = runner._profile_adapters.get(profile, {}) if profile else runner.adapters
        return adapters[Platform("whatsapp_cloud")]

    url = f"http://127.0.0.1:{port}{path}"
    try:
        await runner.reconcile_profile_platforms(None, reason="baseline")
        if profile:
            runner._primary_profile_name = "default"
            runner._note_served_profiles([("default", root), (profile, home)])
        _write_settings(home, port, "first")
        before = await apply()
        monkeypatch.setattr(type(before), "handle_message", record)
        if claim_released:
            monkeypatch.setattr(type(before), "inbound_claims_final", False, raising=False)
        await _deliver(url, "wamid.once")
        _write_settings(home, port, "second")
        after = await apply()
        assert after is not before
        if claim_released:
            before._seen_wamids.discard("wamid.once")
        await _deliver(url, "wamid.once")
        await _deliver(url, "wamid.next")
    finally:
        for adapter in [*runner.adapters.values(), *runner._profile_adapters.get(profile, {}).values()]:
            await adapter.disconnect()
    return handled


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", [None, "b"])
async def test_a_message_delivered_again_after_a_settings_change_is_dropped(monkeypatch, profile):
    handled = await _handled_across_a_settings_change(monkeypatch, profile, claim_released=False)
    assert handled == ["wamid.once", "wamid.next"]


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", [None, "b"])
async def test_a_retry_of_a_message_the_retired_adapter_gave_back_is_handled(monkeypatch, profile):
    """An adapter that can release a claim (Google Chat answers 503 for a parked route and Google sends
    the message again) must not find that ID in its replacement: the release came after the copy."""
    handled = await _handled_across_a_settings_change(monkeypatch, profile, claim_released=True)
    assert handled == ["wamid.once", "wamid.once", "wamid.next"]
