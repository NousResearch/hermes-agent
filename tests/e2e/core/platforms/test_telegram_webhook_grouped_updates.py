"""``deliver_only`` webhook route with a ``group`` block, through a real gateway to the Bot API stand-in.

An incident that triggers, is acknowledged and resolves posts three deliveries sharing one id. The
first creates the chat message; later ones (``update_message_and_reply_in_thread``) edit it to the
latest state and reply under it, and that keeps working after a gateway restart. Ungrouped routes
post one fresh message per delivery, as before.
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request

import pytest

from tests.e2e.core.platforms._drv_telegram import TelegramDriver
from tests.e2e.core.platforms._helpers import GatewayUnderTest
from tests.fakes.fake_llm_provider import FakeLLMServer
from tests.fakes.platforms._standin import wait_until

pytestmark = [pytest.mark.spawns_gateway_lookalike, pytest.mark.platforms("posix")]

CHAT = "4242"  # not the home channel, which also gets the shutdown notice


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _post(port: int, delivery: str, status: str) -> int:
    body = json.dumps({"incident": {"id": "PD-42", "title": "db down", "status": status}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/webhooks/incidents", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "X-Request-ID": delivery})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status
    except urllib.error.HTTPError as e:
        return e.code


def _listening(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
            return resp.status == 200
    except OSError:
        return False


def _reply_anchor(params: dict) -> str | None:
    if anchor := params.get("reply_to_message_id"):
        return str(anchor)
    rp = params.get("reply_parameters")
    rp = json.loads(rp) if isinstance(rp, str) else rp
    return str(rp["message_id"]) if rp else None


def test_grouped_incident_updates_edit_the_root_and_reply_under_it_across_a_restart(tmp_path) -> None:
    drv = TelegramDriver()
    drv.start()
    llm = FakeLLMServer()
    llm.start()
    port = _free_port()
    route = {"secret": "INSECURE_NO_AUTH", "deliver": "telegram", "deliver_only": True,
             "deliver_extra": {"chat_id": CHAT}, "prompt": "{incident.title}: {incident.status}",
             "group": {"key": "incident.id", "action": "update_message_and_reply_in_thread"}}
    config = drv.gateway_config()
    config["platforms"]["webhook"] = {"enabled": True, "extra": {"host": "127.0.0.1", "port": port,
                                                                  "routes": {"incidents": route}}}
    gw = GatewayUnderTest(tmp_path / "rig", llm_base_url=llm.base_url, config=config, env=drv.gateway_env(),
                          ready=drv.connected)
    try:
        gw.start()
        wait_until(lambda: _listening(port) and "✓ telegram connected" in gw.tail(10**6),
                   "webhook listener and Telegram adapter", timeout=60, on_timeout=gw.tail)
        assert _post(port, "d1", "triggered") == 200, gw.tail()
        assert _post(port, "d2", "acknowledged") == 200, gw.tail()
        gw.stop()
        gw.start()
        wait_until(lambda: _listening(port) and gw.tail(10**6).count("✓ telegram connected") >= 2,
                   "webhook listener and Telegram adapter after restart", timeout=60, on_timeout=gw.tail)
        assert _post(port, "d3", "resolved") == 200, gw.tail()
    finally:
        gw.stop()
        llm.stop()
        drv.stop()

    sends = drv.sends(CHAT)
    root = str(sends[0].response["message_id"])
    assert [_reply_anchor(c.params) for c in sends] == [None, root, root], drv.describe()
    assert len(drv.edits(CHAT)) == 2, drv.describe()
    shown = {v.message_id: v.text.replace("\\", "") for v in drv.visible(CHAT)}
    assert shown[root] == "db down: resolved", drv.describe()
