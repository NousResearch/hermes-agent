"""Receipt negotiation reads the peer Agent Card only after the Agent Card trust check accepts it.

Harmless fixtures: a disposable ES256 key pair, an in-memory card and a recorded (never sent) POST.
"""

import json

import pytest

from plugins.platforms.a2a import protocol, receipts, security, tools
from tests.plugins.test_a2a_card_signature import CARD, _keypair, _sign

ISSUED = getattr(receipts, "ISSUED", receipts.EXT + ":issuedAt")
BASE = "https://peer.example"
PEER = {"url": BASE, "auth": {"type": "bearer", "token": "public-fixture-token"}}


def _receipt_card():
    card = json.loads(json.dumps(CARD))
    card["url"] = BASE
    card["supportedInterfaces"] = [{"url": BASE, "protocolBinding": "JSONRPC"}]
    card["capabilities"] = {"extensions": [{"uri": receipts.EXT, "required": False}]}
    return card


def _trust(monkeypatch, jwk):
    settings = {"A2A_TRUSTED_SIGNERS": json.dumps({"keys": [jwk]}), "A2A_REQUIRE_CARD_SIGNATURE": "true"}
    monkeypatch.setattr(security, "_startup_env", lambda name: settings.get(name, ""))


def test_rejected_card_stops_receipt_negotiation_before_any_post_or_journal(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _priv, jwk, _algo = _keypair()
    jwk["kid"] = "trusted-peer"
    attacker, _, attacker_algo = _keypair()
    forged = _sign(_receipt_card(), attacker, attacker_algo, kid="trusted-peer")  # the trusted kid, another key
    _trust(monkeypatch, jwk)
    monkeypatch.setattr(tools, "_fetch_card", lambda *args, **kwargs: forged)
    posts = []

    def record(*args, **kwargs):
        posts.append(args[0])
        raise AssertionError("posted after a rejected Agent Card")

    monkeypatch.setattr(tools, "_bound_post", record)
    monkeypatch.setattr(tools, "_http_post_json", record)
    with pytest.raises(ValueError, match="Agent Card rejected"):
        tools._send_task("peer", PEER, "public job", "", negotiate_receipt=True)
    assert posts == []
    assert not (tmp_path / "a2a_conversations" / "result-receipts.sqlite3").exists()


def test_trusted_card_negotiates_a_stamped_receipt(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    priv, jwk, algo = _keypair()
    jwk["kid"] = "trusted-peer"
    _trust(monkeypatch, jwk)
    monkeypatch.setattr(tools, "_fetch_card", lambda *args, **kwargs: _sign(_receipt_card(), priv, algo, kid="trusted-peer"))
    seen = []

    def answer(endpoint, body, headers, timeout):
        seen.append((endpoint, body))
        ref = body["params"]["metadata"][receipts.EXT]
        return protocol.send_message_response(receipts.task(ref, protocol.STATE_COMPLETED, "public answer"))

    monkeypatch.setattr(tools, "_bound_post", answer)
    reply, ctx, state = tools._send_task("peer", PEER, "public job", "", negotiate_receipt=True)
    assert (reply, state) == ("public answer", protocol.STATE_COMPLETED)
    [(endpoint, body)] = seen
    stamp = body["params"]["metadata"][ISSUED]
    assert endpoint == BASE and type(stamp) is int
    row = receipts.lookup("out", body["id"], ctx)
    assert row["state"] == protocol.STATE_COMPLETED and row["issued_at"] == stamp
