"""A stale pool must preserve a peer's Codex quota cooldown (#162812)."""

import base64
import json
import time
from urllib.parse import parse_qs

import httpx
import pytest

from hermes_cli import auth_codex
from agent.credential_pool import load_pool

PROVIDER = "openai-codex"


def _jwt(account, generation, ttl):
    def segment(value):
        return base64.urlsafe_b64encode(json.dumps(value).encode()).rstrip(b"=").decode()

    claims = {
        "sub": f"fixture-user-{account}",
        "exp": int(time.time()) + ttl,
        "generation": generation,
        "https://api.openai.com/auth": {"chatgpt_account_id": f"fixture-account-{account}"},
    }
    return f"{segment({'alg': 'none'})}.{segment(claims)}.sig"


@pytest.mark.parametrize("loaded_before_429", [True, False])
def test_refresh_sweep_keeps_peer_cooldown(tmp_path, monkeypatch, loaded_before_429):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    rows = [
        {
            "id": account,
            "label": account,
            "auth_type": "oauth",
            "priority": priority,
            "source": source,
            "access_token": _jwt(account, 0, ttl),
            "refresh_token": f"fixture-{account}-0",
        }
        for account, priority, source, ttl in (
            ("B", 0, "device_code", 86400),
            ("A", 1, "manual:device_code", -60),
        )
    ]
    path = home / "auth.json"
    path.write_text(json.dumps({
        "version": 1,
        "providers": {PROVIDER: {
            "auth_mode": "chatgpt",
            "tokens": {key: rows[0][key] for key in ("access_token", "refresh_token")},
        }},
        "credential_pool": {PROVIDER: rows},
    }), encoding="utf-8")
    posted = []

    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json={
                "rate_limit": {"primary_window": {"used_percent": 100.0}},
            })
        grant = parse_qs(request.content.decode())["refresh_token"][0]
        assert grant not in posted, "a single-use refresh token was replayed"
        posted.append(grant)
        _, account, generation = grant.split("-")
        generation = int(generation) + 1
        # The bearer expires before the quota window reopens.
        return httpx.Response(200, json={
            "access_token": _jwt(account, generation, 60),
            "refresh_token": f"fixture-{account}-{generation}",
        })

    monkeypatch.setattr(auth_codex, "_codex_http_client", lambda **kwargs: httpx.Client(
        transport=httpx.MockTransport(handle), **kwargs,
    ))
    peer = load_pool(PROVIDER)
    stale = load_pool(PROVIDER) if loaded_before_429 else None
    assert peer.try_refresh_matching(credential_id="A") is not None
    reset_at = time.time() + 7200
    peer.mark_exhausted_and_rotate(
        status_code=429,
        credential_id="A",
        error_context={"reason": "usage_limit_reached", "reset_at": reset_at},
    )
    stale = stale if stale is not None else load_pool(PROVIDER)

    assert stale.select().id == "B"

    stored = json.loads(path.read_text(encoding="utf-8"))
    row = next(row for row in stored["credential_pool"][PROVIDER] if row["id"] == "A")
    assert row["last_status"] == "exhausted"
    assert row["last_error_reset_at"] == pytest.approx(reset_at, abs=1)
    assert [entry.id for entry in load_pool(PROVIDER).entries()
            if entry.last_status != "exhausted"] == ["B"]
