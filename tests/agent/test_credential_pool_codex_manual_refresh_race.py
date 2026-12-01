"""Two pool instances refreshing one Codex ``manual:device_code`` row (#139727).

``manual:*`` rows never write back to the auth.json singleton (#39236), so a pool instance
that waited on the store lock while a peer (another process, or the auxiliary client's own
pool in the same gateway) rotated the row never saw the new pair: it POSTed the consumed
refresh token, took ``refresh_token_reused`` as terminal and marked the login DEAD.
"""

from __future__ import annotations

import base64
import json
import time

import hermes_cli.auth as auth_mod
from hermes_cli.auth import AuthError


def _jwt(expires_in: float) -> str:
    def part(payload: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")

    claims = {"exp": time.time() + expires_in, "sub": "user-m",
              "https://api.openai.com/auth": {"chatgpt_account_id": "acct-m"}}
    return f"{part({'alg': 'none'})}.{part(claims)}.sig"


def test_second_pool_instance_adopts_the_peer_rotation_instead_of_replaying(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"openai-codex": [
        {"id": "m", "label": "m", "auth_type": "oauth", "priority": 0, "source": "manual:device_code",
         "access_token": _jwt(-60), "refresh_token": "RT-0"}]}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    posted: list[str] = []

    def refresh_once(access_token, refresh_token, **_kw):
        if refresh_token in posted:
            raise AuthError("refresh_token_reused", provider="openai-codex", code="codex_refresh_failed",
                            relogin_required=True)
        posted.append(refresh_token)
        return {"access_token": _jwt(7200), "refresh_token": refresh_token + "-next"}

    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", refresh_once)
    from agent.credential_pool import load_pool
    first, second = load_pool("openai-codex"), load_pool("openai-codex")  # both hold RT-0 in memory

    assert first.select().refresh_token == "RT-0-next"
    adopted = second.select()

    assert posted == ["RT-0"]
    assert adopted is not None and adopted.refresh_token == "RT-0-next"
    row = json.loads((home / "auth.json").read_text(encoding="utf-8-sig"))["credential_pool"]["openai-codex"][0]
    assert (row["refresh_token"], row.get("last_status")) == ("RT-0-next", "ok")
