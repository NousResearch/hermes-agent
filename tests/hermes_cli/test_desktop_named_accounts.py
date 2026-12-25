import pytest


def test_desktop_account_roundtrip(_isolate_hermes_home):
    from starlette.testclient import TestClient
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    client = TestClient(app)
    path = "/api/credentials/accounts/openrouter"
    assert client.get(path).status_code in (401, 403)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    for label in ("Personal", "Work"):
        assert client.post("/api/credentials/pool", json={"provider": "openrouter", "api_key": "fixture-" + label,
                                                        "label": label}).status_code == 200
    result = client.get(path)
    assert result.status_code == 200 and "fixture-" not in result.text
    assert result.json()["keys"]
    assert client.get("/api/credentials/accounts/OpenRouter").json() == result.json()
    row = next(x for x in result.json()["accounts"] if x["label"] == "Work")
    for update in ({"account": row["id"], "label": "Team"}, {"account": row["id"]}):
        assert client.post(path, json=update).status_code == 200
    assert [x["label"] for x in client.get(path).json()["accounts"] if x["selected"]] == ["Team"]
    assert client.post(path, json={"account": "missing"}).status_code == 400
    assert client.post(path, json={"account": "auto"}).status_code == 200
    assert not any(x["selected"] for x in client.get(path).json()["accounts"])

def test_codex_add_keeps_each_grant(_isolate_hermes_home, monkeypatch):
    from hermes_cli.web_routers import oauth
    from hermes_cli.named_accounts import list_accounts
    from hermes_cli import auth

    monkeypatch.setattr(oauth, "_codex_request_user_code", lambda *_: dict(user_code="code", device_auth_id="id", interval=1))
    monkeypatch.setattr(oauth, "_codex_poll_authorization", lambda *_: {"ok": True})
    monkeypatch.setattr(auth, "_save_codex_tokens", lambda *a, **k: pytest.fail("must not replace singleton"))
    for i in range(2):
        monkeypatch.setattr(oauth, "_codex_exchange_tokens", lambda *_, n=i: dict(access_token=f"fixture-{n}", refresh_token=f"rotate-{n}"))
        sid, session = oauth._new_oauth_session("openai-codex", "device_code")
        session["add_account"] = True
        try:
            oauth._codex_full_login_worker(sid)
            assert session["status"] == "approved"
        finally:
            oauth._oauth_sessions.pop(sid, None)
        assert session.get("warning") is None
    rows = list_accounts("openai-codex")
    assert len(rows) == 2 and "fixture-" not in str(rows)


def _codex_token(user: str, nonce: str) -> str:
    import base64
    import json
    claims = {"nonce": nonce, "https://api.openai.com/auth": {"chatgpt_account_id": "acct-" + user, "chatgpt_user_id": user}}
    body = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    return f"e30.{body}.sig"


@pytest.mark.parametrize("second,warned", [("alice", True), ("bob", False)])
def test_codex_add_warns_when_login_repeats_an_account(_isolate_hermes_home, monkeypatch, second, warned):
    """Two logins of one OpenAI account revoke each other, so Desktop must say so as the CLI does."""
    from starlette.testclient import TestClient
    from hermes_cli.web_routers import oauth
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    monkeypatch.setattr(oauth, "_codex_request_user_code", lambda *_: dict(user_code="code", device_auth_id="id", interval=1))
    monkeypatch.setattr(oauth, "_codex_poll_authorization", lambda *_: {"ok": True})
    client = TestClient(app, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})
    warnings = []
    for i, user in enumerate(("alice", second)):
        token = _codex_token(user, str(i))
        monkeypatch.setattr(oauth, "_codex_exchange_tokens", lambda *_, t=token: dict(access_token=t, refresh_token="r"))
        sid, session = oauth._new_oauth_session("openai-codex", "device_code")
        session["add_account"] = True
        try:
            oauth._codex_full_login_worker(sid)
            polled = client.get(f"/api/providers/oauth/openai-codex/poll/{sid}").json()
        finally:
            oauth._oauth_sessions.pop(sid, None)
        assert polled["status"] == "approved"
        assert token not in str(polled)
        warnings.append(polled["warning"])
    assert warnings[0] is None
    assert ("same OpenAI account" in (warnings[1] or "")) is warned
