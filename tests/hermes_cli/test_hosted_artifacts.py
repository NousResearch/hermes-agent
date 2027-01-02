"""Hosted Artifacts for the Library, over ``/api/hosted-artifacts`` and ``/api/portal``."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

PORTAL = "https://portal.example.test"
SERVICE = "https://artifacts.example.test"


def _answer(status, body=None, headers=None, content=b""):
    return SimpleNamespace(status_code=status, json=lambda: body, headers=headers or {}, content=content,
                           raise_for_status=lambda: None)


@pytest.fixture
def account(monkeypatch, _isolate_hermes_home):
    """A signed-in account in front of a stand-in Portal and Artifacts service, which record what they are asked."""
    from hermes_cli.web_routers import hosted_artifacts
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    from tools import gateway_skills

    service = SimpleNamespace(
        flags=["hosted-artifacts"], asked=[], refuses=False, validator='W/"one"',
        items=[{"id": "art_aaaaaaaaaaaaaaaaaaaa", "title": "Plan", "kind": "static", "head_version": 2,
                "created_at": 1, "updated_at": 2, "relation": "owner", "audience": "private"},
               {"id": "art_bbbbbbbbbbbbbbbbbbbb", "title": "Draft", "kind": "static", "head_version": 1,
                "created_at": 1, "updated_at": 1, "relation": "owner", "audience": "private"}])

    def post(url, **_sent):
        service.asked.append(("POST", url))
        return _answer(200, {"token": "pass", "expiresAt": 9_999_999_999, "apiOrigin": SERVICE, "viewOnly": True})

    def get(url, headers, **_sent):
        service.asked.append(("GET", url.removeprefix(SERVICE), headers.get("If-None-Match")))
        if service.refuses:
            return _answer(403)
        if url.endswith("/thumbnail?v=1"):
            return _answer(204)  # not drawn yet
        if url.endswith("/thumbnail?v=2"):
            return _answer(200, headers={"Content-Type": "image/jpeg"}, content=b"\xff\xd8picture")
        if headers.get("If-None-Match") == service.validator:
            return _answer(304)
        return _answer(200, {"items": service.items, "next_cursor": None, "counts": {"all": len(service.items)}},
                       {"ETag": service.validator})

    monkeypatch.setattr(hosted_artifacts.requests, "post", post)
    monkeypatch.setattr(hosted_artifacts.requests, "get", get)
    monkeypatch.setattr(hosted_artifacts, "read_nous_access_token", lambda: "sign-in")
    monkeypatch.setattr(hosted_artifacts, "resolve_nous_portal_base_url", lambda: PORTAL)
    monkeypatch.setattr(gateway_skills, "account_claims", lambda: {
        "sub": "user_1", "org_id": "org_1", "managed_tools": True, "flags": service.flags})
    hosted_artifacts._passes.clear()
    hosted_artifacts._no_picture.clear()
    http = TestClient(app)
    http.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return http, service


def test_the_kept_list_answers_first_and_the_service_is_asked_on_a_cue_at_most_once_a_minute(account, monkeypatch):
    from hermes_cli.web_routers import hosted_artifacts

    http, service = account

    def list_asks():
        return [ask[1:] for ask in service.asked if ask[0] == "GET" and "thumbnail" not in ask[1]]

    assert http.get("/api/hosted-artifacts").json()["items"] == []
    assert service.asked == []

    opened = http.get("/api/hosted-artifacts?check=true").json()
    picture = http.get("/api/hosted-artifacts/art_aaaaaaaaaaaaaaaaaaaa/thumbnail?v=2").json()
    assert [item["title"] for item in opened["items"]] == ["Plan", "Draft"]
    assert picture["data_url"].startswith("data:image/jpeg;base64,")

    assert http.get("/api/hosted-artifacts/art_bbbbbbbbbbbbbbbbbbbb/thumbnail?v=1").status_code == 204

    # Back within the minute, from another window, for the same picture and for the one not drawn yet: answered
    # from what is kept.
    before = list(service.asked)
    assert http.get("/api/hosted-artifacts?check=true").json()["items"] == opened["items"]
    http.get("/api/hosted-artifacts/art_aaaaaaaaaaaaaaaaaaaa/thumbnail?v=2")
    http.get("/api/hosted-artifacts/art_bbbbbbbbbbbbbbbbbbbb/thumbnail?v=1")
    assert service.asked == before

    # A minute on, and on Refresh, one conditional request each: the service says nothing changed.
    monkeypatch.setattr(hosted_artifacts, "ASK_EVERY_SECONDS", 0)
    http.get("/api/hosted-artifacts?check=true")
    monkeypatch.setattr(hosted_artifacts, "ASK_EVERY_SECONDS", 60)
    http.get("/api/hosted-artifacts?force=true")
    scope = "/v1/artifacts?scope=all&limit=48"
    assert list_asks() == [(scope, None), (scope, 'W/"one"'), (scope, 'W/"one"')]

    # Access taken away: the list goes, and the picture kept for it.
    kept = next(hosted_artifacts.get_hermes_home().glob("cache/hosted-artifacts/*/thumbs/*"))
    service.refuses = True
    gone = http.get("/api/hosted-artifacts?force=true").json()
    assert (gone["items"], gone["problem"], kept.exists()) == ([], "refused", False)

    # The feature switched off for the account: Desktop is told, every route is gone, and nothing more is asked.
    assert http.get("/api/portal").json()["flags"] == ["hosted-artifacts"]
    service.flags = ["managed-tools"]
    asked = list(service.asked)
    answers = [http.get("/api/hosted-artifacts?force=true"), http.post("/api/hosted-artifacts/pass"),
               http.get("/api/hosted-artifacts/art_aaaaaaaaaaaaaaaaaaaa/thumbnail?v=2")]
    assert http.get("/api/portal").json()["flags"] == ["managed-tools"]
    assert ([answer.status_code for answer in answers], service.asked) == ([404, 404, 404], asked)
