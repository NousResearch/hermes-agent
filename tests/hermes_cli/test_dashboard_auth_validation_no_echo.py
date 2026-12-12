"""SEC-1 regression: auth validation errors must never echo the submitted body.

``POST /auth/password-login`` with a body that omits ``provider`` used to answer with
FastAPI's default 422, whose ``detail[0].input`` is the whole request body — password
included. The same applied to the native token/refresh bodies (``code``,
``code_verifier``, ``refresh_token``). These tests fail if any submitted value comes
back in a validation-error response.

It also covers ``_NoEchoAPIRoute`` on its own: the route-level strip must hold even for
a body model that does not set ``hide_input_in_errors``.
"""

from __future__ import annotations

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from hermes_cli import web_server
from hermes_cli.dashboard_auth import clear_providers

# Not a real credential: just a value that must never appear in a response.
SECRET = "S3cret-Do-Not-Echo-4242"


def _assert_no_echo(resp, secret: str = SECRET) -> dict:
    """422 with loc/msg/type intact and no submitted value anywhere in the body."""
    assert resp.status_code == 422, resp.text
    assert secret not in resp.text
    assert '"input"' not in resp.text
    assert '"ctx"' not in resp.text
    payload = resp.json()
    assert isinstance(payload.get("detail"), list) and payload["detail"]
    for err in payload["detail"]:
        assert set(err) <= {"type", "loc", "msg"}, err
    return payload


@pytest.fixture
def client():
    """The real app in gated mode, as in test_dashboard_auth_password_login.py."""
    clear_providers()
    prev = {
        name: getattr(web_server.app.state, name, None)
        for name in ("bound_host", "bound_port", "auth_required")
    }
    web_server.app.state.bound_host = "fly-app.fly.dev"
    web_server.app.state.bound_port = 443
    web_server.app.state.auth_required = True
    try:
        yield TestClient(web_server.app, base_url="https://fly-app.fly.dev")
    finally:
        clear_providers()
        for name, value in prev.items():
            setattr(web_server.app.state, name, value)


@pytest.mark.parametrize(
    ("path", "payload", "expected_loc", "expected_type"),
    [
        # The card's repro: ``provider`` missing, so the error's input was the whole body.
        (
            "/auth/password-login",
            {"username": "ale", "password": SECRET},
            ["body", "provider"],
            "missing",
        ),
        # A wrong-typed password field echoed the submitted value as ``input``.
        (
            "/auth/password-login",
            {"provider": "basic", "username": "ale", "password": {"token": SECRET}},
            ["body", "password"],
            "string_type",
        ),
        # Native token exchange: the loopback code is a credential too.
        (
            "/auth/native/token",
            {"code": SECRET},
            ["body", "code_verifier"],
            "missing",
        ),
        # Native refresh: rotation token.
        (
            "/auth/native/refresh",
            {"provider": "basic", "refresh_token": {"token": SECRET}},
            ["body", "refresh_token"],
            "string_type",
        ),
    ],
)
def test_auth_validation_error_does_not_echo_body(
    client, path: str, payload: dict, expected_loc: list, expected_type: str
) -> None:
    payload_json = _assert_no_echo(client.post(path, json=payload))
    assert any(
        err["loc"] == expected_loc and err["type"] == expected_type
        for err in payload_json["detail"]
    ), payload_json


@pytest.mark.parametrize(
    "path", ["/auth/password-login", "/auth/native/token", "/auth/native/refresh"]
)
def test_malformed_json_does_not_echo_body(client, path: str) -> None:
    """A truncated body (json_invalid) must not be quoted back either."""
    raw = ('{"username": "ale", "password": "' + SECRET).encode()
    resp = client.post(path, content=raw, headers={"content-type": "application/json"})
    _assert_no_echo(resp)


class _LeakyBody(BaseModel):
    # Deliberately no model_config: a future auth body that forgets to opt in must still
    # not echo its input through this router.
    password: str


def test_no_echo_route_strips_input_from_an_opting_out_model() -> None:
    """The route guard protects body models that do not set ``hide_input_in_errors``."""
    # Imported here, not at module level, so the regression cases above stay importable
    # on a tree that predates the guard (they are the failing-before evidence).
    from hermes_cli.dashboard_auth.routes import _NoEchoAPIRoute

    app = FastAPI()
    router = APIRouter(route_class=_NoEchoAPIRoute)

    @router.post("/leaky")
    def leaky(body: _LeakyBody):  # pragma: no cover - validation fails before this runs
        return {"ok": True}

    app.include_router(router)
    resp = TestClient(app).post("/leaky", json={"password": {"nested": SECRET}})
    payload = _assert_no_echo(resp)
    assert payload["detail"][0]["loc"] == ["body", "password"]
    assert payload["detail"][0]["msg"] == "Input should be a valid string"
