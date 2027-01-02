"""Tests for the native Hermes Mail client and tui_gateway RPC handlers."""

from __future__ import annotations

import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager

import pytest
import requests

from tools.hermes_mail_native import (
    HermesMailApiError,
    HermesMailAuthError,
    HermesMailTimeoutError,
    HermesMailUnavailableError,
    hermes_mail_claim,
    hermes_mail_control,
    hermes_mail_status,
)


class _FakeResponse:
    def __init__(self, status_code: int, body: object) -> None:
        self.status_code = status_code
        self._body = body

    def json(self) -> object:
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


def test_status_requires_nous_token() -> None:
    with pytest.raises(HermesMailAuthError, match="Sign in"):
        hermes_mail_status(token_resolver=lambda: None)


def test_claim_posts_bearer_and_returns_view() -> None:
    captured: dict[str, object] = {}

    def fake_post(url: str, *, headers: dict[str, str], json: dict[str, object], timeout: float):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        return _FakeResponse(
            200,
            {
                "view": {
                    "inboxes": [{"inboxId": "alex@agentmail.to", "address": "alex@agentmail.to"}],
                    "defaultDomain": "agentmail.to",
                }
            },
        )

    res = hermes_mail_claim(
        "  alex  ",
        origin_resolver=lambda: "https://portal.nousresearch.com/",
        token_resolver=lambda: "tok-123",
        request_fn=fake_post,
    )
    assert captured["url"] == "https://portal.nousresearch.com/api/v1/hermes-mail/control"
    assert captured["headers"]["Authorization"] == "Bearer tok-123"
    assert captured["json"] == {"kind": "claim", "username": "alex"}
    assert res.view is not None
    assert res.view["inboxes"][0]["address"] == "alex@agentmail.to"


def test_maps_typed_409_conflict_error() -> None:
    with pytest.raises(HermesMailApiError) as exc_info:
        hermes_mail_control(
            {"kind": "claim", "username": "taken"},
            origin_resolver=lambda: "https://portal.test",
            token_resolver=lambda: "tok-123",
            request_fn=lambda *a, **kw: _FakeResponse(
                409, {"code": "username_taken", "error": "That address is taken. Try another."}
            ),
        )
    assert exc_info.value.code == "username_taken"
    assert exc_info.value.status == 409


def test_maps_401_to_auth_error() -> None:
    with pytest.raises(HermesMailAuthError):
        hermes_mail_status(
            origin_resolver=lambda: "https://portal.test",
            token_resolver=lambda: "expired",
            request_fn=lambda *a, **kw: _FakeResponse(401, {"error": "unauthorized"}),
        )


def test_maps_network_failure_to_unavailable() -> None:
    def boom(*_args, **_kwargs):
        raise requests.ConnectionError("offline")

    with pytest.raises(HermesMailUnavailableError):
        hermes_mail_status(
            origin_resolver=lambda: "https://portal.test",
            token_resolver=lambda: "tok-123",
            request_fn=boom,
        )


COMPOSE = {"kind": "compose", "mode": "send", "inboxId": "a@mail.test", "to": ["b@test.com"]}


def _control(action: dict, request_fn, origin: str = "https://portal.test"):
    return hermes_mail_control(
        action, origin_resolver=lambda: origin, token_resolver=lambda: "tok", request_fn=request_fn, timeout=5.0
    )


def _raising(exc: Exception):
    def request_fn(*_args, **_kwargs):
        raise exc

    return request_fn


@pytest.mark.parametrize("request_fn", [
    _raising(requests.ReadTimeout("timed out")),
    _raising(requests.ConnectionError("Connection aborted.")),
    _raising(requests.exceptions.ChunkedEncodingError("cut off")),
    lambda *_a, **_kw: _FakeResponse(502, {"code": "outcome_unknown", "error": "?"}),
    lambda *_a, **_kw: _FakeResponse(503, ValueError("html")),
    lambda *_a, **_kw: _FakeResponse(504, ValueError("html")),
    lambda *_a, **_kw: _FakeResponse(200, ValueError("cut off")),
])
def test_only_a_write_with_a_lost_answer_has_an_unknown_outcome(request_fn) -> None:
    with pytest.raises(HermesMailTimeoutError, match="Could not confirm whether"):
        _control(COMPOSE, request_fn)
    with pytest.raises((HermesMailApiError, HermesMailUnavailableError)) as read:
        _control({"kind": "list_threads", "inboxId": "a@mail.test"}, request_fn)
    assert not isinstance(read.value, HermesMailTimeoutError)


def test_a_refused_write_is_a_definite_failure() -> None:
    with pytest.raises(HermesMailApiError) as refused:
        _control(COMPOSE, lambda *_a, **_kw: _FakeResponse(400, {"code": "invalid_request", "error": "Bad recipient"}))
    assert refused.value.code == "invalid_request"


@contextmanager
def _portal_that_hangs_up() -> Iterator[str]:
    """A real server that reads the whole request, then closes the connection without answering."""
    with socket.create_server(("127.0.0.1", 0)) as server:
        def serve() -> None:
            conn, _ = server.accept()
            with conn:
                data = b""
                while b"compose" not in data:
                    data += conn.recv(65536)

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        yield f"http://127.0.0.1:{server.getsockname()[1]}"
        thread.join(5)


def test_a_real_disconnect_after_sending_is_unknown_but_a_refused_connection_is_not() -> None:
    with _portal_that_hangs_up() as origin:
        with pytest.raises(HermesMailTimeoutError):
            _control(COMPOSE, requests.post, origin)
    # Nothing listens there any more, so the request cannot have been sent.
    with pytest.raises(HermesMailUnavailableError) as refused:
        _control(COMPOSE, requests.post, origin)
    assert not isinstance(refused.value, HermesMailTimeoutError)


@pytest.mark.parametrize("kind", ["approve", "settings", "release", "compose", "rotate_subscribe_link"])
def test_a_process_a_hermes_turn_started_cannot_act_for_the_person(monkeypatch, kind) -> None:
    monkeypatch.setenv("HERMES_TURN_LINEAGE", "1")
    sent: list[str] = []

    def request_fn(*_args, json, **_kwargs):
        sent.append(json["kind"])
        return _FakeResponse(200, {"view": {"inboxes": []}})

    with pytest.raises(HermesMailApiError) as refused:
        _control({"kind": kind, "inboxId": "a@mail.test"}, request_fn)
    assert refused.value.code == "human_required"
    _control({"kind": "status"}, request_fn)
    assert sent == ["status"]


def test_tui_gateway_registers_hermes_mail_contracts() -> None:
    import types

    from tui_gateway import methods_hermes_mail
    from tui_gateway.contracts import METHODS

    assert "hermes_mail.status" in METHODS
    assert "hermes_mail.control" in METHODS

    registered: dict[str, object] = {}
    scoped: list[object] = []

    def fake_profile_scoped(fn):
        scoped.append(fn)
        return fn

    fake_server = types.SimpleNamespace(
        _LONG_HANDLERS=frozenset(),
        _ok=lambda rid, r: (rid, r),
        _err=lambda *a: a,
        _profile_scoped=fake_profile_scoped,
        register_method=lambda name, fn: registered.__setitem__(name, fn),
    )
    methods_hermes_mail.register(fake_server)
    assert "hermes_mail.status" in registered
    assert "hermes_mail.control" in registered
    assert len(scoped) == 2
    assert "hermes_mail.status" in fake_server._LONG_HANDLERS
    assert "hermes_mail.control" in fake_server._LONG_HANDLERS


def test_a_catch_all_404_html_page_reads_as_mail_not_deployed() -> None:
    with pytest.raises(HermesMailApiError) as exc_info:
        _control({"kind": "status"}, lambda *_a, **_kw: _FakeResponse(404, ValueError("<html>")))
    assert exc_info.value.code == "not_enabled"
    assert exc_info.value.status == 404
    assert "not available on this Portal deployment yet" in str(exc_info.value)


def test_a_legible_404_keeps_the_routes_own_code() -> None:
    with pytest.raises(HermesMailApiError) as exc_info:
        _control(
            {"kind": "get_thread"},
            lambda *_a, **_kw: _FakeResponse(404, {"code": "thread_not_found", "error": "No such thread."}),
        )
    assert exc_info.value.code == "thread_not_found"


def test_a_write_hitting_the_missing_route_is_a_definite_failure_not_an_unknown_outcome() -> None:
    with pytest.raises(HermesMailApiError) as exc_info:
        _control(COMPOSE, lambda *_a, **_kw: _FakeResponse(404, ValueError("<html>")))
    assert exc_info.value.code == "not_enabled"


def test_the_gateway_reports_the_missing_route_as_unavailable(monkeypatch) -> None:
    from tools import hermes_mail_native
    from tui_gateway import methods_hermes_mail

    def raises(*_args, **_kwargs):
        raise hermes_mail_native.HermesMailApiError(
            "not_enabled", hermes_mail_native.HERMES_MAIL_NOT_ENABLED, status=404
        )

    monkeypatch.setattr(hermes_mail_native, "hermes_mail_control", raises)
    monkeypatch.setattr(methods_hermes_mail, "_ok", lambda rid, reply: (rid, reply), raising=False)
    rid, reply = methods_hermes_mail._run_control("r1", {"kind": "status"})
    assert rid == "r1"
    assert reply["available"] is False
    assert reply["error_code"] == "not_enabled"
