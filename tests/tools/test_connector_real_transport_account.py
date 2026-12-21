"""The production ``requests`` transport behind an approved connector call: an answer cut off after
its status (or inside its headers) is never read as silence, and only a failure to connect proves
that nothing answered. In-memory adapters and scripted sockets; no real network."""

import io
import json

import pytest

from tests.tools import _connector_effect_fixtures as fixtures
from tests.tools._connector_effect_fixtures import (
    _GATEWAY,
    _OUTLOOK_SEND,
    _approved_send,
    _chunked,
    _connect_timeout,
    _read_timeout,
    _recorded,
    _refused_connect,
    _remember,
    _sent,
    _sibling_call,
    _to_b,
)

# The isolated approval session and account records every connector effect test runs under.
_gateway_session = fixtures._gateway_session


# ── The production requests transport, behind an in-memory adapter (no sockets) ──

class _StalledBody(io.RawIOBase):
    def readable(self):
        return True

    def readinto(self, buffer):
        raise TimeoutError("read timed out")


class _Adapter:
    """A synthetic ``requests`` adapter: each transmission takes the next ``(status, headers, body)``;
    a body of ``None`` sends the status and headers, then times out reading the body, and an exception
    is raised as the transport failure. *after_send* runs once each transmission is answered."""

    def __init__(self, *answers, after_send=lambda: None):
        self.answers, self.after_send, self.sent = list(answers), after_send, []

    def send(self, request, **kwargs):
        import urllib3
        from requests.adapters import HTTPAdapter

        self.sent.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            self.after_send()
            raise answer
        status, headers, body = answer
        raw = urllib3.HTTPResponse(body=_StalledBody() if body is None else io.BytesIO(body), headers=headers,
                                   status=status, preload_content=False, decode_content=False)
        self.after_send()
        return HTTPAdapter().build_response(request, raw)

    def close(self):
        pass


def _production_client(monkeypatch, adapter, origin=_GATEWAY):
    """The real default transport (``requests`` sessions) with every transmission answered by *adapter*
    (``None`` keeps the real adapter, for a test that scripts the sockets instead)."""
    import requests

    from tools.connectors.gateway import bridge, client as client_mod, files
    from tools.connectors.gateway.client import ConnectorClient

    if adapter is not None:
        monkeypatch.setattr(requests.Session, "get_adapter", lambda self, url: adapter)
    monkeypatch.setattr(client_mod, "_LEGACY_EXECUTE_ORIGINS", set())
    monkeypatch.setattr(files, "_schema", lambda client, plan: None)
    monkeypatch.setattr(bridge, "connectors_available", lambda: True)
    monkeypatch.setattr(bridge, "_default_client_factory", lambda *a, **k: ConnectorClient(
        endpoint_resolver=lambda: origin, header_provider=lambda url: {"Authorization": "Bearer synthetic"},
        sleep=lambda seconds: None))


_JSON = {"Content-Type": "application/json"}
_OK = json.dumps(_sent()._body).encode()


@pytest.mark.parametrize(("answers", "posts", "card_holds"), [
    # Headers arrive, then the body read times out: the status is evidence, never silence.
    (((401, _JSON, None),), 1, False),                        # a refused sign-in is not resent
    (((502, _JSON, None), (502, _JSON, None)), 2, False),      # retried once, still answered
    (((200, _JSON, None), (200, _JSON, _OK)), 2, True),        # retried under the same key, replayed
], ids=["401-then-body-timeout", "502-then-body-timeout", "200-then-body-timeout-then-replay"])
def test_a_body_that_fails_after_the_status_arrived_is_not_read_as_silence(monkeypatch, answers, posts, card_holds):
    adapter = _Adapter(*answers)
    _production_client(monkeypatch, adapter)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    card, out = _sibling_call(_OUTLOOK_SEND, {"to_email": "ben@example.com"})
    assert len(adapter.sent) == posts and not adapter.answers
    assert len({request.headers["x-idempotency-key"] for request in adapter.sent}) == 1
    assert ("response" in out) is card_holds and card.account_current() is card_holds


@pytest.mark.parametrize("redirect", [307, 308])
def test_an_execute_redirect_is_not_followed_past_the_account_check(monkeypatch, redirect):
    from tools.connectors.gateway import errors

    adapter = _Adapter((redirect, {"Location": f"{_GATEWAY}/v1/connectors/execute"}, b""), (200, _JSON, _OK),
                       after_send=_to_b)  # another call records account B once the first POST is answered
    _production_client(monkeypatch, adapter)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert [request.method for request in adapter.sent] == ["POST"] and len(adapter.answers) == 1
    # A redirect read whole carries no result for the call, so its outcome is unknown, never a retry.
    assert out == {"error": {"code": "OUTCOME_UNKNOWN", "message": errors.FINAL_SEND_UNCERTAIN_MESSAGE.format(
        failed=f" (HTTP_{redirect})"), "hint": errors.REPLAY_STOPPED_HINT}}
    # Answered without an account, but after a newer call reported B: that newer report stands.
    assert _recorded() == "b@example.com"


def _stalled_redirect(status):
    return (status, {"Location": f"{_GATEWAY}/v1/connectors/execute", **_JSON}, None)


@pytest.mark.parametrize("redirect", [307, 308])
@pytest.mark.parametrize("then", [(200, _JSON, _OK), "silent"], ids=["then-answered", "then-silent"])
def test_an_answered_redirect_whose_body_stalls_is_never_proven_silence(monkeypatch, redirect, then):
    """``requests`` reads a 3xx body while resolving ``Response.next``, even with redirects off: the
    status line arrived, so a stalled body there is an answered request, never resent."""
    from tools.connectors.gateway import errors
    from tools.connectors.gateway.client import ConnectorClient
    from tools.connectors.gateway.merge import PlannedCall

    then = _refused_connect() if then == "silent" else then
    adapter = _Adapter(_stalled_redirect(redirect), then)
    _production_client(monkeypatch, adapter)
    client = ConnectorClient(endpoint_resolver=lambda: _GATEWAY,
                             header_provider=lambda url: {"Authorization": "Bearer synthetic"})
    plan = PlannedCall(position=0, name=_OUTLOOK_SEND, connector="outlook", tool="OUTLOOK_SEND_EMAIL",
                       arguments={"to_email": "ben@example.com"})
    with pytest.raises(errors.ToolGatewayError) as raised:
        client.execute([plan])
    assert raised.value.status == redirect and not errors.proven_unanswered(raised.value)
    assert [request.method for request in adapter.sent] == ["POST"] and len(adapter.answers) == 1

    adapter.answers, adapter.sent = [_stalled_redirect(redirect), then], []  # the same through dispatch
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    card, out = _sibling_call(_OUTLOOK_SEND, {"to_email": "ben@example.com"})
    assert len(adapter.sent) == 1 and set(out) == {"error"}
    assert f"response failed after HTTP {redirect}" in str(raised.value)
    # The only transmission's answer (anything but 4xx) could not be read: its outcome is unknown.
    assert out["error"] == {"code": "OUTCOME_UNKNOWN", "hint": errors.REPLAY_STOPPED_HINT,
                            "message": errors.FINAL_SEND_UNCERTAIN_MESSAGE.format(failed=" (TRANSPORT_ERROR)")}
    assert card.account_current() is False and _recorded() is None  # answered: the card does not hold


@pytest.mark.parametrize("redirect", [302, 307])
def test_a_followed_redirect_whose_body_stalls_keeps_its_status(monkeypatch, redirect):
    """A route that follows redirects (schemas) records the answer before ``resolve_redirects`` reads it."""
    from tools.connectors.gateway import errors
    from tools.connectors.gateway.client import ConnectorClient

    adapter = _Adapter((redirect, {"Location": f"{_GATEWAY}/v1/connectors/schemas", **_JSON}, None),
                       (200, _JSON, json.dumps({"schemas": {}}).encode()))
    _production_client(monkeypatch, adapter)
    client = ConnectorClient(endpoint_resolver=lambda: _GATEWAY,
                             header_provider=lambda url: {"Authorization": "Bearer synthetic"})
    with pytest.raises(errors.ToolGatewayError) as raised:
        client.schemas(["OUTLOOK_SEND_EMAIL"])
    assert raised.value.status == redirect and not errors.proven_unanswered(raised.value)
    assert len(adapter.sent) == 1 and len(adapter.answers) == 1


def _production_failure(name):
    import requests

    return {"lost-200": (200, _JSON, None), "stalled-502": (502, _JSON, None), "stalled-503": (503, _JSON, None),
            "silent": requests.ConnectionError("reset"), "read-timeout": _read_timeout(), "chunked": _chunked(),
            "refused-connect": _refused_connect(), "connect-timeout": _connect_timeout(),
            "rate-limited": (429, {"Retry-After": "0", **_JSON}, b'{"error": {"code": "RATE_LIMITED"}}')}[name]


@pytest.mark.parametrize("first", ["lost-200", "stalled-502", "stalled-503", "silent", "read-timeout", "chunked",
                                   "rate-limited", "refused-connect", "connect-timeout"])
def test_an_account_change_before_the_real_transports_retry_reports_what_may_have_run(monkeypatch, first):
    """The real transport, the gate's approval and dispatch together: the first POST fails, another call
    records account B, and the guard refuses the same-key retry. Only a 429 (refused, nothing ran) or a
    proven failure to connect may report that the call never ran; every other first attempt (a reset or
    read timeout included) may have completed it."""
    from tools.connectors.gateway import errors

    adapter = _Adapter(_production_failure(first), (200, _JSON, _OK), after_send=_to_b)
    _production_client(monkeypatch, adapter)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert [request.method for request in adapter.sent] == ["POST"] and len(adapter.answers) == 1  # no replay
    assert set(out) == {"error"} and _recorded() == "b@example.com"  # the newer record stands
    if first in ("rate-limited", "refused-connect", "connect-timeout"):
        assert out["error"]["code"] == "APPROVAL_CHANGED" and "hint" not in out["error"]
        assert "changed after it was approved and before it ran" in out["error"]["message"]
    else:
        assert out["error"] == {"code": "OUTCOME_UNKNOWN", "message": errors.REPLAY_STOPPED_MESSAGE,
                                "hint": errors.REPLAY_STOPPED_HINT}
        rendered = json.dumps(out)
        assert "may have completed" in rendered and "before it ran" not in rendered


# ── The real HTTP parser: an answer cut off inside its headers is not silence ──

_HTTP_GATEWAY = "http://tool-gateway.test"  # plain HTTP, so the scripted socket carries the parser's bytes
_PARTIAL_401 = b"HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Le"
_PARTIAL_307 = b"HTTP/1.1 307 Temporary Redirect\r\nLocation: " + _HTTP_GATEWAY.encode() + b"/v1/connectors/exe"
_FULL_401 = (b"HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: 2\r\n"
             b"Connection: close\r\n\r\n{}")


class _Stream(io.RawIOBase):
    """The bytes a connection replies with, then *then* raised (``None`` ends the stream)."""

    def __init__(self, reply, then):
        self.reply, self.then = reply, then

    def readable(self):
        return True

    def readinto(self, buffer):
        if not self.reply:
            if self.then is None:
                return 0
            raise self.then
        count = min(len(buffer), len(self.reply))
        buffer[:count], self.reply = self.reply[:count], self.reply[count:]
        return count


class _Socket:
    """An in-memory socket: it takes the request, and ``http.client`` parses *reply* from it."""

    def __init__(self, reply, then):
        self.stream, self.request = _Stream(reply, then), b""

    def sendall(self, data):
        self.request += bytes(data)

    def makefile(self, mode, *args, **kwargs):
        return io.BufferedReader(self.stream)

    def settimeout(self, timeout):
        pass

    def gettimeout(self):
        return None

    def close(self):
        pass


def _scripted_sockets(monkeypatch, *connections):
    """Each connection ``urllib3`` opens takes the next script: an ``OSError`` raised while connecting
    (``urllib3`` wraps it as it would a real one), or ``(reply bytes, then)`` for an opened socket.
    Returns the sockets opened; no real socket or name lookup is made."""
    from urllib3.util import connection

    scripts, opened = list(connections), []

    def create_connection(address, timeout=None, source_address=None, socket_options=None):
        script = scripts.pop(0)
        if isinstance(script, BaseException):
            opened.append(None)
            raise script
        opened.append(_Socket(*script))
        return opened[-1]

    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(connection, "create_connection", create_connection)
    return opened


_PARSER_SCRIPTS = {
    "partial-401": (_PARTIAL_401, TimeoutError("timed out")),     # status read, headers stall
    "partial-307": (_PARTIAL_307, TimeoutError("timed out")),
    "partial-401-reset": (_PARTIAL_401, ConnectionResetError(104, "Connection reset by peer")),
    "read-timeout": (b"", TimeoutError("timed out")),              # connected, nothing read
    "reset": (b"", ConnectionResetError(104, "Connection reset by peer")),
    "refused": ConnectionRefusedError(111, "Connection refused"),   # never connected
    "connect-timeout": TimeoutError("timed out"),
    "full-401": (_FULL_401, None),
    # A whole 200 status line and headers, then the body cut off by a reset: the call may have run.
    "lost-200-body": (b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 64\r\n\r\n{\"res",
                      ConnectionResetError(104, "Connection reset by peer")),
}


@pytest.mark.parametrize(("script", "proof"), [
    ("partial-401", False), ("partial-307", False), ("partial-401-reset", False), ("read-timeout", False),
    ("reset", False), ("refused", True), ("connect-timeout", True)])
def test_only_a_failure_to_connect_proves_the_real_transport_unanswered(monkeypatch, script, proof):
    """``http.client`` reads the status line before the headers; a stall there raises with no response
    and no ``response`` hook, so only a failure while connecting is proof that nothing answered."""
    import requests

    from tools.connectors.gateway import client as client_mod

    opened = _scripted_sockets(monkeypatch, _PARSER_SCRIPTS[script])
    with pytest.raises(requests.RequestException) as raised:
        client_mod._RequestsTransport().request("POST", f"{_HTTP_GATEWAY}/v1/connectors/execute", json={},
                                                timeout=5)
    assert raised.value.response is None and len(opened) == 1  # the window: no response object survives
    if opened[0] is not None:
        assert opened[0].request.startswith(b"POST /v1/connectors/execute HTTP/1.1")
    assert client_mod._never_connected(raised.value) is proof


def test_a_whole_401_through_the_real_parser_is_an_answer(monkeypatch):
    from tools.connectors.gateway import client as client_mod

    _scripted_sockets(monkeypatch, _PARSER_SCRIPTS["full-401"])
    response = client_mod._RequestsTransport().request("POST", f"{_HTTP_GATEWAY}/v1/connectors/execute", json={},
                                                       timeout=5)
    assert response.status_code == 401


@pytest.mark.parametrize(("scripts", "card_holds"), [
    # The status line arrived, then the headers stalled or reset: retried under the guard, never silence.
    (("partial-401", "refused"), False),
    (("partial-307", "refused"), False),
    (("partial-401-reset", "connect-timeout"), False),
    (("partial-401", "read-timeout"), False),
    # Connected and then cut off before any byte: still no proof that nothing answered.
    (("read-timeout", "refused"), False),
    (("reset", "refused"), False),
    (("refused", "read-timeout"), False),
    (("refused", "reset"), False),
    # Proven pre-connect failures on every attempt: nothing answered, the card stands.
    (("refused", "refused"), True),
    (("connect-timeout", "refused"), True),
    (("refused", "connect-timeout"), True),
    # A proven pre-connect failure, then the retry's 200 whose body was cut off: the retry may have run.
    (("refused", "lost-200-body"), False),
    (("connect-timeout", "lost-200-body"), False),
], ids=lambda value: "-then-".join(value) if isinstance(value, tuple) else None)
def test_an_answer_cut_off_in_its_headers_does_not_keep_a_stale_card(monkeypatch, scripts, card_holds):
    """A card names account A; the request's first attempt is answered with a status the parser cannot
    finish, and its guarded same-key retry is silent. Only proven pre-connect failures keep A."""
    from tools.connectors.gateway import errors

    opened = _scripted_sockets(monkeypatch, *(_PARSER_SCRIPTS[name] for name in scripts))
    _production_client(monkeypatch, None, origin=_HTTP_GATEWAY)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    card, out = _sibling_call(_OUTLOOK_SEND, {"to_email": "ben@example.com"})
    assert len(opened) == 2 and set(out) == {"error"}
    keys = {sock.request.lower().split(b"x-idempotency-key: ", 1)[1].split(b"\r\n", 1)[0]
            for sock in opened if sock is not None}
    assert len(keys) <= 1  # the retry reuses the first attempt's key
    assert card.account_current() is card_holds
    assert _recorded() == ("a@example.com" if card_holds else None)
    if card_holds:  # every attempt proven never to connect: the ordinary failure
        assert out["error"]["code"] == "PROVIDER_ERROR" and "not proven unanswered" not in out["error"]["message"]
    elif scripts[0] in ("refused", "connect-timeout"):  # only the final transmission may have run the call
        assert out["error"] == {"code": "OUTCOME_UNKNOWN", "hint": errors.REPLAY_STOPPED_HINT,
                                "message": errors.FINAL_SEND_UNCERTAIN_MESSAGE.format(failed=" (TRANSPORT_ERROR)")}
    else:  # the cut-off first attempt may have run the call: the failed retry asks for nothing again
        assert out["error"]["code"] == "OUTCOME_UNKNOWN" and "(TRANSPORT_ERROR)" in out["error"]["message"]


def test_a_cut_off_401_then_a_silent_retry_does_not_pass_a_stale_approval(monkeypatch):
    """The reported sequence end to end: an approval names A, the send is answered 401 cut off in its
    headers, the guarded retry is refused a connection. The sign-in refusal drops A, not keep it."""
    opened = _scripted_sockets(monkeypatch, _PARSER_SCRIPTS["partial-401"], _PARSER_SCRIPTS["refused"])
    _production_client(monkeypatch, None, origin=_HTTP_GATEWAY)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    from tools.connectors.gateway import errors

    assert len(opened) == 2 and set(out) == {"error"}
    assert out["error"] == {"code": "OUTCOME_UNKNOWN", "hint": errors.REPLAY_STOPPED_HINT,
                            "message": errors.EARLIER_SEND_UNCERTAIN_MESSAGE.format(failed=" (TRANSPORT_ERROR)")}
    assert _recorded() is None
