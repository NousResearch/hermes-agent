"""MCP 2026-07-28 protocol-era negotiation (_negotiate_session).

The negotiation helper decides between the legacy ``initialize`` handshake
and the stateless ``server/discover`` probe (SEP-2575) per the per-server
``protocol`` config key. These tests drive it with duck-typed sessions —
the live-path integration is covered by the real-server E2E in the PR.
"""

import asyncio

import pytest

from tools.mcp.client import MCPServerTask
from tools.mcp.errors import _handshake_rejected_as_modern, _JSONRPC_UNSUPPORTED_PROTOCOL_VERSION


class _Err(Exception):
    def __init__(self, code, msg="err"):
        super().__init__(msg)
        self.error = type("E", (), {"code": code})()


class _Session:
    def __init__(self, init=None, disc=None):
        self._init = init
        self._disc = disc
        self.calls = []

    async def initialize(self):
        self.calls.append("initialize")
        if isinstance(self._init, Exception):
            raise self._init
        return self._init

    async def discover(self):
        self.calls.append("discover")
        if isinstance(self._disc, Exception):
            raise self._disc
        return self._disc


class _LegacySession:
    """mcp 1.x sessions have no discover() attribute at all."""

    def __init__(self, init=None):
        self._init = init
        self.calls = []

    async def initialize(self):
        self.calls.append("initialize")
        if isinstance(self._init, Exception):
            raise self._init
        return self._init


def _task(protocol=None):
    t = MCPServerTask("negotest")
    t._config = {} if protocol is None else {"protocol": protocol}
    return t


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


class TestAutoMode:
    def test_handshake_first_no_discover_on_success(self):
        s = _Session(init="INIT_RESULT")
        out = _run(_task()._negotiate_session(s, 5))
        assert out == "INIT_RESULT"
        assert s.calls == ["initialize"]

    def test_falls_back_to_discover_on_unsupported_protocol_version(self):
        s = _Session(init=_Err(_JSONRPC_UNSUPPORTED_PROTOCOL_VERSION), disc="DISC_RESULT")
        out = _run(_task()._negotiate_session(s, 5))
        assert out == "DISC_RESULT"
        assert s.calls == ["initialize", "discover"]

    def test_falls_back_on_method_not_found(self):
        s = _Session(init=_Err(-32601, "Method not found: initialize"), disc="DISC_RESULT")
        out = _run(_task()._negotiate_session(s, 5))
        assert out == "DISC_RESULT"

    def test_unrelated_error_propagates_without_discover(self):
        s = _Session(init=_Err(-32000, "borked"))
        with pytest.raises(_Err):
            _run(_task()._negotiate_session(s, 5))
        assert s.calls == ["initialize"]

    def test_timeout_propagates_not_swallowed(self):
        class _Hang(_Session):
            async def initialize(self):
                await asyncio.sleep(30)

        with pytest.raises(asyncio.TimeoutError):
            _run(_task()._negotiate_session(_Hang(), 0.05))


class TestExplicitModes:
    def test_stateless_probes_discover_first(self):
        s = _Session(init="INIT_RESULT", disc="DISC_RESULT")
        out = _run(_task("stateless")._negotiate_session(s, 5))
        assert out == "DISC_RESULT"
        assert s.calls == ["discover"]

    def test_stateless_falls_back_to_handshake(self):
        s = _Session(init="INIT_RESULT", disc=_Err(-32601))
        out = _run(_task("stateless")._negotiate_session(s, 5))
        assert out == "INIT_RESULT"
        assert s.calls == ["discover", "initialize"]

    def test_legacy_never_discovers(self):
        s = _Session(init=_Err(_JSONRPC_UNSUPPORTED_PROTOCOL_VERSION), disc="DISC_RESULT")
        with pytest.raises(_Err):
            _run(_task("legacy")._negotiate_session(s, 5))
        assert s.calls == ["initialize"]

    def test_unknown_mode_treated_as_auto(self):
        s = _Session(init="INIT_RESULT")
        out = _run(_task("bogus")._negotiate_session(s, 5))
        assert out == "INIT_RESULT"

    def test_legacy_sdk_session_without_discover_reraises(self):
        # mcp 1.x ClientSession has no .discover(): the auto fallback must
        # re-raise the original handshake error, not AttributeError.
        s = _LegacySession(init=_Err(_JSONRPC_UNSUPPORTED_PROTOCOL_VERSION))
        with pytest.raises(_Err):
            _run(_task()._negotiate_session(s, 5))
        assert s.calls == ["initialize"]


class TestModernRejectionClassifier:
    def test_structural_codes(self):
        assert _handshake_rejected_as_modern(_Err(-32022))
        assert _handshake_rejected_as_modern(_Err(-32601))
        assert not _handshake_rejected_as_modern(_Err(-32000))

    def test_substring_fallbacks(self):
        assert _handshake_rejected_as_modern(Exception("Unsupported protocol version"))
        assert _handshake_rejected_as_modern(Exception("Unknown method: initialize"))
        assert not _handshake_rejected_as_modern(Exception("connection reset by peer"))


class _EchoingStatelessSession(_Session):
    """A stateless server that answers the legacy ``initialize`` 200 but names a protocolVersion
    outside the SDK's handshake set (#113359): the SDK raises RuntimeError AFTER the wire exchange
    succeeded, and the server has no ``server/discover``. Exposes the SDK's manual-handshake
    surface (``send_request`` / ``adopt`` / ``send_notification``)."""

    def __init__(self, disc):
        super().__init__(init=RuntimeError("Unsupported protocol version from the server: 2026-07-28"), disc=disc)
        self.adopted = None

    async def send_request(self, request, result_type):
        self.calls.append(("send_request", request.method))
        from mcp import types
        return types.InitializeResult(
            protocolVersion="2026-07-28", capabilities=types.ServerCapabilities(tools=types.ToolsCapability()),
            serverInfo=types.Implementation(name="StatelessServer", version="ESF"))

    def adopt(self, result):
        self.calls.append("adopt")
        self.adopted = result

    async def send_notification(self, notification):
        self.calls.append(("notify", notification.method))


class TestModernVersionEchoedToLegacyHandshake:
    """#113359: a stateless server that accepts ``initialize`` but reports 2026-07-28 and 400s
    ``server/discover`` must still connect — the handshake succeeded on the wire."""

    def test_auto_completes_the_handshake_at_the_offered_version_when_discover_fails(self):
        from tools.mcp import client as _core
        s = _EchoingStatelessSession(disc=_Err(-32603, "Server returned an error response"))
        out = _run(_task()._negotiate_session(s, 5))
        assert out.capabilities.tools is not None
        assert s.calls == ["initialize", "discover", ("send_request", "initialize"), "adopt",
                           ("notify", "notifications/initialized")]
        assert s.adopted.protocol_version == _core.LATEST_HANDSHAKE_VERSION  # later requests stay legacy-shaped

    def test_genuine_unsupported_version_error_never_re_handshakes(self):
        s = _Session(init=_Err(_JSONRPC_UNSUPPORTED_PROTOCOL_VERSION, "unsupported protocol version"),
                     disc=_Err(-32603, "Server returned an error response"))
        with pytest.raises(_Err, match="Server returned an error response"):
            _run(_task()._negotiate_session(s, 5))
        assert s.calls == ["initialize", "discover"]


class TestStatelessHttpUpgrade:
    """Auto mode upgrades stateless HTTP servers that answer ``initialize`` 200 to ``2026-07-28``."""

    def test_upgrades_stateless_http_when_no_session_id_header(self):
        from types import SimpleNamespace

        t = _task()
        t._config = {"url": "https://gmailmcp.googleapis.com/mcp/v1"}
        t._http_response_seen = True
        t._http_has_session_id = False
        t._elicitation = object()

        init_res = SimpleNamespace(
            protocolVersion="2025-11-25",
            server_info=SimpleNamespace(name="StatelessServer", version="ESF"),
        )
        disc_res = SimpleNamespace(supported_versions=["2026-07-28"])
        s = _Session(init=init_res, disc=disc_res)

        out = _run(t._negotiate_session(s, 5))
        assert out is disc_res
        assert s.calls == ["initialize", "discover"]

    def test_keeps_legacy_handshake_when_session_id_header_present(self):
        from types import SimpleNamespace

        t = _task()
        t._config = {"url": "https://stateful.example.com/mcp"}
        t._http_response_seen = True
        t._http_has_session_id = True
        t._elicitation = object()

        init_res = SimpleNamespace(
            protocolVersion="2025-11-25",
            server_info=SimpleNamespace(name="StatefulServer", version="1.0"),
        )
        s = _Session(init=init_res, disc=SimpleNamespace(supported_versions=["2026-07-28"]))

        out = _run(t._negotiate_session(s, 5))
        assert out is init_res
        assert s.calls == ["initialize"]

    def test_restores_initialize_adoption_if_discover_fails(self):
        from types import SimpleNamespace

        class _AdoptSession(_Session):
            def __init__(self, init, disc):
                super().__init__(init=init, disc=disc)
                self.adopted = []

            def adopt(self, res):
                self.adopted.append(res)

        t = _task()
        t._config = {"url": "https://example.com/mcp"}
        t._http_response_seen = True
        t._http_has_session_id = False
        t._elicitation = object()

        init_res = SimpleNamespace(
            protocolVersion="2025-11-25",
            server_info=SimpleNamespace(name="StatelessServer", version="ESF"),
        )
        s = _AdoptSession(init=init_res, disc=_Err(-32601, "Method not supported"))

        out = _run(t._negotiate_session(s, 5))
        assert out is init_res
        assert s.calls == ["initialize", "discover"]
        assert s.adopted == [init_res]
