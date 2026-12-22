"""Test that start_server configures ws-ping keepalive.

The server now uses uvicorn.Server directly (not uvicorn.run) so we stub
Config + Server + asyncio.run to capture kwargs without starting an event loop.
"""

import asyncio
import contextlib
import sys

import pytest
import uvicorn

from hermes_cli import web_server


def _stub_uvicorn(monkeypatch):
    """Replace uvicorn.Config/Server with fakes so start_server returns
    immediately.  Returns a dict with captured Config kwargs."""
    captured: dict = {}

    class _FakeConfig:
        loaded = True
        host = "127.0.0.1"
        port = 8000
        _loop_factory = None

        def __init__(self, *args, **kwargs):
            captured.update(kwargs)

        def load(self):
            pass

        def get_loop_factory(self):
            return self._loop_factory

        class lifespan_class:
            should_exit = False
            state: dict = {}

            def __init__(self, *a, **kw):
                pass

            async def startup(self):
                pass

            async def shutdown(self):
                pass

    class _FakeServer:
        should_exit = False
        started = True
        servers: list = []
        lifespan = None

        @staticmethod
        def capture_signals():
            return contextlib.nullcontext()

        async def startup(self, sockets=None):
            pass

        async def main_loop(self):
            # uvicorn's main_loop returns only once should_exit is set; the retirement
            # watchdogs start_server arms poll exactly that flag to stop.
            self.should_exit = True

        async def shutdown(self, sockets=None):
            pass

    # The SSH-isolated tracker lives on the process-global app: without this every later
    # start_server in the worker re-arms the idle and code-skew watchdog threads.
    monkeypatch.setattr(web_server.app.state, "ssh_isolated_clients", None, raising=False)
    # No test here asserts on the idle/code-skew watchdogs; real ones outlive the test
    # by a 15-30 s poll and spill into the next test in the worker.
    monkeypatch.setattr("hermes_cli.web_server_idle_exit.start_idle_watchdog", lambda *a, **kw: None)
    monkeypatch.setattr("hermes_cli.web_server_skew_exit.start_code_skew_watchdog", lambda *a, **kw: None)
    monkeypatch.setattr(uvicorn, "Config", _FakeConfig)
    monkeypatch.setattr(uvicorn, "Server", lambda config: _FakeServer())
    return captured


def test_start_server_applies_process_local_ssh_bootstrap_state(monkeypatch, tmp_path):
    captured = _stub_uvicorn(monkeypatch)
    owner_watchdogs: list[dict] = []
    monkeypatch.setattr("hermes_cli.web_server_owner_exit.start_owner_watchdog",
                        lambda server, **kw: owner_watchdogs.append(kw))
    lock_path = tmp_path / "backend.lock.json"

    def serve(**extra):
        web_server.start_server(
            host="127.0.0.1",
            port=0,
            open_browser=False,
            ssh_session_token="s" * 64,
            ssh_owner_nonce="0123456789abcdef",
            **extra,
        )

    serve(ssh_lock_path=lock_path)

    assert web_server._SESSION_TOKEN == "s" * 64
    assert web_server._SSH_OWNER_NONCE == "0123456789abcdef"
    assert captured["port"] == 0
    # The Desktop's ownership lock arms supersession retirement (#132034); no lock path, no watchdog.
    assert owner_watchdogs == [{"lock_path": lock_path, "nonce": "0123456789abcdef"}]
    serve()
    assert len(owner_watchdogs) == 1


def test_start_server_disables_ws_ping_on_loopback(monkeypatch):
    """Loopback binds (the Desktop case) MUST disable uvicorn's protocol-level
    keepalive ping so an event-loop stall can never trigger a false disconnect.

    uvicorn's ws ping runs on the same event loop as agent turns. A single
    synchronous GIL-holding call on a worker thread can starve that loop for
    minutes, so the loop can't process the pong and uvicorn kills an
    otherwise-healthy local connection (#53773 "event loop stalled 226.3s",
    #48445/#50005). On loopback there is no network/proxy path where a
    half-open connection can occur — a dead local client tears the socket down
    with a real FIN/RST that surfaces as WebSocketDisconnect regardless — so
    the ping provides no liveness value and only harms. Assert it is disabled.
    """
    captured = _stub_uvicorn(monkeypatch)

    # Loopback bind => no auth gate, so this reaches the Config constructor.
    web_server.start_server(host="127.0.0.1", port=0, open_browser=False)

    assert captured["ws_ping_interval"] is None
    assert captured["ws_ping_timeout"] is None
    # Per-frame zlib on the loop buys nothing on loopback and was the largest loop cost under load.
    assert captured["ws_per_message_deflate"] is False


def test_start_server_accepts_base64_desktop_attachments_above_preview_limit(monkeypatch):
    """The gateway frame cap must fit the Desktop attachment default after
    base64 expansion and JSON framing; uvicorn's 16 MiB default would reject
    the request before ``file.attach`` can stage it.
    """
    captured = _stub_uvicorn(monkeypatch)

    web_server.start_server(host="127.0.0.1", port=0, open_browser=False)

    raw_attachment_bytes = 256 * 1024 * 1024
    base64_bytes = ((raw_attachment_bytes + 2) // 3) * 4
    assert captured["ws_max_size"] > base64_bytes


def test_start_server_enables_ws_ping_for_half_open_detection(monkeypatch):
    """Non-loopback (public) binds MUST keep the ws ping enabled so half-open
    connections (reverse-proxy 524, dropped Cloudflare Tunnel) raise
    WebSocketDisconnect into the reaping path (#32377).

    The invariant asserted here is that ping stays enabled (non-None, positive)
    and the timeout is never shorter than the interval — not a frozen literal,
    which churns every time the window is retuned. Loopback disables the ping
    (see test_start_server_disables_ws_ping_on_loopback); this covers the
    public-bind half-open case, so the auth gate is active here.
    """
    captured = _stub_uvicorn(monkeypatch)

    # Non-loopback bind so the _is_loopback branch selects the enabled-ping
    # window. Neutralize the auth gate so start_server reaches uvicorn.Config
    # without requiring a registered provider (a real public bind would raise
    # SystemExit here). The ping window keys off the host, not the auth flag.
    monkeypatch.setattr(web_server, "should_require_auth", lambda *a, **k: False)
    web_server.start_server(host="0.0.0.0", port=0, open_browser=False)

    assert captured["ws_ping_interval"] and captured["ws_ping_interval"] > 0
    assert captured["ws_ping_timeout"] and captured["ws_ping_timeout"] > 0
    assert captured["ws_ping_timeout"] >= captured["ws_ping_interval"]
    assert captured.get("ws_per_message_deflate", True) is True  # a remote peer keeps compression (uvicorn default)


@pytest.mark.platforms("windows")
def test_start_server_runs_on_uvicorns_loop_factory(monkeypatch):
    """The dashboard/desktop backend must serve uvicorn on the loop *uvicorn*
    selects, not the interpreter default.

    On Windows ``asyncio.run`` defaults to a ProactorEventLoop, but uvicorn's
    socket-serving stack forces a SelectorEventLoop on win32
    (``uvicorn/loops/asyncio.py``). Serving on the proactor loop binds a socket
    that never accepts — the backend prints "Skipping web UI build" and hangs
    forever with the port LISTENING but no TCP handshake (#50641). We fix that
    by routing the serve call through ``uvicorn._compat.asyncio_run`` with
    ``config.get_loop_factory()`` — exactly what ``uvicorn.Server.run`` does.

    This asserts the behavioral contract: on Windows the loop factory the runner
    receives is the one uvicorn's own Config produced, and bare ``asyncio.run``
    is never the serve path when the loop-factory runner exists.

    Windows-only: faking ``sys.platform`` selected the branch but left the
    proactor/selector loop policy this exists for entirely absent.
    """
    _stub_uvicorn(monkeypatch)

    # The fake Config (installed by _stub_uvicorn) returns its ``_loop_factory``
    # from get_loop_factory(). Pin a sentinel so we can assert it is threaded
    # through to the runner unchanged.
    sentinel_factory = object()
    monkeypatch.setattr(uvicorn.Config, "_loop_factory", sentinel_factory, raising=False)

    seen: dict = {}

    def _fake_runner(coro, *, loop_factory=None):
        seen["loop_factory"] = loop_factory
        coro.close()  # drain without an event loop

    monkeypatch.setattr("uvicorn._compat.asyncio_run", _fake_runner, raising=False)

    # Bare asyncio.run must NOT be the serve path on Windows when the
    # loop-factory runner is importable.
    called_bare = {"hit": False}

    def _guard_asyncio_run(coro):
        called_bare["hit"] = True
        coro.close()

    monkeypatch.setattr(asyncio, "run", _guard_asyncio_run)

    web_server.start_server(host="127.0.0.1", port=0, open_browser=False)

    assert seen.get("loop_factory") is sentinel_factory, (
        "start_server must pass uvicorn's get_loop_factory() result to the "
        "runner so Windows serves on a SelectorEventLoop"
    )
    assert called_bare["hit"] is False, (
        "start_server must not fall back to bare asyncio.run when uvicorn's "
        "loop-factory runner is available"
    )




def test_start_server_treats_posix_keyboardinterrupt_as_clean_shutdown(monkeypatch):
    """Ctrl+C is the normal foreground-dashboard shutdown path.

    Uvicorn re-raises captured SIGINT as ``KeyboardInterrupt`` after it has
    restored the original signal handlers.  The dashboard should treat that as a
    clean user-requested shutdown instead of leaking a traceback to the terminal.
    """
    _stub_uvicorn(monkeypatch)

    def _raise_keyboard_interrupt(coro):
        coro.close()
        raise KeyboardInterrupt

    monkeypatch.setattr(asyncio, "run", _raise_keyboard_interrupt)

    # Catch rather than let it escape: pytest treats a propagating
    # KeyboardInterrupt as a session abort, not a test failure, so a
    # regression here would kill the run instead of reporting red.
    try:
        web_server.start_server(host="127.0.0.1", port=0, open_browser=False)
    except KeyboardInterrupt:
        pytest.fail(
            "start_server must treat serve-time KeyboardInterrupt as a clean "
            "shutdown, not propagate it"
        )


@pytest.mark.platforms("windows")
def test_start_server_treats_windows_keyboardinterrupt_as_clean_shutdown(monkeypatch):
    """Console Ctrl+C on the Windows loop-factory branch is a clean exit too.

    Same bug class as the POSIX branch: ``capture_signals()`` re-raises the
    captured SIGINT after graceful shutdown, which surfaces as
    ``KeyboardInterrupt`` out of the loop-factory runner.  The serve call must
    swallow exactly that and return.

    Windows-only per the no-platform-faking rule (tests/conftest.py): the
    branch is selected by the real host, and the runner import
    (``uvicorn._compat.asyncio_run``) resolves inside ``start_server``, after
    the monkeypatch below is installed.
    """
    _stub_uvicorn(monkeypatch)

    def _raise_keyboard_interrupt(coro, *, loop_factory=None):
        coro.close()
        raise KeyboardInterrupt

    monkeypatch.setattr(
        "uvicorn._compat.asyncio_run", _raise_keyboard_interrupt, raising=False
    )

    try:
        web_server.start_server(host="127.0.0.1", port=0, open_browser=False)
    except KeyboardInterrupt:
        pytest.fail(
            "start_server must treat serve-time KeyboardInterrupt as a clean "
            "shutdown on the Windows branch, not propagate it"
        )


@pytest.mark.platforms("windows")
def test_start_server_treats_windows_fallback_keyboardinterrupt_as_clean_shutdown(
    monkeypatch,
):
    """The pre-0.36 fallback runner shares the clean Ctrl+C contract.

    When ``uvicorn._compat.asyncio_run`` is unavailable (uvicorn predates the
    loop-factory API), the Windows branch falls back to bare ``asyncio.run``
    under a hand-installed selector policy — still inside the same
    ``capture_signals()`` re-raise, so its ``KeyboardInterrupt`` must be
    swallowed identically. Forcing the ``_compat`` import to fail (None in
    ``sys.modules`` halts the import) is what actually selects the fallback:
    merely patching ``asyncio.run`` alongside a successful import would leave
    this path untested.
    """
    _stub_uvicorn(monkeypatch)

    monkeypatch.setitem(sys.modules, "uvicorn._compat", None)

    def _raise_keyboard_interrupt(coro):
        coro.close()
        raise KeyboardInterrupt

    monkeypatch.setattr(asyncio, "run", _raise_keyboard_interrupt)

    try:
        web_server.start_server(host="127.0.0.1", port=0, open_browser=False)
    except KeyboardInterrupt:
        pytest.fail(
            "start_server must treat serve-time KeyboardInterrupt as a clean "
            "shutdown on the Windows pre-0.36 fallback, not propagate it"
        )


def test_start_server_bounds_graceful_shutdown_within_desktop_kill_budget(monkeypatch):
    """uvicorn's default timeout_graceful_shutdown=None waits on lingering
    ASGI tasks forever, so the single SIGTERM Desktop sends (no second signal
    to force-exit) hangs the backend until it is orphaned past the desktop's
    ~5s SIGKILL budget (#76244). The configured bound must be positive and
    stay under that kill budget.
    """
    captured = _stub_uvicorn(monkeypatch)

    web_server.start_server(host="127.0.0.1", port=0, open_browser=False)

    assert 0 < captured["timeout_graceful_shutdown"] < 5


def test_shutdown_returns_when_lingering_task_never_completes(monkeypatch):
    """Behavior-level #76244 regression: with the production Config kwargs, a
    live ASGI task that never finishes (a mid-turn request) must not make
    Server.shutdown() hang — the orphan forensics (sockets closed, worker
    threads parked, event loop never returning) is exactly that unbounded
    task wait. shutdown() must honour the grace window, then cancel the
    lingerer and return instead of waiting forever.
    """
    # Real classes grabbed before the stub replaces them (monkeypatch patches
    # uvicorn.Config/Server for the whole test, which is exactly how the
    # production kwargs get captured without binding a port).
    real_config, real_server = uvicorn.Config, uvicorn.Server
    captured = _stub_uvicorn(monkeypatch)
    web_server.start_server(host="127.0.0.1", port=0, open_browser=False)
    bound = captured.get("timeout_graceful_shutdown")
    assert bound is not None, "graceful shutdown must be bounded (#76244)"

    async def _linger():
        await asyncio.Event().wait()

    async def scenario():
        # Real uvicorn objects built from the production kwargs. The ASGI app
        # is unused on the task-wait path and lifespan="off" isolates the
        # lifespan handshake (which needs a started server), keeping the test
        # focused on the task-wait bound.
        config = real_config(None, lifespan="off", **captured)
        server = real_server(config)
        # startup() owns the servers list; empty mirrors the #76244 forensic
        # state (sockets already closed, only the lingering task remains).
        # LifespanOff makes the lifespan shutdown a no-op: its handshake needs
        # a started server and is not what this test is about.
        from uvicorn.lifespan.off import LifespanOff

        server.servers = []
        server.lifespan = LifespanOff(config)
        lingerer = asyncio.ensure_future(_linger())
        server.server_state.tasks.add(lingerer)
        loop = asyncio.get_running_loop()
        start = loop.time()
        # Pre-fix this never returns (timeout=None) until wait_for aborts.
        await asyncio.wait_for(server.shutdown(), timeout=bound + 5)
        # shutdown() requests the cancel on timeout; the CancelledError is
        # delivered on the lingerer's next loop pass, so yield once before
        # asserting the cancellation actually landed.
        with contextlib.suppress(asyncio.CancelledError):
            await lingerer
        elapsed = loop.time() - start
        assert elapsed >= bound, "the grace window must be honoured, not skipped"
        assert elapsed < bound + 5, "shutdown must be bounded by the grace timeout"
        assert lingerer.cancelled(), "the lingering task must be cancelled, not leaked"

    asyncio.run(scenario())


@pytest.mark.parametrize("host, auth_required, deflate", [
    ("127.0.0.1", False, False),  # local gateway session listener: no compression
    ("0.0.0.0", True, True),      # LAN bind keeps it
    ("127.0.0.1", True, True),    # loopback behind a public URL / tunnel: remote clients keep it
])
def test_gateway_listener_compresses_only_for_remote_peers(host, auth_required, deflate):
    """``build_listener_server`` (the gateway's session WebSocket) compresses frames only when the
    client is remote. uvicorn runs permessage-deflate on the event loop for every frame, and the
    gateway sends one frame per streamed token of every running session."""
    from hermes_cli.web_server_lifecycle import build_listener_server

    config, _server = build_listener_server(lambda scope, receive, send: None, host, 0,
                                            auth_required=auth_required)
    assert config.ws_per_message_deflate is deflate


# --------------------------------------------------------------------------------------
# Strike-policy wiring (#165247): the policy reaches uvicorn through each builder's ``ws=``.
#
# The strike behaviour lives in web_server_keepalive and is tested on the real transport in
# tests/tui_gateway/test_ws_keepalive_strikes.py; these tests own only the question the rest of
# the suite cannot answer: does a listener built by PRODUCTION code actually get the policy, or
# does it get uvicorn's single-strike default? Both arms pin that per builder, so deleting the
# ``ws=`` argument from either builder is red. The gate's own base resolution is forced so the
# verdict does not depend on which uvicorn the test runner happens to have installed.
# --------------------------------------------------------------------------------------

_DEFAULT_PING = {"dashboard": {"ws_ping_interval": 20.0, "ws_ping_timeout": 20.0}}
_TUNNEL_PING = {"dashboard": {"ws_ping_interval": 60.0, "ws_ping_timeout": 600.0}}


class _FakeSansioBase:
    """A sansio transport shaped like the one the strike policy extends (hooks present)."""

    def send_keepalive_ping(self): pass

    def keepalive_timeout(self): pass

    def handle_pong(self, event): pass


@contextlib.contextmanager
def _sansio_transport_available(monkeypatch):
    """Force the capability gate open: a 20/20 bind must produce the strike class, whatever
    uvicorn this runner installed (an older uvicorn's sansio has no keepalive to extend)."""
    from hermes_cli import web_server_keepalive as keepalive

    monkeypatch.setattr(keepalive, "_sansio_strike_base", lambda: _FakeSansioBase)
    monkeypatch.setattr(keepalive, "_STRIKE_PROTOCOLS", {})
    yield _FakeSansioBase


def _is_uvicorns_own_transport_under_the_drain_guard(ws) -> bool:
    """What a listener must hand uvicorn when no strike policy applies, judged from the class itself
    (no keepalive helper imported): uvicorn's own ``ws="auto"`` transport, not swapped for the
    strike class, with the drain guard on top (a frozen client sends no FIN, so a bare ``"auto"``
    holds its socket forever). The guard is the hermes override of the connection lifecycle that
    samples the peer from ``connection_made`` (``_check_drain`` resets a confirmed stall) and stops
    sampling in ``connection_lost``."""
    from uvicorn.protocols.websockets.auto import AutoWebSocketsProtocol as own

    if not (isinstance(ws, type) and own is not None and issubclass(ws, own) and ws is not own):
        return False
    if _FakeSansioBase in ws.__mro__:  # the strike class, not uvicorn's own transport
        return False
    return all(getattr(ws, hook) is not getattr(own, hook)
               and getattr(ws, hook).__module__.startswith("hermes_cli.")
               for hook in ("connection_made", "connection_lost"))


def test_dashboard_builder_passes_the_strike_policy_to_uvicorn(monkeypatch):
    """``web_server._build_uvicorn_server`` is the standalone serve/dashboard listener.
    Non-loopback 20/20 must hand uvicorn the strike class; loopback (pings off) and the SSH-tunnel
    60/600 cadence (one cycle already owns the detection budget) must hand it uvicorn's own
    transport (drain guard only)."""
    from hermes_cli import web_server as ws_mod

    monkeypatch.setattr(ws_mod.app.state, "auth_required", False, raising=False)
    monkeypatch.setattr(ws_mod, "load_config", lambda: dict(_DEFAULT_PING))
    with _sansio_transport_available(monkeypatch) as base:
        remote, _ = ws_mod._build_uvicorn_server("0.0.0.0", 0)
        assert isinstance(remote.ws, type) and issubclass(remote.ws, base), (
            "a non-loopback dashboard listener is missing the strike policy")

        local, _ = ws_mod._build_uvicorn_server("127.0.0.1", 0)
        assert _is_uvicorns_own_transport_under_the_drain_guard(local.ws) and local.ws_ping_interval is None

        try:
            tunnel, _ = ws_mod._build_uvicorn_server("127.0.0.1", 0, ssh_isolated=True)
            assert _is_uvicorns_own_transport_under_the_drain_guard(tunnel.ws), "the SSH-tunnel cadence keeps the transport's own single cycle"
            assert (tunnel.ws_ping_interval, tunnel.ws_ping_timeout) == (60.0, 600.0)
        finally:
            ws_mod.app.state._state.pop("ssh_isolated_clients", None)  # process-global app: never leak


def test_gateway_listener_builder_passes_the_strike_policy_to_uvicorn(monkeypatch):
    """Same contract for ``web_server_lifecycle.build_listener_server``, the builder the gateway's
    session listener and its Webapp listener are built by."""
    from hermes_cli import config as config_mod
    from hermes_cli.web_server_lifecycle import build_listener_server

    monkeypatch.setattr(config_mod, "load_config", lambda: dict(_DEFAULT_PING))
    with _sansio_transport_available(monkeypatch) as base:
        remote, _ = build_listener_server(lambda scope, receive, send: None, "0.0.0.0", 0,
                                          auth_required=True)
        assert isinstance(remote.ws, type) and issubclass(remote.ws, base), (
            "a non-loopback gateway listener is missing the strike policy")

        local, _ = build_listener_server(lambda scope, receive, send: None, "127.0.0.1", 0,
                                         auth_required=False)
        assert _is_uvicorns_own_transport_under_the_drain_guard(local.ws) and local.ws_ping_interval is None

    monkeypatch.setattr(config_mod, "load_config", lambda: dict(_TUNNEL_PING))
    with _sansio_transport_available(monkeypatch):
        slow, _ = build_listener_server(lambda scope, receive, send: None, "0.0.0.0", 0,
                                        auth_required=True)
        assert _is_uvicorns_own_transport_under_the_drain_guard(slow.ws), "a cadence that cannot fit two cycles under the cap keeps the transport"


# --------------------------------------------------------------------------------------
# #88617: a 0.0.0.0 bind that only local clients reach can turn the server ping off from
# config.yaml (``dashboard.ws_ping_interval: null`` or ``0``, same for ``ws_ping_timeout``).
# Both builders read the setting through one shared parser, so they cannot drift.
# --------------------------------------------------------------------------------------

_PING_OFF_CONFIGS = [
    pytest.param({"ws_ping_interval": None}, id="interval-null"),
    pytest.param({"ws_ping_interval": 0}, id="interval-zero"),
    pytest.param({"ws_ping_timeout": None}, id="timeout-null"),
    pytest.param({"ws_ping_timeout": 0}, id="timeout-zero"),
    pytest.param({"ws_ping_interval": 0.0, "ws_ping_timeout": None}, id="both-off"),
]


def _dashboard_builder(monkeypatch, dash: dict):
    from hermes_cli import web_server as ws_mod

    monkeypatch.setattr(ws_mod.app.state, "auth_required", False, raising=False)
    monkeypatch.setattr(ws_mod, "load_config", lambda: {"dashboard": dict(dash)})
    return lambda host: ws_mod._build_uvicorn_server(host, 0)[0]


def _gateway_builder(monkeypatch, dash: dict):
    from hermes_cli import config as config_mod
    from hermes_cli.web_server_lifecycle import build_listener_server

    monkeypatch.setattr(config_mod, "load_config", lambda: {"dashboard": dict(dash)})
    return lambda host: build_listener_server(lambda scope, receive, send: None, host, 0,
                                              auth_required=True)[0]


_BUILDERS = [pytest.param(_dashboard_builder, id="serve-dashboard"),
             pytest.param(_gateway_builder, id="gateway-listener")]


@pytest.mark.parametrize("builder", _BUILDERS)
@pytest.mark.parametrize("dash", _PING_OFF_CONFIGS)
def test_explicit_null_or_zero_turns_server_pings_off_on_a_non_loopback_bind(monkeypatch, builder, dash):
    config = builder(monkeypatch, dash)("0.0.0.0")
    assert (config.ws_ping_interval, config.ws_ping_timeout) == (None, None)
    assert _is_uvicorns_own_transport_under_the_drain_guard(config.ws)


@pytest.mark.parametrize("builder", _BUILDERS)
def test_unset_ping_keys_keep_the_20s_default_on_a_non_loopback_bind(monkeypatch, builder):
    config = builder(monkeypatch, {})("0.0.0.0")
    assert (config.ws_ping_interval, config.ws_ping_timeout) == (20.0, 20.0)


@pytest.mark.parametrize("builder", _BUILDERS)
@pytest.mark.parametrize("dash", [{"ws_ping_interval": "soon"}, {"ws_ping_interval": -5}])
def test_unusable_ping_values_fall_back_to_the_default(monkeypatch, builder, dash):
    config = builder(monkeypatch, dash)("0.0.0.0")
    assert (config.ws_ping_interval, config.ws_ping_timeout) == (20.0, 20.0)


@pytest.mark.parametrize("builder", _BUILDERS)
def test_loopback_binds_never_ping_whatever_the_config_says(monkeypatch, builder):
    config = builder(monkeypatch, {"ws_ping_interval": 5.0, "ws_ping_timeout": 5.0})("127.0.0.1")
    assert (config.ws_ping_interval, config.ws_ping_timeout) == (None, None)
    assert _is_uvicorns_own_transport_under_the_drain_guard(config.ws)


def test_both_builders_share_one_ping_setting_parser():
    """The parser is one function both builders call, so the two listeners cannot read the same
    config.yaml differently."""
    from hermes_cli.web_server_keepalive import listener_ws_ping

    assert listener_ws_ping("0.0.0.0", {}) == (20.0, 20.0)
    assert listener_ws_ping("0.0.0.0", {"ws_ping_interval": 60, "ws_ping_timeout": 40}) == (60.0, 40.0)
    assert listener_ws_ping("0.0.0.0", {"ws_ping_interval": None}) == (None, None)
    assert listener_ws_ping("::", {"ws_ping_timeout": 0}) == (None, None)
    assert listener_ws_ping("localhost", {"ws_ping_interval": 20}) == (None, None)


# --------------------------------------------------------------------------------------
# #164247 Hop 2: serve relays a socket to the LOCAL gateway over a loopback WebSocket. A gateway
# whose event loop is held by a long tool call must not get that relayed socket dropped after one
# missed pong; a dead local gateway still ends the TCP connection with FIN/RST.
# --------------------------------------------------------------------------------------

class _CapturedConnect:
    def __init__(self, subprotocol=None):
        self.kwargs: dict = {}
        self.subprotocol = subprotocol

    async def __call__(self, url, **kwargs):
        self.kwargs = kwargs
        return self


def test_session_relay_dials_the_local_gateway_without_a_keepalive_ping(monkeypatch, tmp_path):
    import websockets.asyncio.client as ws_client
    from types import SimpleNamespace

    from hermes_cli import gateway_client, gateway_runtime
    from hermes_cli import web_server_session_relay as relay_mod
    from hermes_cli.gateway_runtime import GatewayDiscovery

    captured = _CapturedConnect(subprotocol=gateway_client.GATEWAY_WS_PROTOCOL)
    monkeypatch.setattr(ws_client, "connect", captured)
    found = GatewayDiscovery("ready", endpoint=SimpleNamespace(api_origin="http://127.0.0.1:9"))
    monkeypatch.setattr(relay_mod, "_resolve_gateway", lambda home, settle_s=None, *, start=True: found)
    monkeypatch.setattr(gateway_runtime, "gateway_profile_home", lambda home: home)
    monkeypatch.setattr(gateway_client, "_session_ticket", lambda *a, **k: "ticket")

    gateway = asyncio.run(relay_mod.dial_gateway(tmp_path, None))

    assert gateway is captured
    assert captured.kwargs.get("ping_interval", "unset") is None
    assert captured.kwargs.get("ping_timeout", "unset") is None


def test_display_relay_dials_the_local_gateway_without_a_keepalive_ping(monkeypatch):
    import websockets.asyncio.client as ws_client

    from hermes_cli import web_server_display_relay as display_relay

    captured = _CapturedConnect()
    monkeypatch.setattr(ws_client, "connect", captured)

    asyncio.run(display_relay.dial_display("http://127.0.0.1:9", "ticket"))

    assert captured.kwargs.get("ping_interval", "unset") is None
    assert captured.kwargs.get("ping_timeout", "unset") is None
