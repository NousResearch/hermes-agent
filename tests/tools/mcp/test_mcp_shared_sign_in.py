"""Who a shared MCP connection's OAuth sign-in asks: the current request or reconnect, never whoever opened the
connection first. The real client, OAuth provider and MCP loop talk to loopback fakes; only the terminal check
and the browser are replaced (the "browser" approves at once unless a test declines)."""

from __future__ import annotations

import threading
from contextlib import nullcontext

import httpx
import pytest

from approval.context import unattended_call
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, RunningFakeOAuthServer, get_server_entry, reset_mcp_state
from tests.waiting import wait_until
from tools.connectors.read_request import ConnectorReadError, ReadRequest
from tools.connectors.reads import connector_read
from tools.mcp import policy, runtime
from tools.mcp.auth import flows
from tools.mcp.auth.flows import suppress_interactive_oauth
from tools.mcp.auth.flows import login_connect_timeout
from tools.mcp.manager import discover_mcp_tools

REQ = ReadRequest(app="reports", tool="read_item", mcp=True, arguments={"item_id": "a"})


class _World:
    def __init__(self, mcp_srv, oauth):
        self.mcp, self.oauth = mcp_srv, oauth
        self.opened: list[str] = []
        self.approve = True
        self.listening: set[int] = set()  # callback ports with a live listener
        self.changed = threading.Condition()

    def start_callback_server(self, real):
        """The real listener, noted while it serves: the sign-in opens the browser before it binds."""
        def start(port, handler_cls):
            server = real(port, handler_cls)
            bound, close = server.server_address[1], server.server_close

            def server_close():
                with self.changed:
                    self.listening.discard(bound)
                close()

            server.server_close = server_close
            with self.changed:
                self.listening.add(bound)
                self.changed.notify_all()
            return server
        return start

    def browser(self, url):
        self.opened.append(url)
        port = httpx.URL(httpx.URL(url).params["redirect_uri"]).port

        def visit():
            # A person reaches the approval page after the listener is up; a thread could beat it there.
            with self.changed:
                if not self.changed.wait_for(lambda: port in self.listening, timeout=10.0):
                    return
            try:
                if self.approve:
                    httpx.get(url, follow_redirects=True, timeout=10.0)
                elif self.approve is False:
                    redirect = httpx.URL(url).params["redirect_uri"]
                    httpx.get(redirect, params={"error": "access_denied", "state": httpx.URL(url).params["state"]}, timeout=10.0)
            except httpx.HTTPError:
                pass  # the flow it answered is already gone

        threading.Thread(target=visit, daemon=True).start()
        return True

    def rotate(self):
        """The saved sign-in stops working: the token is refused and cannot be refreshed."""
        self.oauth.config.reject_refresh = True
        self.oauth.config.access_token = self.mcp.faults.require_bearer = "rotated-token"


@pytest.fixture
def world(hermes_home, monkeypatch):
    with RunningFakeHttpMcpServer() as mcp_srv, RunningFakeOAuthServer() as oauth, reset_mcp_state():
        state = _World(mcp_srv, oauth)
        monkeypatch.setattr("tools.mcp.auth.flows._stdin_is_console", lambda: True)
        monkeypatch.setattr("tools.mcp.auth.flows._can_open_browser", lambda: True)
        monkeypatch.setattr("tools.mcp.auth.flows._paste_callback_reader", lambda *_a: None)
        monkeypatch.setattr("webbrowser.open", state.browser)
        monkeypatch.setattr("tools.mcp.auth.flows._start_callback_server",
                            state.start_callback_server(flows._start_callback_server))
        oauth.config.resource_url = mcp_srv.url
        mcp_srv.faults.require_bearer = oauth.config.access_token
        mcp_srv.faults.resource_metadata_url = oauth.protected_resource_metadata_url
        state.config = {"url": mcp_srv.url, "auth": "oauth", "trust": "full", "connect_timeout": 45,
                        "oauth": {"redirect_port": _free_port(), "timeout": 60}}
        hermes_home.write_config({"mcp_servers": {"reports": state.config}})
        yield state


def _free_port() -> int:
    """Each test signs in on its own callback port: a flow a test left waiting cannot block the next test's."""
    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def read(attended, *, connect=True):
    try:
        connector_read(REQ, connect_mcp=connect, attended=attended)
        return "ok"
    except ConnectorReadError as exc:
        return exc.failure.value


def signed_in(world, first):
    assert read(True) == "ok"
    runtime.shutdown_mcp_servers()
    world.opened.clear()
    assert read(first) == "ok" and world.opened == []
    return get_server_entry("reports")[1]


def reconnect(server, attended, *, timeout=None):
    """A reconnect request that waits long enough for a sign-in (``timeout``: a shorter, utility wait)."""
    with nullcontext() if attended else unattended_call(), policy.read_only_call("reports"):
        return runtime._signal_reconnect_and_wait("reports", server, op_description="test", stop_on_failure=True,
                                                  timeout=login_connect_timeout(server._config) if timeout is None else timeout)


def parked(server):
    wait_until(lambda: server._auth_park is not None and not server._in_connect_attempt, timeout=15,
               what="the server parked on its sign-in")


@pytest.mark.parametrize("second", [True, False], ids=["then-attended", "then-unattended"])
@pytest.mark.parametrize("first", [True, False], ids=["attended-connect", "unattended-connect"])
@pytest.mark.parametrize("phase", ["call-401", "reconnect"])
def test_the_current_request_decides_whether_a_sign_in_is_asked(world, phase, first, second):
    server = signed_in(world, first)
    world.rotate()
    outcome = read(second) if phase == "call-401" else reconnect(server, second)
    if second:
        assert world.opened
        return
    parked(server)
    assert world.opened == [] and outcome in ("not_signed_in", False)
    # The watch's silent failure does not cost the user their sign-in: their own next read asks.
    read(True, connect=False)
    assert world.opened
    assert get_server_entry("reports")[1] is server


def test_the_first_attended_read_after_a_watch_failed_to_connect_asks_once(world):
    assert read(False) == "not_signed_in" and world.opened == []
    discover_mcp_tools()  # a general pass names no server, so it opens no browser for one
    assert world.opened == []
    assert read(True) == "ok" and len(world.opened) == 1


def test_a_sign_in_nobody_finished_is_not_asked_again(world, hermes_home):
    hermes_home.write_config({"mcp_servers": {"reports": {**world.config, "oauth": {**world.config["oauth"], "timeout": 2}}}})
    server = signed_in(world, True)
    world.approve = None  # the user walks away from the browser tab
    world.rotate()
    reconnect(server, True)
    parked(server)
    asked = len(world.opened)
    assert asked and server._sign_in_asked
    assert read(True, connect=False) == "not_signed_in" and read(True) == "not_signed_in"
    assert len(world.opened) == asked


def test_nobody_waiting_means_nobody_is_asked_before_and_after_an_attended_sign_in(world):
    """An attended call's sign-in leaves no owner behind: an idle reconnect after it stays silent, both before
    the user's sign-in and after it."""
    server = signed_in(world, True)
    for round_ in range(2):
        world.oauth.config.reject_refresh = True
        world.oauth.config.access_token = world.mcp.faults.require_bearer = f"token-{round_}"
        asked = len(world.opened)
        runtime._signal_reconnect(server)  # an idle reconnect (a dropped stream), from an attended thread
        parked(server)
        assert len(world.opened) == asked, f"round {round_}: an idle reconnect asked"
        assert read(True, connect=False) == "ok" and len(world.opened) > asked


@pytest.mark.parametrize("launch", [True, False])
@pytest.mark.parametrize("ever_connected", [True, False])
@pytest.mark.parametrize("owners", [True, False])
def test_an_attempt_asks_only_for_a_waiting_owner_never_on_a_self_probe(owners, ever_connected, launch):
    import asyncio

    from tools.mcp.auth.flows import _is_interactive
    from tools.mcp.connection import MCPServerTask

    server, seen = MCPServerTask("reports"), []
    server._sign_in_owners, server._ever_connected, server._launch_allows_sign_in = (
        {1} if owners else set(), ever_connected, launch)

    async def transport(_config):
        seen.append(_is_interactive())
        return "shutdown"

    async def attempts():
        for probe in (True, False):
            server._oauth_suppressed_for_revival = probe  # set by the park's timer, cleared by any request
            await server._run_attempt({}, transport)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("tools.mcp.auth.flows._stdin_is_console", lambda: True)
        asyncio.run(attempts())
    assert seen == [False, launch and (owners or not ever_connected)]


@pytest.mark.parametrize("auth_type", ["", "header", "oauth"])
def test_only_oauth_servers_can_offer_interactive_recovery(world, auth_type):
    from tools.mcp.connection import MCPServerTask
    from tools.mcp.sign_in import caller_can_sign_in

    server = MCPServerTask("reports")
    server._launch_allows_sign_in = True
    server._auth_type = auth_type
    assert caller_can_sign_in(server) is (auth_type == "oauth")


@pytest.mark.parametrize("silent", ["suppressed", "no-terminal", "messaging-chat", "utility-wait"])
def test_a_caller_nobody_can_answer_for_never_asks_on_a_connection_a_person_opened(world, monkeypatch, silent):
    server = signed_in(world, True)
    world.rotate()
    if silent == "no-terminal":
        monkeypatch.setattr("tools.mcp.auth.flows._stdin_is_console", lambda: False)
    elif silent == "messaging-chat":
        monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    with suppress_interactive_oauth() if silent == "suppressed" else nullcontext():
        assert not reconnect(server, True, timeout=5 if silent == "utility-wait" else None)
        parked(server)
        if silent != "utility-wait":
            assert read(True, connect=False) == "not_signed_in"
    assert world.opened == []


@pytest.mark.parametrize("first", ["watch", "user"])
def test_a_user_joining_a_watchs_reconnect_is_asked_and_a_watch_never_silences_the_user(world, monkeypatch, first):
    server = signed_in(world, False)
    world.rotate()
    waiting = {"watch": threading.Event(), "user": threading.Event()}
    returned_early, results = [], {}
    real_wait = runtime._wait_for_server_session_ready

    def wait(*args, **kwargs):
        """Each caller signals once its reconnect is requested and it waits, and returns only once the other
        is waiting too: the two waits overlap, in the order the test starts them."""
        me = threading.current_thread().name
        other = "user" if me == "watch" else "watch"
        waiting[me].set()
        try:
            return real_wait(*args, **kwargs)
        finally:
            if not waiting[other].wait(timeout=30):
                returned_early.append(me)

    monkeypatch.setattr(runtime, "_wait_for_server_session_ready", wait)

    def user():
        results["user"] = reconnect(server, True)

    def watch():
        results["watch"] = reconnect(server, False, timeout=20)

    callers = {"user": user, "watch": watch}
    second = "user" if first == "watch" else "watch"
    threads = {name: threading.Thread(target=callers[name], name=name) for name in (first, second)}
    threads[first].start()
    assert waiting[first].wait(timeout=30), f"the {first} never started waiting"
    threads[second].start()
    for thread in threads.values():
        thread.join(timeout=120)
    assert waiting[second].is_set() and returned_early == []
    assert world.opened and "user" in results


@pytest.mark.parametrize("platform", ["tui", "gui", "acp", None])
def test_a_gateway_with_a_terminal_never_asks_for_servers_it_launched_silently(world, monkeypatch, platform):
    import asyncio
    from types import SimpleNamespace

    from gateway.run import _discover_gateway_mcp_tools

    assert read(True) == "ok"
    runtime.shutdown_mcp_servers()
    world.opened.clear()
    asyncio.run(_discover_gateway_mcp_tools(SimpleNamespace(multiplex_profiles=False)))
    server = get_server_entry("reports")[1]
    assert server.session is not None
    world.rotate()
    if platform:
        monkeypatch.setenv("HERMES_SESSION_PLATFORM", platform)
    assert read(True, connect=False) == "not_signed_in"
    assert not reconnect(server, True)
    parked(server)
    assert read(True) == "not_signed_in"
    assert world.opened == []
