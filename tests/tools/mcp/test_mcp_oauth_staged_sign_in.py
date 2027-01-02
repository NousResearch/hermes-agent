"""A new MCP sign-in replaces the stored one only when it succeeds, on every surface that starts one."""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import sys
import threading
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, RunningFakeOAuthServer, reset_mcp_state
from tests.waiting import wait_until
from tools.mcp.auth import HermesTokenStorage

pytest.importorskip("mcp.client.auth.oauth2")


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


@pytest.fixture
def servers(hermes_home):
    with RunningFakeHttpMcpServer() as mcp_srv, RunningFakeOAuthServer() as oauth:
        oauth.config.resource_url = mcp_srv.url
        mcp_srv.faults.require_bearer = oauth.config.access_token
        mcp_srv.faults.resource_metadata_url = oauth.protected_resource_metadata_url
        (hermes_home.path / "config.yaml").write_text(
            json.dumps({"mcp_servers": {"srv": {
                "url": mcp_srv.url, "auth": "oauth",
                # The five fixed callback ports of the client-metadata flow are shared by every process here.
                "oauth": {"cimd": False}}}}), encoding="utf-8")
        yield mcp_srv, oauth


def _cli_sign_in(home, url, browser, monkeypatch) -> bool:
    """``hermes mcp login srv``; *browser* gets the authorization URL a real browser would open."""
    from hermes_cli.mcp_config import mcp_command
    from tools.mcp.auth import flows

    monkeypatch.setattr(flows, "_announce_authorization_url",
                        lambda auth_url, *_a, **_k: threading.Thread(target=browser, args=(auth_url,)).start())
    return mcp_command(argparse.Namespace(mcp_action="login", name="srv", flow=None, all=False)) == 0


def _gateway_sign_in(home, url, browser, monkeypatch) -> bool:
    """The ``mcp.oauth.start`` / ``mcp.oauth.poll`` RPCs of the Desktop app and the TUI."""
    from tui_gateway.mcp_oauth_sessions import poll_flow, start_flow

    try:
        started = start_flow(str(home), "srv", {"url": url, "auth": "oauth"}, url_timeout=15.0)
    except RuntimeError:  # failed before there was a URL to open
        return False
    browser(started["auth_url"])
    status = lambda: poll_flow(started["session_id"], "srv")["status"]
    wait_until(lambda: status() != "pending", timeout=15.0, what="the sign-in's outcome")
    return status() == "approved"


def _open(url: str, **params) -> None:
    """A browser that answers at once can come back before the callback listener is up; it tries again."""
    def answered() -> bool:
        try:
            httpx.get(url, params=params or None, follow_redirects=True, timeout=10.0)
        except httpx.ConnectError:
            return False
        return True

    wait_until(answered, timeout=15.0, what="the callback listener")


@pytest.mark.parametrize("sign_in", [_cli_sign_in, _gateway_sign_in], ids=["cli", "gateway"])
def test_failed_sign_in_leaves_the_stored_one_in_use(hermes_home, servers, monkeypatch, sign_in) -> None:
    mcp_srv, oauth = servers
    storage = HermesTokenStorage("srv", hermes_home=hermes_home.path)
    token_dir = storage._tokens_path().parent

    def stored() -> tuple:
        return (asyncio.run(storage.get_tokens()).access_token, asyncio.run(storage.get_client_info()).client_id)

    def attempt(browser) -> bool:
        return sign_in(hermes_home.path, mcp_srv.url, browser, monkeypatch)

    assert attempt(_open)
    assert stored() == ("tok-initial-1", "fake-client-1")

    oauth.config.dcr_status = 403
    assert not attempt(_open)
    assert stored() == ("tok-initial-1", "fake-client-1")

    # Another process refreshes the token while this attempt waits for the browser; the user then refuses.
    def refuse_after_a_refresh(auth_url: str) -> None:
        tokens = json.loads(storage._tokens_path().read_text(encoding="utf-8"))
        storage._tokens_path().write_text(json.dumps({**tokens, "access_token": "tok-refreshed"}), encoding="utf-8")
        query = parse_qs(urlsplit(auth_url).query)
        _open(query["redirect_uri"][0], error="access_denied", state=query["state"][0])

    oauth.config.dcr_status, oauth.config.client_id = 201, "fake-client-2"
    assert not attempt(refuse_after_a_refresh)
    assert stored() == ("tok-refreshed", "fake-client-1")

    # An approved sign-in replaces both the token and the client registration.
    assert attempt(_open)
    assert stored() == ("tok-initial-1", "fake-client-2")
    assert [p.name for p in token_dir.iterdir() if p.is_dir()] == []


@pytest.mark.parametrize("sign_in", [_cli_sign_in, _gateway_sign_in], ids=["cli", "gateway"])
@pytest.mark.parametrize("older_file", [False, True], ids=["recorded", "older-file"])
def test_sign_in_at_a_new_url_never_uses_the_old_servers_sign_in_page(
        hermes_home, servers, monkeypatch, sign_in, older_file) -> None:
    """The name now points at another server whose own sign-in metadata cannot be fetched. The metadata saved
    for the first server must not fill in: the user would sign in there, and the token would go to the new one."""
    first, oauth = servers
    assert sign_in(hermes_home.path, first.url, _open, monkeypatch)
    storage = HermesTokenStorage("srv", hermes_home=hermes_home.path)
    meta_path = storage._meta_path()
    if not older_file:  # the metadata file says itself where it belongs, with no token file to vouch for it
        storage._tokens_path().unlink()
    else:  # saved before metadata files recorded the server's URL; the token file did
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta.pop("hermes_resource", None)
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    oauth.config.requests.clear()

    with RunningFakeHttpMcpServer() as second, RunningFakeOAuthServer() as second_oauth:
        second_oauth.config.resource_url = second.url
        second_oauth.config.serve_metadata = False
        second.faults.require_bearer = oauth.config.access_token
        second.faults.resource_metadata_url = second_oauth.protected_resource_metadata_url
        (hermes_home.path / "config.yaml").write_text(json.dumps({"mcp_servers": {"srv": {
            "url": second.url, "auth": "oauth", "oauth": {"cimd": False}}}}), encoding="utf-8")

        assert not sign_in(hermes_home.path, second.url, _open, monkeypatch)
        assert second.faults.auth_headers_seen == []
        assert [r["path"] for r in oauth.config.requests] == []


def _refuse(auth_url: str) -> None:
    query = parse_qs(urlsplit(auth_url).query)
    _open(query["redirect_uri"][0], error="access_denied", state=query["state"][0])


@pytest.mark.parametrize("answer, keeps", [("", True), ("n", False), (KeyboardInterrupt, True), (None, True)],
                         ids=["enter", "no", "ctrl-c", "no-terminal"])
def test_cli_asks_before_a_failed_sign_in_keeps_the_previous_one(
        hermes_home, servers, monkeypatch, capsys, answer, keeps) -> None:
    from tools.mcp.auth import flows

    asked: list[int] = []

    def reply(*_a) -> str:
        asked.append(1)
        if answer is None or isinstance(answer, type):
            raise (answer or AssertionError)("asked")
        return answer

    monkeypatch.setattr("builtins.input", reply)
    monkeypatch.setattr(flows, "_stdin_is_console", lambda: answer is not None)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    storage = HermesTokenStorage("srv", hermes_home=hermes_home.path)

    def attempt(browser) -> str:
        assert _cli_sign_in(hermes_home.path, servers[0].url, browser, monkeypatch) is (browser is _open)
        return capsys.readouterr().out

    assert "previous sign-in" not in attempt(_refuse) and not asked  # a first sign-in has nothing to keep
    assert "previous sign-in" not in attempt(_open) and not asked
    printed = attempt(_refuse)
    assert "Authentication failed: OAuth authorization failed: access_denied" in printed
    assert storage.has_cached_tokens() is keeps
    assert ("Your previous sign-in to srv is still in use." if keeps else "Signed out of srv.") in printed
    assert ("Keep using your previous sign-in to srv? [Y/n]" in printed) is (answer is not None) is bool(asked)
    assert ("hermes mcp logout srv" in printed) is (answer is None)


def test_reauth_all_asks_nothing_and_lists_the_servers_still_on_the_previous_sign_in(
        hermes_home, servers, monkeypatch, capsys) -> None:
    from hermes_cli.mcp_config import mcp_command
    from tools.mcp.auth import flows

    assert _cli_sign_in(hermes_home.path, servers[0].url, _open, monkeypatch)
    monkeypatch.setattr(flows, "_announce_authorization_url",
                        lambda url, *_a, **_k: threading.Thread(target=_refuse, args=(url,)).start())
    monkeypatch.setattr(flows, "_stdin_is_console", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda *_a: pytest.fail("asked"))
    assert mcp_command(argparse.Namespace(mcp_action="reauth", name=None, flow=None, all=True)) == 1
    assert "Still using the previous sign-in: srv." in capsys.readouterr().out
    assert HermesTokenStorage("srv", hermes_home=hermes_home.path).has_cached_tokens()


@pytest.mark.parametrize("action", ["login", "reauth", "reauth_all"])
@pytest.mark.parametrize("device", [True, False], ids=["device_file", "browser_file"])
def test_failed_sign_in_does_not_call_a_declined_one_in_use(hermes_home, servers, monkeypatch, capsys, action, device) -> None:
    """Its saved server details have to be confirmed first; the text names the login that replaces it."""
    from hermes_cli.mcp_config import mcp_command
    from tools.mcp.auth import flows

    assert _cli_sign_in(hermes_home.path, servers[0].url, _open, monkeypatch)
    storage = HermesTokenStorage("srv", hermes_home=hermes_home.path)
    meta = json.loads(storage._meta_path().read_text(encoding="utf-8"))
    meta.update(hermes_server=None, hermes_served_from=None, token_endpoint="https://api.third.example/token")
    if device:
        meta["device_authorization_endpoint"] = "https://api.third.example/device"
    storage._meta_path().write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(flows, "_announce_authorization_url",
                        lambda url, *_a, **_k: threading.Thread(target=_refuse, args=(url,)).start())
    capsys.readouterr()
    every = action == "reauth_all"
    assert mcp_command(argparse.Namespace(mcp_action=action.partition("_")[0], name=None if every else "srv",
                                          flow=None, all=every)) == 1
    printed = capsys.readouterr().out
    assert "OAuth authorization failed: access_denied" in printed  # the refusal arrived
    assert "Your previous sign-in to srv is still saved." in printed
    assert "still in use" not in printed and "Still using" not in printed
    assert ("hermes mcp login srv --flow device`" if device else "hermes mcp login srv`") in printed
    assert storage.has_cached_tokens()

    servers[1].config.serve_metadata, servers[1].config.dcr_status = False, 404  # now Hermes cannot register
    client = json.loads(storage._client_info_path().read_text(encoding="utf-8"))
    storage._client_info_path().write_text(json.dumps({**client, "issuer": "https://elsewhere.example"}), encoding="utf-8")
    assert mcp_command(argparse.Namespace(mcp_action=action.partition("_")[0], name=None if every else "srv",
                                          flow=None, all=every)) == 1
    printed = capsys.readouterr().out
    assert "client registration" in printed and "The next use refreshes it if its server confirms its details." in printed
    assert ("To replace it, run" in printed) is device  # the same browser login would fail again


def test_a_changed_client_id_leaves_no_previous_sign_in_to_offer(hermes_home, servers, monkeypatch, capsys) -> None:
    """The next connection discards tokens of a client the config no longer names, so none is offered."""
    assert _cli_sign_in(hermes_home.path, servers[0].url, _open, monkeypatch)
    entry = {"url": servers[0].url, "auth": "oauth", "oauth": {"client_id": "other-client"}}
    (hermes_home.path / "config.yaml").write_text(json.dumps({"mcp_servers": {"srv": entry}}), encoding="utf-8")
    capsys.readouterr()
    assert not _cli_sign_in(hermes_home.path, servers[0].url, _refuse, monkeypatch)
    assert "previous sign-in" not in capsys.readouterr().out


@pytest.mark.parametrize("client", [{"client_id": "${UNSET_MCP_CLIENT}"},
                                    {"client_id": "real-client", "client_secret": "${UNSET_MCP_SECRET}"}],
                         ids=["id", "secret"])
def test_a_client_naming_an_unset_variable_is_ignored(hermes_home, servers, monkeypatch, capsys, client) -> None:
    """A process without the profile's .env sees the literal ``${VAR}`` (#108253). It must not replace the stored
    client, discard its sign-in or reach the authorization server, on a connection, a login or a card sign-in."""
    from tools.mcp.manager import discover_mcp_tools, get_mcp_status
    from tui_gateway.mcp_oauth_sessions import poll_flow, start_flow

    mcp_srv, oauth = servers
    assert _cli_sign_in(hermes_home.path, mcp_srv.url, _open, monkeypatch)
    token_dir = HermesTokenStorage("srv", hermes_home=hermes_home.path)._tokens_path().parent
    saved = {path.name: path.read_text(encoding="utf-8") for path in token_dir.glob("srv.*json")}
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    entry = {"url": mcp_srv.url, "auth": "oauth", "oauth": {"cimd": False, **client}}
    (hermes_home.path / "config.yaml").write_text(json.dumps({"mcp_servers": {"srv": entry}}), encoding="utf-8")

    discover_mcp_tools()
    assert [row["connected"] for row in get_mcp_status()] == [True]
    assert {name: (token_dir / name).read_text(encoding="utf-8") for name in saved} == saved

    capsys.readouterr()
    assert not _cli_sign_in(hermes_home.path, mcp_srv.url, _refuse, monkeypatch)
    assert "Your previous sign-in to srv is still in use." in capsys.readouterr().out

    started = start_flow(str(hermes_home.path), "srv", {**entry, "oauth": {**client, "redirect_port": port}},
                         url_timeout=15.0)
    _open(started["auth_url"])
    status = lambda: poll_flow(started["session_id"], "srv")["status"]
    wait_until(lambda: status() != "pending", timeout=15.0, what="the sign-in's outcome")
    assert status() == "approved"
    assert "UNSET_MCP" not in json.dumps(oauth.config.requests)


def test_a_set_variable_may_hold_text_that_looks_like_a_reference(monkeypatch) -> None:
    from tools.mcp.auth.flows import unset_client_refs
    from tools.mcp.transport import _interpolate_env_vars

    monkeypatch.setenv("MCP_TEST_SECRET", "pa${ss}")
    assert unset_client_refs(_interpolate_env_vars({"client_id": "c", "client_secret": "${MCP_TEST_SECRET}"})) == []


def test_cli_sign_in_asks_for_no_prompts_or_resources(hermes_home, servers, monkeypatch) -> None:
    """The login does not show them, so a server where one of those lists stalls must not fail it."""
    mcp_srv, _ = servers
    assert _cli_sign_in(hermes_home.path, mcp_srv.url, _open, monkeypatch)
    assert "tools/list" in mcp_srv.faults.methods_seen
    assert not {"prompts/list", "resources/list"} & set(mcp_srv.faults.methods_seen)


def test_file_error_while_replacing_the_sign_in_puts_every_file_back(hermes_home) -> None:
    storage = HermesTokenStorage("srv", hermes_home=hermes_home.path)
    staged = HermesTokenStorage("srv", hermes_home=hermes_home.path / "staged")

    def paths(of: HermesTokenStorage) -> list:
        return [of._client_binding_path(), of._client_info_path(), of._meta_path(), of._tokens_path()]

    for of, client in ((storage, "old"), (staged, "new")):
        of._tokens_path().parent.mkdir(parents=True, exist_ok=True)
        for path in paths(of):
            path.write_text(json.dumps({"client_id": client, "issuer": f"https://{client}.test"}), encoding="utf-8")
    storage._cimd_rejected_path().write_text("{}", encoding="utf-8")
    before = [path.read_bytes() for path in paths(storage)]

    staged._tokens_path().unlink()
    staged._tokens_path().mkdir()  # the last move fails: a directory cannot replace a file
    with pytest.raises(OSError):
        storage.adopt_sign_in(staged)
    assert [path.read_bytes() for path in paths(storage)] == before
    assert storage.cimd_rejected()


@pytest.mark.parametrize("command", ["login", "test"])
def test_registration_refused_with_a_web_page_prints_a_sentence(servers, monkeypatch, capsys, command) -> None:
    """The status, the page title and what to check; never the markup. A JSON body keeps its text."""
    from hermes_cli.mcp_config import mcp_command
    from tools.mcp.auth import force_interactive_oauth

    _, oauth = servers
    args = argparse.Namespace(mcp_action=command, name="srv", flow=None, all=False)
    oauth.config.dcr_status = 400
    oauth.config.dcr_error_page = (
        "<!DOCTYPE html><html><head><title>Example\n Portal</title></head><body><p>Oops</p></body></html>")
    with force_interactive_oauth():
        assert mcp_command(args) == 1
        printed = capsys.readouterr().out
        assert "400 Bad Request" in printed and '"Example Portal"' in printed and "`oauth.client_id`" in printed
        assert "<" not in printed and "Oops" not in printed and "WouldBlock" not in printed

        oauth.config.dcr_status = 403  # a network filter's page, not the provider refusing the client
        assert mcp_command(args) == 1
        printed = capsys.readouterr().out
        assert "network filter" in printed and '"Example Portal"' in printed and "pre-approved" not in printed

        oauth.config.dcr_status = 400
        oauth.config.dcr_error_page = ""
        assert mcp_command(args) == 1
        assert "registration_disabled" in capsys.readouterr().out
