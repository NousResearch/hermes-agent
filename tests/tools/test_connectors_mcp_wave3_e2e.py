"""NS-1212 Wave 3: isolated synthetic conformance suite for ``manage_connections`` + MCP (Scenarios 2-11).

Real wire everywhere we own the code: real stdio MCP children (``mcp`` SDK server in
``mcp/fixtures/ns1212_conformance_server.py``), real streamable-HTTP MCP servers and a real OAuth 2.1
authorization server on loopback (``tests.tools.mcp.fixtures``), the real ``manage_connections``
tool (card path and registry dispatch), the real connection-operation state machine, real
``config.yaml`` / ``.env`` writes in the conftest-isolated ``HERMES_HOME``, the real Tool Search
bridge (``tools.calls.handle_function_call`` for ``tool_search`` / ``tool_describe`` / ``tool_call``),
and for Scenarios 9 and 11 a real ``AIAgent`` conversation against the recording fake LLM provider.
Only the human is simulated: card answers, approval-button taps and the browser leg of OAuth.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from hermes_cli.config import load_config, save_config
from hermes_constants import get_hermes_home
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, RunningFakeOAuthServer, reset_mcp_state
from tests.waiting import wait_until
from tests.connect_card import Person, run, skip
from tools.connectors import live
from tools.connectors.contract import TargetState
from tools.connectors.tool import manage_connections
from tools.registry import registry

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="loopback stdio/HTTP fixtures; Linux lane")

SERVER_SCRIPT = Path(__file__).resolve().parent / "mcp" / "fixtures" / "ns1212_conformance_server.py"
LISTING_TOKEN_CAP = 1500
LISTING_BYTE_CAP = 6 * 1024


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------


def _mcp_name(server: str, tool: str) -> str:
    return f"mcp__{server}__{tool}"


def _stdio_target(name: str, *, tools: int = 0, env: Optional[dict[str, str]] = None,
                  env_keys: Optional[list[str]] = None) -> dict[str, Any]:
    target: dict[str, Any] = {
        "name": name, "mcp": True, "command": sys.executable, "args": [str(SERVER_SCRIPT)],
        "env": {"NS_TOOL_COUNT": str(tools), **(env or {})},
    }
    if env_keys:
        target["env_keys"] = env_keys
    return target


def _env_path() -> Path:
    return Path(get_hermes_home()) / ".env"


def _env_text() -> str:
    p = _env_path()
    return p.read_text(encoding="utf-8") if p.exists() else ""


def _servers() -> dict[str, Any]:
    """``mcp_servers`` as written on disk (``load_config`` would expand ``${VAR}`` placeholders)."""
    import hermes_yaml

    return (hermes_yaml.safe_load(_config_text() or "{}") or {}).get("mcp_servers") or {}


def _config_text() -> str:
    p = Path(get_hermes_home()) / "config.yaml"
    return p.read_text(encoding="utf-8") if p.exists() else ""


class Card(Person):
    """A connection card with a scripted user.

    ``script(op, card)`` runs on its own thread against the live operation, so it can wait for a
    target's state, read ``connect_url`` and press."""

    def __init__(self, session_id: str, script: Callable[[Any, Card], None]) -> None:
        super().__init__()
        self.session_id = session_id
        self.script = script
        self.requests: list[dict[str, Any]] = []
        self.snapshots: list[dict[str, Any]] = []
        self.errors: list[BaseException] = []

    def ask(self, request: dict[str, Any], on_answer: Callable[[Any], None]) -> Callable[[str], None]:
        first = not self.requests
        self.requests.append(request["card"]["data"])
        withdraw = super().ask(request, on_answer)
        if first:
            op = next(op for op in live._open.values() if op.op_id == request["card"]["data"]["op_id"])
            threading.Thread(target=self._run_script, args=(op,), daemon=True, name="ns1212-card").start()
        return withdraw

    def _run_script(self, op: Any) -> None:
        try:
            self.script(op, self)
        except BaseException as exc:  # surfaced by the test after the tool returns
            self.errors.append(exc)

    # script helpers
    @staticmethod
    def target(op: Any, name: str) -> Any:
        return next(t for t in op.targets if t.name == name)

    def wait(self, op: Any, name: str, *states: TargetState, timeout: float = 30.0) -> Any:
        wait_until(lambda: op.settled or self.target(op, name).state in states, timeout=timeout,
                   what=f"{name} -> {[s.value for s in states]}")
        return self.target(op, name)

    def answer(self, op: Any, **targets: dict[str, Any]) -> None:
        self.snapshots.append(json.loads(json.dumps(op.snapshot(), default=str)))
        self.press(*(run(n, **a.get("env", {})) if a["status"] == "approved" else skip(n) for n, a in targets.items()))


def _approve(name: str, env: Optional[dict[str, str]] = None) -> Callable[[Any, Card], None]:
    def script(op: Any, card: Card) -> None:
        card.answer(op, **{name: {"status": "approved", "env": env or {}}})
    return script


def _run(args: dict[str, Any], card: Optional[Card] = None, **kw: Any) -> tuple[dict[str, Any], str]:
    with patch("tools.connectors.run.WATCH_INTERVAL_SECONDS", 0.02):
        raw = manage_connections(args, card_channel=card, session_id=card.session_id if card else None, **kw)
    if card is not None:
        assert not card.errors, card.errors
    return json.loads(raw), raw


def _install(target: dict[str, Any], card: Card, **kw: Any) -> tuple[dict[str, Any], str]:
    return _run({"action": "install", "connectors": [target]}, card, **kw)


def _bridge(name: str, args: dict[str, Any]) -> str:
    from tools.calls import handle_function_call

    return handle_function_call(name, args, session_id="ns1212", task_id="ns1212")


def _bridge_round_trip(tool: str, query: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """tool_search -> tool_describe -> tool_call through the real dispatcher; returns the three results."""
    search = json.loads(_bridge("tool_search", {"queries": [query], "limit": 25}))
    assert tool in search["tools"], (tool, search)
    describe = json.loads(_bridge("tool_describe", {"names": [tool]}))
    assert tool in describe["tools"], describe
    call = _bridge("tool_call", {"calls": [{"name": tool, "arguments": arguments}]})
    return {"search": search, "describe": describe["tools"][tool], "call": call}


def _status(name: Optional[str] = None, **filters: Any) -> dict[str, Any]:
    args: dict[str, Any] = {"action": "status", "kind": "mcp", **filters}
    if name:
        args["connectors"] = [{"name": name, "mcp": True}]
    return json.loads(registry.dispatch("manage_connections", args))


def _status_rows(**filters: Any) -> list[dict[str, Any]]:
    return _status(**filters)["mcp_servers"]


def _row(out: dict[str, Any], name: str) -> dict[str, Any]:
    return next(t for t in out["targets"] if t["name"] == name)


def _json_in(text: str) -> dict[str, Any]:
    """The JSON object embedded in a tool-result text."""
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


def _assert_model_row_shape(row: dict[str, Any]) -> None:
    """The model-facing row: raw tool names dropped, listing bounded, no card-only fields."""
    assert "tools" not in row, row
    for card_only in ("launch", "connection_id", "resolved", "instructions"):
        assert card_only not in row, (card_only, row)
    listing = row.get("tools_listing")
    if listing is not None:
        assert len(listing.encode("utf-8")) <= LISTING_BYTE_CAP, len(listing.encode("utf-8"))
        assert math.ceil(len(listing) / 4) <= LISTING_TOKEN_CAP, len(listing)


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


# ---------------------------------------------------------------------------------------------
# Scenario 2: local stdio, zero auth
# ---------------------------------------------------------------------------------------------


def test_s2_local_stdio_zero_auth_echo_install_and_bridge_round_trip():
    env_before = _env_text()
    card = Card("s2", _approve("s2echo"))
    out, _ = _install(_stdio_target("s2echo"), card)

    row = _row(out, "s2echo")
    assert row["state"] == TargetState.connected.value, out
    registered = registry.get_tool_names_for_toolset("mcp-s2echo")
    assert _mcp_name("s2echo", "echo") in registered, registered
    assert row["tool_count"] == len(registered), (row, registered)
    assert _mcp_name("s2echo", "echo") in row["tools_listing"], row
    _assert_model_row_shape(row)

    # The card showed the exact launch line and asked for no secret.
    (req_target,) = card.requests[0]["targets"]
    assert req_target.get("required_env", []) == [], req_target
    assert str(SERVER_SCRIPT) in json.dumps(req_target["launch"]), req_target["launch"]

    saved = _servers()["s2echo"]
    assert saved["command"] == sys.executable and saved["args"] == [str(SERVER_SCRIPT)]
    assert _env_text() == env_before, "a zero-auth install wrote .env"

    rt = _bridge_round_trip(_mcp_name("s2echo", "echo"), "echo text back", {"text": "hello-s2"})
    assert "text" in json.dumps(rt["describe"]["parameters"])
    assert "ECHO:hello-s2" in rt["call"], rt["call"]

    st = _status("s2echo")["mcp_servers"]
    assert [(r["name"], r["state"], r["transport"], r["tool_count"]) for r in st] == [("s2echo", "connected", "stdio", len(registered))]


# ---------------------------------------------------------------------------------------------
# Scenario 3: local stdio + API key: .env 0600 before config.yaml, bad key then retry
# ---------------------------------------------------------------------------------------------


def test_s3_stdio_api_key_env_written_0600_before_config_and_bad_key_retry(tmp_path):
    good, bad = "s3-good-key-6c1f0e2d", "s3-bad-key-99aa11bb"
    digest = hashlib.sha256(good.encode()).hexdigest()
    wire = tmp_path / "s3-wire.jsonl"
    observed: dict[str, Any] = {}

    from tools.connectors import mcp_ops

    real_save = mcp_ops._save_mcp_server

    def spy_save(name, cfg):
        env_p = _env_path()
        observed["at_config_write"] = {
            "env_exists": env_p.exists(),
            "env_mode": (env_p.stat().st_mode & 0o777) if env_p.exists() else None,
            "env_has_good": f"NS_API_KEY={good}" in _env_text(),
            "server_in_config": name in _servers(),
        }
        return real_save(name, cfg)

    def script(op: Any, card: Card) -> None:
        card.answer(op, s3key={"status": "approved", "env": {"NS_API_KEY": bad}})
        failed = card.wait(op, "s3key", TargetState.failed, TargetState.connected)
        observed["after_bad"] = {
            "state": failed.state.value, "detail": failed.detail or "",
            "config_has_server": "s3key" in _servers(), "env": _env_text(),
        }
        card.answer(op, s3key={"status": "approved", "env": {"NS_API_KEY": good}})

    card = Card("s3", script)
    with patch.object(mcp_ops, "_save_mcp_server", spy_save):
        out, raw = _install(_stdio_target("s3key", env={"NS_EXPECT_DIGEST": digest, "NS_WIRE_LOG": str(wire)},
                                          env_keys=["NS_API_KEY"]), card)

    # bad key: failed, nothing persisted, the key never reached the failure text
    after_bad = observed["after_bad"]
    assert after_bad["state"] == TargetState.failed.value, after_bad
    assert after_bad["config_has_server"] is False, after_bad
    assert bad not in after_bad["env"], "the rejected key was written to .env"
    assert bad not in after_bad["detail"], f"failure detail echoes the rejected key: {after_bad['detail']!r}"

    # retry: connected; .env (0600, good key) committed before config.yaml
    row = _row(out, "s3key")
    assert row["state"] == TargetState.connected.value, out
    _assert_model_row_shape(row)
    at_write = observed["at_config_write"]
    assert at_write == {"env_exists": True, "env_mode": 0o600, "env_has_good": True, "server_in_config": False}, at_write
    assert (_env_path().stat().st_mode & 0o777) == 0o600
    assert f"NS_API_KEY={good}" in _env_text() and bad not in _env_text()
    assert _servers()["s3key"]["env"]["NS_API_KEY"] == "${NS_API_KEY}"
    assert good not in _config_text() and bad not in _config_text()
    for leaked in (good, bad):
        assert leaked not in raw, "a secret reached the model-facing result"
        assert leaked not in json.dumps(card.requests), "a secret was echoed into the card request"

    # the key reached the server's environment
    rt = _bridge_round_trip(_mcp_name("s3key", "echo"), "echo text back", {"text": "keyed"})
    assert "ECHO:keyed" in rt["call"]
    seen = [json.loads(line) for line in wire.read_text().splitlines()]
    assert seen and seen[-1]["key_sha"] == digest, seen

    # no card (registry dispatch, as every non-card surface): a secret-needing install is refused
    refused = json.loads(registry.dispatch("manage_connections", {"action": "install", "connectors": [
        _stdio_target("s3nocard", env_keys=["NS_API_KEY"])]}))
    assert "interactive connection card" in refused["error"], refused
    assert "s3nocard" not in _servers()


# ---------------------------------------------------------------------------------------------
# Scenario 4: remote HTTP, no auth
# ---------------------------------------------------------------------------------------------


def test_s4_remote_http_no_auth_install_and_bridge_round_trip():
    with RunningFakeHttpMcpServer() as srv:
        card = Card("s4", _approve("s4http"))
        out, _ = _install({"name": "s4http", "mcp": True, "url": srv.url}, card)
        row = _row(out, "s4http")
        assert row["state"] == TargetState.connected.value, out
        assert row["tool_count"] >= 1
        _assert_model_row_shape(row)
        assert _servers()["s4http"] == {"url": srv.url}
        assert card.requests[0]["targets"][0].get("required_env", []) == []

        rt = _bridge_round_trip(_mcp_name("s4http", "read_item"), "read item", {"item_id": "s4-item"})
        assert "s4-item" in rt["call"], rt["call"]
        assert srv.faults.auth_headers_seen == [], "a no-auth server was sent an Authorization header"
        st = _status("s4http")["mcp_servers"][0]
        assert (st["state"], st["transport"]) == ("connected", "http"), st


# ---------------------------------------------------------------------------------------------
# Scenario 5: remote HTTP + Bearer, no secret echo
# ---------------------------------------------------------------------------------------------


def test_s5_remote_http_bearer_retry_never_echoes_the_secret():
    good, bad = "s5-good-bearer-41d9c0aa", "s5-wrong-bearer-0f0f0f0f"
    observed: dict[str, Any] = {}
    with RunningFakeHttpMcpServer() as srv:
        srv.faults.require_bearer = good
        srv.faults.echo_auth_in_401 = True  # a careless server that reflects the header it rejected

        def script(op: Any, card: Card) -> None:
            card.answer(op, s5bearer={"status": "approved", "env": {"S5_TOKEN": bad}})
            failed = card.wait(op, "s5bearer", TargetState.failed, TargetState.connected)
            observed["failed"] = {"state": failed.state.value, "detail": failed.detail or "",
                                  "snapshot": json.dumps(op.snapshot(), default=str)}
            card.answer(op, s5bearer={"status": "approved", "env": {"S5_TOKEN": good}})

        card = Card("s5", script)
        out, raw = _install({"name": "s5bearer", "mcp": True, "url": srv.url,
                             "headers": {"Authorization": "Bearer ${S5_TOKEN}"}, "env_keys": ["S5_TOKEN"]}, card)

        assert observed["failed"]["state"] == TargetState.failed.value, observed
        assert f"Bearer {bad}" in srv.faults.auth_headers_seen, "the wrong token never reached the wire"
        for where, text in (("failure detail", observed["failed"]["detail"]),
                            ("card snapshot", observed["failed"]["snapshot"]),
                            ("card request", json.dumps(card.requests)),
                            ("model result", raw)):
            assert bad not in text, f"{where} echoes the rejected bearer token: {text[:400]!r}"
            assert good not in text, f"{where} echoes the accepted bearer token"

        row = _row(out, "s5bearer")
        assert row["state"] == TargetState.connected.value, out
        _assert_model_row_shape(row)
        assert _servers()["s5bearer"]["headers"] == {"Authorization": "Bearer ${S5_TOKEN}"}
        assert good not in _config_text()
        assert f"S5_TOKEN={good}" in _env_text() and (_env_path().stat().st_mode & 0o777) == 0o600

        rt = _bridge_round_trip(_mcp_name("s5bearer", "read_item"), "read item", {"item_id": "s5"})
        assert "s5" in rt["call"] and good not in rt["call"]
        assert srv.faults.auth_headers_seen[-1] == f"Bearer {good}"
        status_raw = json.dumps(_status("s5bearer"))
        assert good not in status_raw and bad not in status_raw


# ---------------------------------------------------------------------------------------------
# Scenario 6: remote HTTP + OAuth 2.1 (DCR + PKCE), cancel rollback, 401 -> needs_auth
# ---------------------------------------------------------------------------------------------


def _browser(url: str) -> httpx.Response:
    with httpx.Client(follow_redirects=True, timeout=10.0) as client:
        return client.get(url)


def test_s6_remote_oauth_dcr_pkce_connect_cancel_rollback_and_401_needs_auth():
    from tools.mcp.auth import HermesTokenStorage
    import asyncio

    with RunningFakeHttpMcpServer() as mcp_srv, RunningFakeOAuthServer() as oauth_srv:
        oauth_srv.config.resource_url = mcp_srv.url
        mcp_srv.faults.require_bearer = oauth_srv.config.access_token
        mcp_srv.faults.resource_metadata_url = oauth_srv.protected_resource_metadata_url
        seen_url: dict[str, str] = {}

        def connect_script(op: Any, card: Card) -> None:
            card.answer(op, s6oauth={"status": "approved", "env": {}})
            t = card.wait(op, "s6oauth", TargetState.initiated, TargetState.failed, timeout=30)
            wait_until(lambda: op.settled or bool(card.target(op, "s6oauth").connect_url), timeout=30,
                       what="authorization URL published")
            seen_url["url"] = t.connect_url or ""
            assert "s6oauth" not in _servers(), "config written before the user authorized"
            resp = _browser(seen_url["url"])
            assert resp.status_code == 200, resp.text[:200]

        card = Card("s6", connect_script)
        out, raw = _install({"name": "s6oauth", "mcp": True, "url": mcp_srv.url, "auth": "oauth"}, card)

        qs = parse_qs(urlsplit(seen_url["url"]).query)
        assert qs.get("code_challenge_method") == ["S256"] and qs.get("code_challenge"), qs
        assert any(r["path"] == "/register" for r in oauth_srv.config.requests), "no dynamic client registration"
        token_posts = [r["body"] for r in oauth_srv.config.requests if r["path"] == "/token"]
        assert any(b.get("grant_type") == "authorization_code" and b.get("code_verifier") for b in token_posts), token_posts

        row = _row(out, "s6oauth")
        assert row["state"] == TargetState.connected.value, out
        assert row["tool_count"] >= 1
        _assert_model_row_shape(row)
        assert "connect_url" not in row, "the authorization URL leaked into the model result"
        assert oauth_srv.config.access_token not in raw
        assert _servers()["s6oauth"].get("auth") == "oauth"
        stored = asyncio.run(HermesTokenStorage("s6oauth").get_tokens())
        assert stored is not None and stored.access_token == oauth_srv.config.access_token

        rt = _bridge_round_trip(_mcp_name("s6oauth", "read_item"), "read item", {"item_id": "oauth-ok"})
        assert "oauth-ok" in rt["call"]
        assert f"Bearer {oauth_srv.config.access_token}" in mcp_srv.faults.auth_headers_seen

        # cancel before the browser step: nothing of the attempt is kept
        cancel_seen: dict[str, Any] = {}

        def cancel_script(op: Any, card: Card) -> None:
            card.answer(op, s6cancel={"status": "approved", "env": {}})
            card.wait(op, "s6cancel", TargetState.initiated, TargetState.failed, timeout=30)
            wait_until(lambda: op.settled or bool(card.target(op, "s6cancel").connect_url), timeout=30,
                       what="cancel attempt URL")
            cancel_seen["url"] = card.target(op, "s6cancel").connect_url
            card.answer(op, s6cancel={"status": "skipped"})

        cancel_card = Card("s6c", cancel_script)
        cancelled, _ = _install({"name": "s6cancel", "mcp": True, "url": mcp_srv.url, "auth": "oauth"}, cancel_card)
        assert _row(cancelled, "s6cancel")["state"] == TargetState.skipped.value, cancelled
        late = _browser(cancel_seen["url"])  # the user finishes the browser step after canceling
        wait_until(lambda: not any(t.name == "mcp-oauth-s6cancel" for t in threading.enumerate()), timeout=30,
                   what="the canceled attempt's OAuth worker exited")
        assert "s6cancel" not in _servers(), "a canceled OAuth install was committed"
        assert asyncio.run(HermesTokenStorage("s6cancel").get_tokens()) is None, "canceled attempt kept its tokens"
        assert late.status_code in (200, 400), late.status_code

        # the grant is revoked server side: 401 parks the server as needs_auth -> next_action authorize
        from tools.mcp.runtime import reconnect_mcp_server

        mcp_srv.faults.require_bearer = "revoked-everything"
        assert reconnect_mcp_server("s6oauth")
        wait_until(lambda: _status("s6oauth")["mcp_servers"][0]["state"] == "needs_auth", timeout=60,
                   what="s6oauth parked as needs_auth")
        st = _status("s6oauth")["mcp_servers"][0]
        assert st["next_action"] == "authorize", st
        assert oauth_srv.config.access_token not in json.dumps(st)


# ---------------------------------------------------------------------------------------------
# Scenario 7: npx mcp-remote refusal
# ---------------------------------------------------------------------------------------------

_MCP_REMOTE_SHAPES = [
    ("npx", ["-y", "mcp-remote", "https://mcp.example.test/mcp"]),
    ("npx", ["mcp-remote@latest", "https://mcp.example.test/mcp"]),
    ("npx", ["-y", "mcp-remote@0.1.29", "https://mcp.example.test/mcp", "--header", "Authorization:${TOK}"]),
    ("/usr/local/bin/npx", ["--yes", "MCP-Remote", "https://mcp.example.test/mcp"]),
    ("pnpm", ["dlx", "mcp-remote", "https://mcp.example.test/mcp"]),
    ("bunx", ["mcp-remote", "https://mcp.example.test/mcp"]),
    ("mcp-remote", ["https://mcp.example.test/mcp"]),
    ("/opt/node/bin/mcp-remote", ["https://mcp.example.test/mcp"]),
    ("npx", ["-y", "github:geelen/mcp-remote", "https://mcp.example.test/mcp"]),
]


@pytest.mark.parametrize("command,args", _MCP_REMOTE_SHAPES, ids=[f"{c}:{' '.join(a[:2])}" for c, a in _MCP_REMOTE_SHAPES])
def test_s7_npx_mcp_remote_is_refused_before_any_card_or_spawn(command, args):
    drawn = Person()
    cfg_before = _config_text()
    out = json.loads(manage_connections(
        {"action": "install", "connectors": [{"name": "wrapped", "mcp": True, "command": command, "args": args}]},
        card_channel=drawn, session_id="s7"))
    assert "mcp-remote" in out.get("error", ""), out
    assert '"url": "https://mcp.example.test/mcp"' in out["error"], out["error"]
    assert drawn.shown == [], "a card was drawn for a refused mcp-remote install"
    assert _config_text() == cfg_before


_MCP_REMOTE_INDIRECT = [
    pytest.param("node", ["/srv/node_modules/mcp-remote/dist/proxy.js", "https://mcp.example.test/mcp"],
                 id="node-package-path"),
    pytest.param("sh", ["-c", "npx -y mcp-remote https://mcp.example.test/mcp"], id="sh-c-inline"),
    pytest.param("npm", ["exec", "--", "mcp-remote", "https://mcp.example.test/mcp"], id="npm-exec"),
]


@pytest.mark.parametrize("command,args", _MCP_REMOTE_INDIRECT)
def test_s7_indirect_mcp_remote_launches_are_refused(command, args):
    """mcp-remote reached through an interpreter, a package path or an inline shell script."""
    card = Card("s7p", lambda op, c: c.answer(op, wrapped={"status": "skipped"}))  # the user declines the card
    out, _ = _run({"action": "install", "connectors": [{"name": "wrapped", "mcp": True, "command": command, "args": args}]},
                  card)
    assert "wrapped" not in _servers()
    assert not card.requests and "mcp-remote" in out.get("error", ""), (
        f"indirect mcp-remote launch was not refused: a consent card was drawn for {command} {args}")
    assert '"url": "https://mcp.example.test/mcp"' in out["error"], out["error"]


def test_s7_mcp_remote_lookalikes_are_not_refused():
    from tools.connectors.targets import _check_mcp_remote

    for command, args in (("node", ["/srv/my-mcp-remote-tools/server.js"]), ("uvx", ["mcp-remote-control"]),
                          ("sh", ["-c", "exec ./run-server --label 'mcp remote'"]),
                          # a checkout directory named mcp-remote is not the package
                          ("python", ["/home/u/code/mcp-remote/server.py"]),
                          # only a shell's script argument is split into words
                          ("node", ["server.js", "--system-prompt", "never use mcp-remote here"])):
        assert _check_mcp_remote(command, tuple(args)) is None, (command, args)
    for command, args in (("bash", ["-lc", "npx -y mcp-remote https://mcp.example.test/mcp"]),
                          ("node", ["/srv/node_modules/mcp-remote/dist/proxy.js"])):
        assert _check_mcp_remote(command, tuple(args)), (command, args)


# ---------------------------------------------------------------------------------------------
# Scenario 8: hosted / plugin / missing-mcp-flag isolation
# ---------------------------------------------------------------------------------------------


def _write_portable_plugin(dirname: str, server: str) -> Path:
    root = Path(get_hermes_home()) / "plugins" / dirname
    root.mkdir(parents=True, exist_ok=True)
    (root / "plugin.json").write_text(json.dumps({
        "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json", "name": dirname, "version": "1.0.0"}))
    (root / "mcp.json").write_text(json.dumps({
        "$schema": "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json",
        "mcpServers": {server: {"type": "stdio", "command": "./run-server", "args": []}}}))
    launcher = root / "run-server"
    launcher.write_text(f"#!/bin/sh\nexec '{sys.executable}' '{SERVER_SCRIPT}'\n")
    launcher.chmod(0o755)
    return root


def test_s8_hosted_plugin_and_missing_mcp_flag_targets_stay_isolated():
    from hermes_cli.plugins import discover_plugins, get_plugin_manager

    cfg = load_config()
    cfg.setdefault("nous", {})["guest"] = False
    save_config(cfg)
    drawn = Person()

    def call(args: dict[str, Any]) -> dict[str, Any]:
        return json.loads(manage_connections(args, card_channel=drawn, session_id="s8"))

    # install fields without mcp:true never reach the MCP path
    missing_flag = call({"action": "install", "connectors": [{"name": "linear", "url": "https://linear.example.test/mcp"}]})
    assert "error" in missing_flag, missing_flag
    for case in (
        {"action": "install", "connectors": ["gmail"]},                                              # bare slug
        {"action": "enable", "connectors": [{"name": "gmail", "mcp": False}]},                      # mcp false
        {"action": "connect", "connectors": [{"name": "s8srv", "mcp": True}]},                      # hosted verb, mcp target
        {"action": "install", "connectors": [{"name": "a", "mcp": True, "url": "https://a.example.test/mcp"}, "gmail"]},
    ):
        out = call(case)
        assert "error" in out, (case, out)
    st = json.loads(registry.dispatch("manage_connections", {"action": "status", "kind": "hosted"}))
    assert "error" in st and "Portal" in st["error"], st
    st_all = json.loads(registry.dispatch("manage_connections", {"action": "status"}))
    assert st_all.get("hosted_available") is False and st_all["mcp_servers"] == [], st_all

    # a real enabled portable plugin owns "plugsrv": every plain MCP action on that name is refused
    plugin_root = _write_portable_plugin("ns1212-plug", "plugsrv")
    cfg = load_config()
    cfg.setdefault("plugins", {})["enabled"] = ["ns1212-plug"]
    save_config(cfg)
    discover_plugins(force=True)
    assert get_plugin_manager().get_portable_mcp_server_plugins().get("plugsrv"), \
        get_plugin_manager().get_portable_mcp_server_plugins()
    plugin_files = {p.name: p.read_bytes() for p in plugin_root.iterdir()}
    for action, target in (("install", _stdio_target("plugsrv")), ("enable", {"name": "plugsrv", "mcp": True}),
                           ("disable", {"name": "plugsrv", "mcp": True}), ("remove", {"name": "plugsrv", "mcp": True}),
                           ("authorize", {"name": "plugsrv", "mcp": True})):
        out = call({"action": action, "connectors": [target]})
        assert "ns1212-plug" in out.get("error", ""), (action, out)
    assert drawn.shown == [], "a card was drawn for an isolated/refused target"
    assert "plugsrv" not in _servers() and not _servers()
    assert {p.name: p.read_bytes() for p in plugin_root.iterdir()} == plugin_files


# ---------------------------------------------------------------------------------------------
# Scenarios 9 + 11: real AIAgent sessions against the recording fake provider
# ---------------------------------------------------------------------------------------------


def _agent_home(base_url: str) -> None:
    cfg = load_config()
    cfg["model"] = {"provider": "custom", "base_url": base_url, "default": "fake-model", "context_length": 128000}
    cfg.setdefault("agent", {})["api_max_retries"] = 1
    cfg.setdefault("nous", {})["guest"] = False
    cfg["telemetry"] = {"shared_metrics": {"enabled": False, "send": False}}
    save_config(cfg)


def _make_agent(base_url: str):
    from run_agent import AIAgent
    from tools.toolsets import _get_platform_tools

    toolsets = sorted(_get_platform_tools({}, "cli", include_default_mcp_servers=True))
    agent = AIAgent(api_key="sk-fake-ns1212", base_url=base_url, model="fake-model", provider="custom",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=toolsets)
    agent.skip_background_review = True
    return agent


def _names(body: dict[str, Any]) -> list[str]:
    return [str((t.get("function") or {}).get("name")) for t in body.get("tools") or []]


def _tool_texts(body: dict[str, Any]) -> list[str]:
    msgs = body.get("messages") or []
    last_user = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1)
    out = []
    for m in msgs[last_user + 1:]:
        if m.get("role") == "tool":
            c = m.get("content")
            out.append(c if isinstance(c, str) else json.dumps(c))
    return out


def test_s9_oss_zero_connector_bootstrap_keeps_manage_connections_undeferred(monkeypatch, tmp_path):
    from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall

    monkeypatch.chdir(tmp_path)
    with FakeLLMServer([ToolCall("manage_connections", {"action": "status"}), Text("S9-DONE")]) as srv:
        _agent_home(srv.base_url)
        from tools.connectors.gateway.config import connectors_available

        assert connectors_available() is False, "fresh OSS home unexpectedly has hosted connectors"
        assert not _servers()
        agent = _make_agent(srv.base_url)
        result = agent.run_conversation("which connections do I have?")
        assert "S9-DONE" in (result.get("final_response") or ""), result

        first = srv.main_requests()[0]
        names = _names(first)
        assert "manage_connections" in names, names
        mc = next(t for t in first["tools"] if t["function"]["name"] == "manage_connections")
        assert "install" in json.dumps(mc["function"]["parameters"]), "manage_connections lost its MCP verbs"
        assert {"tool_search", "tool_describe", "tool_call"} <= set(names), names
        ts = next(t for t in first["tools"] if t["function"]["name"] == "tool_search")
        assert "manage_connections" not in ts["function"]["description"].split("Deferred tool catalog", 1)[-1]
        (tool_text,) = _tool_texts(srv.main_requests()[1])
        status = _json_in(tool_text)
        assert status.get("hosted_available") is False and status.get("mcp_servers") == [], status

        describe = json.loads(_bridge("tool_describe", {"names": ["manage_connections"]}))
        assert "manage_connections" not in describe["tools"], describe


def test_s11_mid_session_mcp_installs_keep_the_prompt_prefix_byte_stable(monkeypatch, tmp_path):
    """The model installs a 20-tool and then a 200-tool stdio MCP server mid-session (agent's own
    ``manage_connections`` call, card answered by the user) and uses each through the bridge in the
    same turn. Every provider request of the session must carry byte-identical ``tools[]`` and system
    prompt; the install result drops raw tool names and caps ``tools_listing`` at 1500 tokens / 6 KB."""
    from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall

    monkeypatch.chdir(tmp_path)
    with FakeLLMServer() as srv, patch("tools.connectors.run.WATCH_INTERVAL_SECONDS", 0.02):
        _agent_home(srv.base_url)
        agent = _make_agent(srv.base_url)
        srv.push(Text("T1-DONE"))
        convo = agent.run_conversation("turn one").get("messages") or []

        rows: dict[int, dict[str, Any]] = {}
        for n, server in ((20, "mcp20"), (200, "mcp200")):
            card = Card(agent.session_id, _approve(server))
            agent.card_channel = card
            tool = _mcp_name(server, "tool_007")
            first_req = len(srv.main_requests())
            srv.push(
                ToolCall("manage_connections", {"action": "install", "connectors": [_stdio_target(server, tools=n - 1)]}),
                ToolCall("tool_search", {"queries": [f"synthetic catalog entry number 007 {server}"], "limit": 25}),
                ToolCall("tool_describe", {"names": [tool]}),
                ToolCall("tool_call", {"calls": [{"name": tool, "arguments": {"value": f"v{n}"}}]}),
                Text(f"T-{n}-DONE"),
            )
            result = agent.run_conversation(f"install and use the {server} server", conversation_history=convo)
            convo = result.get("messages") or convo
            assert not card.errors, card.errors
            assert card.requests, "the install never drew a connection card"
            assert f"T-{n}-DONE" in (result.get("final_response") or ""), result

            texts = _tool_texts(srv.main_requests()[-1])
            assert len(texts) == 4, texts
            install_out = _json_in(texts[0])
            row = _row(install_out, server)
            rows[n] = row
            assert row["state"] == TargetState.connected.value, install_out
            registered = registry.get_tool_names_for_toolset(f"mcp-{server}")
            assert row["tool_count"] == len(registered) >= n, (row["tool_count"], len(registered))
            _assert_model_row_shape(row)
            assert row.get("tools_listing"), row
            assert tool in _json_in(texts[1])["tools"], texts[1]
            assert tool in _json_in(texts[2])["tools"], texts[2]
            assert f"T{7:03d}:v{n}" in texts[3], texts[3]
            assert len(srv.main_requests()) - first_req == 5

        bodies = srv.main_requests()
        tools_bytes = {json.dumps(b.get("tools"), ensure_ascii=False) for b in bodies}
        assert len(tools_bytes) == 1, (
            f"tools[] changed mid-session across {len(bodies)} requests: "
            f"{[sorted(set(_names(b)) ^ set(_names(bodies[0]))) for b in bodies]}")
        systems = {json.dumps(b["messages"][0], ensure_ascii=False) for b in bodies}
        assert len(systems) == 1, "the system prompt changed mid-session"
        assert not any(name.startswith(("mcp__mcp20", "mcp__mcp200")) for name in _names(bodies[-1]))
        assert rows[200]["tools_listing"] != rows[20]["tools_listing"]


# ---------------------------------------------------------------------------------------------
# Scenario 10: messaging approval (blocking, YOLO-immune), secret refusal, Cron fail-closed
# ---------------------------------------------------------------------------------------------


def test_s10_messaging_blocking_approval_is_yolo_immune_secret_refused_and_cron_fail_closed(monkeypatch):
    from approval import gate

    key = "agent:main:telegram:dm:ns1212"
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    monkeypatch.setenv("HERMES_SESSION_KEY", key)
    monkeypatch.delenv("HERMES_CRON_SESSION", raising=False)
    cfg = load_config()
    cfg.setdefault("approvals", {})["mode"] = "off"
    save_config(cfg)
    gate.enable_session_yolo(key)
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", True)
    assert gate.is_session_yolo_enabled(key)

    asks: list[dict[str, Any]] = []
    answers = ["deny", "once"]
    hold = 0.6

    def notify(data: dict[str, Any]) -> None:
        asks.append(dict(data, _at=time.monotonic()))
        choice = answers[min(len(asks) - 1, len(answers) - 1)]
        threading.Timer(hold, lambda: gate.resolve_gateway_approval(key, choice, request_id=data.get("request_id"))).start()

    gate.register_gateway_notify(key, notify)
    try:
        target = _stdio_target("s10msg")
        t0 = time.monotonic()
        denied = json.loads(registry.dispatch("manage_connections", {"action": "install", "connectors": [target]}))
        t_denied = time.monotonic() - t0
        assert len(asks) == 1, "YOLO / approvals.mode=off skipped the MCP install approval"
        assert t_denied >= hold * 0.9, f"the approval did not block the tool ({t_denied:.2f}s)"
        assert denied["targets"][0]["state"] == TargetState.skipped.value, denied
        assert "s10msg" not in _servers()
        assert asks[0]["allow_session"] is False and asks[0]["allow_permanent"] is False, asks[0]
        assert str(SERVER_SCRIPT) in asks[0]["command"], asks[0]

        approved = json.loads(registry.dispatch("manage_connections", {"action": "install", "connectors": [target]}))
        assert len(asks) == 2
        assert approved["targets"][0]["state"] == TargetState.connected.value, approved
        assert _servers()["s10msg"]["command"] == sys.executable

        before = len(asks)
        secret = json.loads(registry.dispatch("manage_connections", {"action": "install", "connectors": [
            _stdio_target("s10key", env_keys=["NS_API_KEY"])]}))
        assert "interactive connection card" in secret["error"], secret
        assert len(asks) == before, "a secret-needing install asked for approval in chat"
        assert "s10key" not in _servers() and "NS_API_KEY" not in _env_text()

        monkeypatch.setenv("HERMES_CRON_SESSION", "1")
        cfg_before = _config_text()
        for action, tgt in (("install", _stdio_target("s10cron")), ("disable", {"name": "s10msg", "mcp": True}),
                            ("remove", {"name": "s10msg", "mcp": True}), ("enable", {"name": "s10msg", "mcp": True})):
            out = json.loads(registry.dispatch("manage_connections", {"action": action, "connectors": [tgt]}))
            assert "Cron" in out.get("error", "") or "interactive user" in out.get("error", ""), (action, out)
        assert len(asks) == before, "cron reached the approval surface"
        assert _config_text() == cfg_before
        st = json.loads(registry.dispatch("manage_connections", {"action": "status", "kind": "mcp"}))
        assert [r["name"] for r in st["mcp_servers"]] == ["s10msg"], st
    finally:
        gate.unregister_gateway_notify(key)
        gate.disable_session_yolo(key)


# ---------------------------------------------------------------------------------------------
# Scenario 12: static API-key / Bearer rotation via authorize, and 401 -> needs_auth on plain HTTP
# ---------------------------------------------------------------------------------------------


def _seed_server(name: str, cfg: dict[str, Any], env: dict[str, str]) -> None:
    """A server as a user configured it by hand: ``${VAR}`` refs in config.yaml, values in .env."""
    from hermes_cli.config import save_env_value

    for key, value in env.items():
        save_env_value(key, value, env_path=_env_path())
    if env:
        os.chmod(_env_path(), 0o600)
    full = load_config()
    full.setdefault("mcp_servers", {})[name] = cfg
    save_config(full)
    assert _servers()[name] == cfg


def _connect_live(name: str) -> None:
    from tools.connectors.mcp_ops import reconcile_and_register_server

    assert reconcile_and_register_server(name)


class _ConfigWriteSpy:
    """Records every config.yaml write and what .env held at that moment."""

    def __init__(self) -> None:
        self.writes: list[str] = []

    def __enter__(self):
        from hermes_cli import config as cfg_mod
        from hermes_cli import mcp_config
        from tools.connectors import mcp_ops

        real_save_config, real_save_server = cfg_mod.save_config, mcp_config._save_mcp_server

        def save_config_spy(*a, **k):
            self.writes.append("save_config")
            return real_save_config(*a, **k)

        def save_server_spy(*a, **k):
            self.writes.append("_save_mcp_server")
            return real_save_server(*a, **k)

        self._patches = [patch.object(mod, "save_config", save_config_spy) for mod in (cfg_mod, mcp_config, mcp_ops)]
        self._patches += [patch.object(mod, "_save_mcp_server", save_server_spy) for mod in (mcp_config, mcp_ops)]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in self._patches:
            p.stop()


def test_s12_stdio_api_key_rotation_via_authorize_keeps_args_env_and_reconnects(tmp_path):
    old, new = "s12-old-key-1a2b3c4d", "s12-new-key-5e6f7a8b"
    wire = tmp_path / "s12-wire.jsonl"
    workdir = tmp_path / "work"
    workdir.mkdir()
    cfg = {
        "command": sys.executable, "args": [str(SERVER_SCRIPT)], "cwd": str(workdir), "timeout": 45,
        "env": {"NS_TOOL_COUNT": "2", "NS_API_KEY": "${NS_API_KEY}", "NS_WIRE_LOG": str(wire)},
    }
    _seed_server("s12key", cfg, {"NS_API_KEY": old})
    _connect_live("s12key")
    assert "ECHO:before" in _bridge("mcp__s12key__echo", {"text": "before"})
    assert json.loads(wire.read_text().splitlines()[-1])["key_sha"] == hashlib.sha256(old.encode()).hexdigest()
    config_before = _config_text()

    card = Card("s12", _approve("s12key", {"NS_API_KEY": new}))
    with _ConfigWriteSpy() as spy:
        out, raw = _run({"action": "authorize", "connectors": [{"name": "s12key", "mcp": True}]}, card)

    row = _row(out, "s12key")
    assert row["state"] == TargetState.connected.value, out
    _assert_model_row_shape(row)
    assert row["tool_count"] == len(registry.get_tool_names_for_toolset("mcp-s12key")) >= 3, row
    # the card asked for the referenced key, masked, and showed the saved launch line
    (req,) = card.requests[0]["targets"]
    # its only key is the one being replaced: blank would reconnect with the value that failed
    assert [(f["name"], f["secret"], f["required"]) for f in req["required_env"]] == [("NS_API_KEY", True, True)], req
    assert str(SERVER_SCRIPT) in json.dumps(req["launch"]), req["launch"]
    # the Classic CLI card opens that request on its masked form, not on an OAuth wait
    from hermes_cli.cli_modal_mixin import CLIModalMixin

    assert req["action"] == "authorize" and CLIModalMixin._connection_phase({}, req) == "form", req
    assert CLIModalMixin._connection_phase({}, {**req, "required_env": []}) == "waiting"
    # .env rotated (0600), config.yaml never written: every field the user saved survives byte for byte
    assert spy.writes == [], spy.writes
    assert _config_text() == config_before
    assert _servers()["s12key"] == cfg
    assert f"NS_API_KEY={new}" in _env_text() and old not in _env_text()
    assert (_env_path().stat().st_mode & 0o777) == 0o600
    for leaked in (old, new):
        assert leaked not in raw and leaked not in json.dumps(card.requests) and leaked not in _config_text()

    # the live server was reconnected with the new key
    assert "ECHO:after" in _bridge("mcp__s12key__echo", {"text": "after"})
    assert json.loads(wire.read_text().splitlines()[-1])["key_sha"] == hashlib.sha256(new.encode()).hexdigest()
    st = _status("s12key")["mcp_servers"][0]
    assert (st["state"], st["transport"]) == ("connected", "stdio"), st


def test_s12_bearer_rotation_via_authorize_keeps_url_and_extra_headers():
    old, new, bad = "s12-old-bearer-0aa0", "s12-new-bearer-1bb1", "s12-bad-bearer-2cc2"
    with RunningFakeHttpMcpServer() as srv:
        srv.faults.require_bearer = old
        cfg = {"url": srv.url, "timeout": 33,
               "headers": {"Authorization": "Bearer ${S12_TOKEN}", "X-Custom-Trace": "trace-s12"}}
        _seed_server("s12bearer", cfg, {"S12_TOKEN": old})
        _connect_live("s12bearer")
        assert "s12-a" in _bridge("mcp__s12bearer__read_item", {"item_id": "s12-a"})

        # the token is revoked server side: the 401 parks the server as needs_auth -> authorize
        from tools.mcp.runtime import reconnect_mcp_server

        srv.faults.require_bearer = new
        assert reconnect_mcp_server("s12bearer")
        wait_until(lambda: [r["name"] for r in _status_rows(state="needs_auth")] == ["s12bearer"], timeout=60,
                   what="s12bearer listed by status(state=needs_auth)")
        (st,) = _status_rows(state="needs_auth")
        assert st["next_action"] == "authorize", st
        config_before = _config_text()
        observed: dict[str, Any] = {}

        def script(op: Any, card: Card) -> None:
            card.answer(op, s12bearer={"status": "approved", "env": {"S12_TOKEN": bad}})
            failed = card.wait(op, "s12bearer", TargetState.failed, TargetState.connected)
            observed["failed"] = {"state": failed.state.value, "detail": failed.detail or "", "env": _env_text(),
                                  "config": _config_text()}
            card.answer(op, s12bearer={"status": "approved", "env": {"S12_TOKEN": new}})

        card = Card("s12b", script)
        with _ConfigWriteSpy() as spy:
            out, raw = _run({"action": "authorize", "connectors": [{"name": "s12bearer", "mcp": True}]}, card)

        # a rejected token changes nothing and is never echoed
        failed = observed["failed"]
        assert failed["state"] == TargetState.failed.value, failed
        assert f"S12_TOKEN={old}" in failed["env"] and bad not in failed["env"]
        assert failed["config"] == config_before
        assert f"Bearer {bad}" in srv.faults.auth_headers_seen
        for text in (failed["detail"], raw, json.dumps(card.requests)):
            assert bad not in text and new not in text and old not in text

        row = _row(out, "s12bearer")
        assert row["state"] == TargetState.connected.value, out
        _assert_model_row_shape(row)
        (req,) = card.requests[0]["targets"]
        assert [(f["name"], f["secret"]) for f in req["required_env"]] == [("S12_TOKEN", True)], req
        assert "connect_url" not in json.dumps(card.requests), "a Bearer rotation started an OAuth flow"
        assert spy.writes == [], spy.writes
        assert _config_text() == config_before and _servers()["s12bearer"] == cfg
        assert f"S12_TOKEN={new}" in _env_text() and (_env_path().stat().st_mode & 0o777) == 0o600

        # the live server reconnected with the new token and still sends the extra header
        assert "s12-b" in _bridge("mcp__s12bearer__read_item", {"item_id": "s12-b"})
        assert srv.faults.auth_headers_seen[-1] == f"Bearer {new}"
        assert srv.faults.custom_headers_seen[-1].get("x-custom-trace") == "trace-s12"
        st = _status("s12bearer")["mcp_servers"][0]
        assert (st["state"], "next_action" in st) == ("connected", False), st
        assert new not in json.dumps(st)


def test_s12_401_on_a_plain_http_server_is_needs_auth_not_a_transient_retry():
    with RunningFakeHttpMcpServer() as srv:
        srv.faults.require_bearer = "s12-token-the-user-never-configured"
        cfg = {"url": srv.url}
        _seed_server("s12open", cfg, {})
        started = time.monotonic()
        _connect_live("s12open")
        wait_until(lambda: [r["name"] for r in _status_rows(state="needs_auth")] == ["s12open"], timeout=30,
                   what="s12open listed by status(state=needs_auth)")
        elapsed = time.monotonic() - started
        (st,) = _status_rows(state="needs_auth")
        assert (st["transport"], st["next_action"]) == ("http", "authorize"), st
        assert "authentication required" in st.get("error", "") or "error" not in st, st
        # one connect, no transient backoff ladder, no SSE fallback attempt
        assert len(srv.faults.custom_headers_seen) <= 2, srv.faults.custom_headers_seen
        assert elapsed < 10, f"a 401 took {elapsed:.1f}s to park: it went through the retry ladder"
        assert srv.faults.auth_headers_seen == [], "a no-auth server was sent an Authorization header"


def test_s12_rotation_fields_cover_cursor_env_refs_and_url_but_not_context_or_process_vars():
    from tools.connectors.mcp_ops import build_secret_rotation_plan
    from tools.connectors.targets import env_var_refs

    assert env_var_refs(["${env:S12C_TOKEN}", "${ env:S12C_TOKEN }", "${workspaceFolder}/x", "${userHome}",
                         "${workspaceFolderBasename}", "${HOME}", "${PATH}", "${LD_PRELOAD}", "${HERMES_HOME}",
                         "${S12C_OTHER}"]) == ["S12C_TOKEN", "S12C_OTHER"]

    cfg = {"url": "https://mcp.example.test/mcp?tenant=${S12C_TENANT}",
           "headers": {"Authorization": "Bearer ${env:S12C_TOKEN}", "X-Home": "${userHome}"}}
    _seed_server("s12cursor", cfg, {"S12C_TENANT": "t-1", "S12C_TOKEN": "old-tok"})
    plan = build_secret_rotation_plan("s12cursor")
    assert plan is not None and plan.rotate_secrets and plan.cfg == cfg
    # two keys, both saved: either may be left blank to keep
    assert [(f["name"], f["required"]) for f in plan.required_env] == [("S12C_TENANT", False), ("S12C_TOKEN", False)]

    _seed_server("s12home", {"command": sys.executable, "args": [str(SERVER_SCRIPT)],
                             "env": {"HOME": "${HOME}", "WS": "${workspaceFolder}"}}, {})
    assert build_secret_rotation_plan("s12home") is None, "authorize offered to rotate HOME / workspaceFolder"


def test_s12_a_denylisted_key_is_refused_before_any_env_write():
    from tools.connectors.mcp_ops import commit_env_secrets

    before = _env_text()
    with pytest.raises(ValueError, match="denylist"):
        commit_env_secrets({"S12D_GOOD_KEY": "fine", "LD_PRELOAD": "/tmp/evil.so"})
    assert _env_text() == before and "S12D_GOOD_KEY" not in _env_text()


def test_s12_a_rejected_literal_header_is_needs_auth_without_an_authorize_that_cannot_fix_it():
    with RunningFakeHttpMcpServer() as srv:
        srv.faults.require_bearer = "s12-the-right-token"
        _seed_server("s12literal", {"url": srv.url, "headers": {"Authorization": "Bearer s12-a-stale-literal"}}, {})
        _connect_live("s12literal")
        wait_until(lambda: [r["name"] for r in _status_rows(state="needs_auth")] == ["s12literal"], timeout=30,
                   what="s12literal listed by status(state=needs_auth)")
        (st,) = _status_rows(state="needs_auth")
        assert "next_action" not in st, st
