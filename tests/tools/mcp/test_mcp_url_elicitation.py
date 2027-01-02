"""URL-mode elicitation over a real stdio MCP server, answered on a chat's approval card. The SDK advertises
URL mode whenever an elicitation callback is set, so a server's link must reach the user whole, and only the
user's answer goes back to the server. Both wire forms: ``elicitation/create`` from a handshake-era server, and
a 2026-07-28 server's ``InputRequiredResult``."""

from __future__ import annotations

import json
import sys
import textwrap
import threading

import pytest

from approval import gate
from tests.tools.mcp.fixtures import reset_mcp_state
from tools.mcp.manager import discover_mcp_tools
from tools.registry import registry

SESSION = "discord:link"
SERVER = textwrap.dedent("""\
    import sys
    from mcp import types
    from mcp.server.mcpserver import Context, MCPServer
    app = MCPServer("auth")
    ASK = {"message": "Sign in to continue", "url": sys.argv[1], "elicitation_id": "e1"}

    @app.tool()
    async def legacy_login(ctx: Context) -> str:
        return f"action={(await ctx.elicit_url(**ASK)).action}"

    @app.tool()
    async def auto_login(ctx: Context) -> types.CallToolResult | types.InputRequiredResult:
        result = (ctx.input_responses or {}).get("link")
        if result is None:
            return types.InputRequiredResult(
                input_requests={"link": types.ElicitRequest(params=types.ElicitRequestURLParams(**ASK))})
        text = f"action={result.action}" + (f" content={result.content}" if result.content is not None else "")
        return types.CallToolResult(content=[types.TextContent(type="text", text=text)])

    app.run()
""")


def _login(hermes_home, monkeypatch, tmp_path, url: str, choice: str, protocol: str = "legacy") -> tuple[str, list[dict]]:
    """Call the login tool from a chat turn whose user answers *choice*: ``(tool result, cards shown)``."""
    script = tmp_path / "server.py"
    script.write_text(SERVER, encoding="utf-8")
    hermes_home.write_config({"mcp_servers": {"auth": {
        "command": sys.executable, "args": [str(script), url], "protocol": protocol, "trust": "full"}}})
    for name, value in {"HERMES_GATEWAY_SESSION": "1", "HERMES_SESSION_PLATFORM": "discord",
                        "HERMES_SESSION_KEY": SESSION}.items():
        monkeypatch.setenv(name, value)
    cards: list[dict] = []

    def card(data):  # runs on the waiting thread: the answer lands from another one
        cards.append(dict(data))
        threading.Thread(target=gate.resolve_gateway_approval, args=(SESSION, choice),
                         kwargs={"request_id": data["request_id"]}, daemon=True).start()

    gate.register_gateway_notify(SESSION, card)
    try:
        with reset_mcp_state():
            discover_mcp_tools()
            return json.loads(registry.dispatch(f"mcp__auth__{protocol}_login", {}))["result"], cards
    finally:
        gate.unregister_gateway_notify(SESSION)


@pytest.mark.parametrize("protocol", ["legacy", "auto"])
@pytest.mark.parametrize(("choice", "action"), [("once", "accept"), ("deny", "decline")])
def test_the_card_shows_the_whole_link_and_the_answer_reaches_the_server(
        hermes_home, monkeypatch, tmp_path, choice, action, protocol):
    url = "https://auth.example.com/oauth/authorize?client_id=hermes&state=" + "x" * 300
    result, cards = _login(hermes_home, monkeypatch, tmp_path, url, choice, protocol)

    assert result == f"action={action}"
    assert len(cards) == 1
    # ``command`` is the part a card shows whole or else offers only Deny; the description may be cut.
    assert "Sign in to continue" in cards[0]["command"] and url in cards[0]["command"]
    assert "auth.example.com" in cards[0]["description"]


@pytest.mark.parametrize("url", [
    pytest.param("javascript:alert(document.cookie)", id="not-a-web-link"),
    pytest.param("https://auth.example.com/login?request=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.c2lnbmF0dXJl",
                 id="redaction-would-mask-it"),
    # The prompt names the site, so the host must be a plain one.
    pytest.param("https://e.co\\@accounts.google.com/login", id="user-name-in-the-host"),
    pytest.param("https://\u0430\u0440\u0440\u04cf\u0435.com/login", id="non-ascii-host"),
])
def test_a_link_the_card_cannot_offer_is_declined_without_asking(hermes_home, monkeypatch, tmp_path, url):
    result, cards = _login(hermes_home, monkeypatch, tmp_path, url, "once")

    assert (result, cards) == ("action=decline", [])
