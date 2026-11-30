"""A missing console must not abort MCP browser authorization (refs #161609)."""

import asyncio
import io

import pytest

pytest.importorskip("mcp.client.auth.oauth2")

import tools.mcp_oauth as oauth


class BrokenStderr(io.StringIO):
    def __init__(self, failure_at):
        super().__init__()
        self.failure_at = failure_at
        self.messages = 0

    def write(self, text):
        if text != "\n":
            self.messages += 1
        if self.messages >= self.failure_at:
            raise BrokenPipeError("console reader closed")
        return super().write(text)


@pytest.mark.parametrize("failure_at", [1, 2, 3])
def test_redirect_handler_opens_browser_despite_broken_console(monkeypatch, failure_at):
    monkeypatch.setenv("SSH_CLIENT", "test-client")
    monkeypatch.setattr(oauth.sys, "stderr", BrokenStderr(failure_at))
    monkeypatch.setattr(oauth, "_can_open_browser", lambda: True)
    opened = []
    monkeypatch.setattr(oauth.webbrowser, "open", lambda url: opened.append(url) or True)
    url = "https://auth.example/authorize?state=test-state"

    async def redirect():
        with oauth.force_interactive_oauth():
            await oauth._make_redirect_handler(12345)(url)

    asyncio.run(redirect())
    assert opened == [url]


def test_announce_opens_browser_with_closed_stderr(monkeypatch):
    stream = io.StringIO()
    stream.close()
    monkeypatch.setattr(oauth.sys, "stderr", stream)
    monkeypatch.setattr(oauth, "_can_open_browser", lambda: True)
    opened = []
    monkeypatch.setattr(oauth.webbrowser, "open", lambda url: opened.append(url) or True)

    oauth._announce_authorization_url("https://auth.example/authorize", 12345, None)

    assert opened == ["https://auth.example/authorize"]
