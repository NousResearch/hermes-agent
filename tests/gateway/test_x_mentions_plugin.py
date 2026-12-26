"""X mentions plugin against a stand-in X API on loopback (no real account, no network)."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from gateway.config import PlatformConfig
from tests.gateway._plugin_adapter_loader import load_plugin_adapter

_x = load_plugin_adapter("x_mentions")

BOT_ID, HANDLE, FRIEND_ID, STRANGER_ID = "1000", "hermesbot", "2000", "3000"
MENTIONS = {
    "data": [
        # Addressed: a top-level post naming the account.
        {"id": "501", "text": "@hermesbot what's the weather like on Mars?", "author_id": FRIEND_ID},
        # Not addressed: a reply inside someone else's thread that merely carries the handle.
        {"id": "502", "text": "@someone @hermesbot lol", "author_id": STRANGER_ID, "in_reply_to_user_id": "4000"},
        # The account's own post.
        {"id": "503", "text": "hello from @hermesbot", "author_id": BOT_ID},
    ],
    "includes": {"users": [{"id": FRIEND_ID, "username": "friend"}, {"id": STRANGER_ID, "username": "stranger"}]},
    "meta": {"newest_id": "503", "result_count": 3},
}


class _StandInX:
    """Serves the same mentions page on every poll (a repeated event) and records every post."""

    def __init__(self):
        self.posts: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def _reply(self, code, body):
                raw = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                self._reply(200, MENTIONS)

            def do_POST(self):
                outer.posts.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self._reply(201, {"data": {"id": f"9{len(outer.posts)}", "text": outer.posts[-1]["text"]}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def stand_in():
    server = _StandInX()
    yield server
    server.close()


def _config(api_base, enabled=True):
    return PlatformConfig(enabled=enabled, extra={
        "token": "test-token", "user_id": BOT_ID, "handle": HANDLE, "api_base": api_base})


def test_only_an_addressed_mention_reaches_the_agent_once_and_replies_stay_drafts(stand_in, tmp_path):
    store = _x.DraftStore(tmp_path / "drafts.json")
    adapter = _x.XMentionsAdapter(_config(stand_in.url), store=store)
    delivered = []

    async def fake_turn(event):
        delivered.append(event)

    adapter.handle_message = fake_turn

    async def run():
        assert await adapter.connect()
        adapter._task.cancel()  # drive polls by hand
        try:
            await adapter.poll_once()
            await adapter.poll_once()  # the same page again: a repeated event
            return (await adapter.send("501", "Cold, about -60C."), await adapter.send("502", "spam"),
                    await adapter.send("501", "Cold: about -60C on average."))
        finally:
            await adapter.disconnect()

    first, unaddressed, second = asyncio.run(run())

    assert [e.message_id for e in delivered] == ["501"]
    assert "untrusted" in delivered[0].text and delivered[0].source.user_id == FRIEND_ID
    assert first.success and second.success and not unaddressed.success
    mentions = store.read()["mentions"]
    assert set(mentions) == {"501"}
    assert mentions["501"]["status"] == "drafted"
    assert mentions["501"]["draft"] == "Cold: about -60C on average."  # one draft per mention
    assert stand_in.posts == []  # nothing public without the owner


def test_publish_needs_an_enabled_route_a_reachable_api_and_happens_once(stand_in, tmp_path):
    store = _x.DraftStore(tmp_path / "drafts.json")
    store.record_mention({"id": "501", "text": "@hermesbot hi", "author_id": FRIEND_ID}, "friend")
    assert store.save_draft("501", "Hi friend!") == ""

    with pytest.raises(_x.PublishError, match="disabled"):
        _x.publish_draft("501", config=_config(stand_in.url, enabled=False), store=store)

    dead = _StandInX()
    dead_url = dead.url
    dead.close()
    with pytest.raises(_x.PublishError, match="unavailable"):
        _x.publish_draft("501", config=_config(dead_url), store=store)
    assert store.read()["mentions"]["501"]["status"] == "drafted"
    assert stand_in.posts == []

    assert _x.publish_draft("501", config=_config(stand_in.url), store=store) == "91"
    with pytest.raises(_x.PublishError, match="already"):
        _x.publish_draft("501", config=_config(stand_in.url), store=store)
    assert stand_in.posts == [{"text": "Hi friend!", "reply": {"in_reply_to_tweet_id": "501"}}]
