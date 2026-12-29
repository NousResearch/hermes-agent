"""A chat started before any provider was set up takes the one connected later once, then keeps it."""
import asyncio
import json
import sqlite3
import threading
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from tests.gateway.fixtures.local_recovery_probe import Model, child_env, daemon, rpc, websocket
from tests.waiting import async_wait_until

pytestmark = pytest.mark.platforms("linux")


class _Endpoint(Model):
    def do_GET(self):
        body = json.dumps({"data": [{"id": name} for name in self.server.models]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextmanager
def _endpoint(*models):
    peer = ThreadingHTTPServer(("127.0.0.1", 0), _Endpoint)
    peer.models, peer.requests = models, []
    threading.Thread(target=peer.serve_forever, daemon=True).start()
    try:
        yield peer
    finally:
        peer.shutdown()
        peer.server_close()


def _replay(tmp_path, *, pick=None, unnamed=False):
    """No provider (or, *unnamed*, *first* without a model name), a first message, *first* connected, two quick messages (and *pick*), then *second* becomes
    the default and one more message: the models each endpoint was asked for."""
    root, home, user = Path(__file__).resolve().parents[2], tmp_path / "state", tmp_path / "user"
    home.mkdir(mode=0o700)
    user.mkdir()

    def configure(peer=None, named=True):
        # What the setup window writes for a custom endpoint, its key inline.
        route = {"model": {"provider": "custom", "default": peer.models[0], "api_key": f"key-of-{peer.models[0]}",
                           "base_url": f"http://127.0.0.1:{peer.server_port}/v1"}} if peer else {}
        if not named:
            del route["model"]["default"]
        (home / "config.yaml").write_text(json.dumps({
            "gateway": {"multiplex_profiles": False}, "auxiliary": {"title_generation": {"enabled": False}},
            **route}), encoding="utf-8")

    async def drive(desc, first, second):
        async with websocket(home, desc) as ws:
            async def call(method, **params):
                reply = await rpc(ws, method, **params)
                assert "result" in reply, reply
                return reply["result"]

            async def send(*texts):
                for text in texts:
                    await call("prompt.submit", session_id=sid, input_id=text, text=text)

                def settled():
                    with sqlite3.connect(home / "state.db") as db:
                        done = dict(db.execute("SELECT request_id, status FROM session_admissions"))
                    return all(done.get(text) == "terminal" for text in texts)
                await async_wait_until(settled, timeout=40, what=f"{texts} terminal")

            if unnamed:
                configure(first, named=False)
            sid = (await call("session.create", source="gui", request_id="chat", toolsets=[]))["session_id"]
            await send("before any provider")
            if not unnamed:
                configure(first)
            await send("connected", "and again")
            if pick:
                now = await call("session.resume", session_id=sid)
                await call("session.mutate", session_id=sid, request_id="pick", operation="model", payload={"model": pick},
                           expected_revision=now["revision"], expected_generation=now["execution_generation"])
            configure(second)
            await send("after the default changed")

    configure()
    env = child_env()
    env.update(HOME=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root), PYTHONUNBUFFERED="1")
    with _endpoint("first", "picked") as first, _endpoint("second") as second:
        with daemon(root, home, env, barrier=False) as (_, desc):
            asyncio.run(drive(desc, first, second))
    return [r["model"] for r in first.requests], [r["model"] for r in second.requests]


def test_a_chat_started_with_no_provider_takes_the_connected_one_once_and_keeps_it(tmp_path):
    asked, elsewhere = _replay(tmp_path)
    # The two quick messages may be answered in one request.
    assert (set(asked), len(asked) in {2, 3}, elsewhere) == ({"first"}, True, [])


def test_a_model_picked_in_that_chat_holds_after_the_default_changes(tmp_path):
    asked, elsewhere = _replay(tmp_path, pick="picked")
    assert (asked[-1], elsewhere) == ("picked", [])


def test_a_chat_served_by_an_endpoint_with_no_model_name_stays_there(tmp_path):
    asked, elsewhere = _replay(tmp_path, unnamed=True)
    assert (len(asked) in {3, 4}, elsewhere) == (True, [])
