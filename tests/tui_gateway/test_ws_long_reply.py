"""A long reply (``session.resume`` of a big chat) is packed in a worker and sent as UTF-8 bytes.

Clients must not be able to tell: the same JSON, the same -32603 for an unserializable payload (#92506),
the same U+FFFD for a lone surrogate (#97288), an ordinary text frame, and the same order on the socket.
"""
import asyncio
import collections
import contextlib
import datetime
import json
import logging
import math
import random
import socket
import threading

import pytest
from fastapi import FastAPI, WebSocket
from hypothesis import given, settings
from hypothesis import strategies as st
from uvicorn.protocols.websockets import auto as uvicorn_auto
from websockets.asyncio.client import connect

from hermes_cli.web_server_lifecycle import build_listener_server
from tests.waiting import async_wait_until
from tui_gateway import transport as transport_mod
from tui_gateway import ws as ws_mod
from tui_gateway.transport import LONG_LIST, carries_long_list, pack_frame, serialize_frame

_log = logging.getLogger(__name__)


def _reply(value, count=LONG_LIST):
    return {"jsonrpc": "2.0", "id": 7, "result": {"messages": [value] * count, "running": False, "todo": None}}


def _compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()


@pytest.mark.parametrize("value", [
    "plain", "café — 日本 🚀", "".join(map(chr, range(0x20))) + "\"\\/\x7f\u2028\u2029",
    True, False, None, 0, 1, 2**70, -(2**63) - 1, 1.0, -0.0, 1766664000.123456, 1e15, 1e16, 1e22, 1e-4,
    1e-5, 1.5e-7, -3e-9, 5e-324, math.inf, -math.inf,
    {"a": [1, True, {"b": [None, 1.5, {"c": "d"}]}], "e": {}, "f": []},
    (1, 2), {1: "int key", None: "null key", True: "bool key"}, {"cost": 0.00003},
    collections.OrderedDict(z=1, a=2), collections.namedtuple("Point", "x y")(1, 2),
], ids=repr)
def test_a_packed_reply_is_byte_for_byte_the_compact_json(value):
    frame = _reply({"content": value})
    assert pack_frame(frame, "test", _log) == _compact(frame)
    assert json.loads(pack_frame(frame, "test", _log)) == json.loads(serialize_frame(frame, "test", _log))


def _json_values(floats: st.SearchStrategy[float]) -> st.SearchStrategy[object]:
    text = st.text(st.characters(exclude_categories=["Cs"]), max_size=12)
    return st.recursive(
        st.none() | st.booleans() | st.integers() | floats | text,
        lambda children: st.lists(children, max_size=4) | st.dictionaries(text, children, max_size=4), max_leaves=12)


@settings(max_examples=100)
@given(rows=st.lists(_json_values(st.floats() | st.floats(-1e-3, 1e-3)), min_size=1, max_size=4))
def test_any_json_rows_are_packed_as_json_dumps_writes_them(rows):
    frame = _reply(None)
    frame["result"]["messages"] = rows * LONG_LIST
    assert pack_frame(frame, "test", _log) == _compact(frame)


@settings(max_examples=100)
@given(value=_json_values(st.just(0.0) | st.floats(min_value=1e-4) | st.floats(max_value=-1e-4)))
def test_the_fast_encoder_itself_writes_what_json_dumps_does(value):
    """No fallback here: only the small floats left out above are handed to ``json.dumps``."""
    assert transport_mod._json_encoder().to_json(value, warnings="error") == _compact(value)


def test_packed_floats_match_across_the_whole_range():
    rng = random.Random(9)
    frame = _reply(None)
    frame["result"]["messages"] = [rng.choice((1, -1)) * 10 ** rng.uniform(-320, 308) for _ in range(3000)]
    # Rows of ordinary magnitudes, so the fast encoder (not the json.dumps fallback) writes them.
    frame["result"]["entries"] = [rng.uniform(1e-4, 1) * 10 ** rng.randrange(0, 300) for _ in range(3000)]
    assert pack_frame(frame, "test", _log) == _compact(frame)


def test_slices_join_into_one_list():
    for count in (0, 1, LONG_LIST - 1, LONG_LIST, transport_mod._PACK_ROWS, transport_mod._PACK_ROWS * 2 + 1):
        frame = {"id": 1, "result": {"messages": [{"row_id": n} for n in range(count)], "empty": {}}}
        assert carries_long_list(frame) is (count >= LONG_LIST)
        assert pack_frame(frame, "test", _log) == _compact(frame)


def test_a_lone_surrogate_becomes_the_replacement_character():
    packed = json.loads(pack_frame(_reply("a\ud83db"), "test", _log))
    assert packed == _reply("a\ufffdb")


@pytest.mark.parametrize("value", [datetime.datetime(2026, 8, 22), {1, 2}, b"raw", object()], ids=lambda v: type(v).__name__)
def test_an_unserializable_row_is_still_the_error_frame(value):
    frame = _reply(value)
    error = json.loads(pack_frame(frame, "test", _log))
    assert error == json.loads(serialize_frame(frame, "test", _log))
    assert (error["id"], error["error"]["code"]) == (7, -32603)
    assert type(value).__name__ in error["error"]["message"]


@pytest.mark.asyncio
async def test_the_loop_runs_while_a_long_reply_is_packed_and_nothing_overtakes_it(monkeypatch):
    sent, started, ticked, progressed = [], threading.Event(), threading.Event(), []

    class FakeWS:
        async def send_text(self, line):
            assert isinstance(line, str)
            sent.append(json.loads(line)["id"])

    def held(*args):
        started.set()
        progressed.append(ticked.wait(5))
        return pack_frame(*args)

    monkeypatch.setattr(ws_mod, "pack_frame", held)
    transport = ws_mod.WSTransport(FakeWS(), asyncio.get_running_loop())
    long = asyncio.create_task(transport.write_async(_reply("row")))
    await async_wait_until(started.is_set)
    later = asyncio.create_task(transport.write_async({"id": "later"}))
    await asyncio.sleep(0)
    ticked.set()
    assert await long and await later
    assert progressed == [True]
    assert sent == [7, "later"]


@contextlib.asynccontextmanager
async def _listener(endpoint, *, compressed):
    app = FastAPI()
    app.add_api_websocket_route("/api/ws", endpoint)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    # ``auth_required`` is what turns permessage-deflate on for a loopback bind (a tunnel in front).
    _config, server = build_listener_server(app, "127.0.0.1", port, auth_required=compressed, lifespan="off")
    serving = asyncio.create_task(server.serve())
    try:
        await async_wait_until(lambda: server.started or serving.done())
        assert server.started
        yield f"ws://127.0.0.1:{port}/api/ws"
    finally:
        server.should_exit = True
        await serving


def _without_disconnected_flag(base):
    """*base* as uvicorn 0.50 to 0.52 shipped it: outside uvicorn's own code there is no ``disconnected``."""
    class NoDisconnectedFlag(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.__dict__.pop("disconnected", None)

        async def send(self, message):
            self.disconnected = self.transport.is_closing()
            try:
                await super().send(message)
            finally:
                del self.disconnected

    return NoDisconnectedFlag


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", [True, False], ids=["current-uvicorn", "no-disconnected-flag"])
@pytest.mark.parametrize("compressed", [False, True])
async def test_a_real_client_gets_ordinary_text_frames_in_order(compressed, flag, monkeypatch):
    if not flag:
        monkeypatch.setattr(uvicorn_auto, "AutoWebSocketsProtocol",
                            _without_disconnected_flag(uvicorn_auto.AutoWebSocketsProtocol))
    long = _reply({"content": "café 🚀 " * 200}, 600)

    async def endpoint(ws: WebSocket):
        await ws.accept()
        transport = ws_mod.WSTransport(ws, asyncio.get_running_loop())
        await asyncio.gather(*(transport.write_async(frame) for frame in (
            {"id": "before"}, long, {"id": "after"}, long, {"id": "last"})))
        await ws.receive_text()

    async with _listener(endpoint, compressed=compressed) as url:
        async with connect(url, proxy=None, max_size=None) as client:
            assert bool(client.protocol.extensions) is compressed
            received = [await asyncio.wait_for(client.recv(), 20) for _ in range(5)]
            await client.send("done")
    assert all(isinstance(message, str) for message in received)
    assert [json.loads(message) for message in received] == [{"id": "before"}, long, {"id": "after"}, long, {"id": "last"}]
