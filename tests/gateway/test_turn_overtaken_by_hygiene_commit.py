"""Session hygiene that outlives its turn-hold budget commits while the turn it released is running.

The turn holds the history from before that commit. It must go on with the shortened chat; refused as outdated on every
pass, it grew until the provider's "prompt is too long" and ended ``compression_exhausted``, and the gateway reset a chat
that was already short. Real GatewayRunner, DiscordAdapter, SessionAuthority, store and AIAgent; the model is a loopback
server with a fixed window.
"""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise

import pytest

from agent import conversation_loop
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from hermes_constants import get_hermes_home
from persistence_assembly import close_stores_under
from plugins.platforms.discord.adapter import DiscordAdapter
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_messages
from tests.waiting import async_wait_until, wait_until

WINDOW = 100_000


class _Model(BaseHTTPRequestHandler):
    """Answers a summary once the turn's first request arrived, and that request once the summary is saved."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        body, model = json.loads(self.rfile.read(int(self.headers["Content-Length"]))), self.server
        if body["model"] == "summary-model":
            (model.turn_deferred if model.outgrows_window else model.turn_started).wait(30)
            return self._answer(body, {"role": "assistant", "content": "SAVED SUMMARY"}, 10)
        tokens = len(json.dumps([body["messages"], body.get("tools")])) // 4
        if model.outgrows_window and tokens > WINDOW:  # refused: not one of the turn's answered requests
            return self._send(400, {"error": {"message": f"prompt is too long: {tokens} tokens > {WINDOW} maximum"}})
        model.requests.append(json.dumps(body["messages"]))
        if len(model.requests) == 1:
            model.turn_started.set()
        if len(model.requests) == 1 and not model.outgrows_window:
            wait_until(model.summary_saved, timeout=30)
        elif model.refuses_all or tokens > WINDOW:
            return self._send(400, {"error": {"message": f"prompt is too long: {tokens} tokens > {WINDOW} maximum"}})
        if model.files:
            call = {"id": f"call_{len(model.files)}", "type": "function", "function": {
                "name": "read_file", "arguments": json.dumps({"path": model.files.pop()})}}
            return self._answer(body, {"role": "assistant", "content": None, "tool_calls": [call]}, tokens, "tool_calls")
        self._answer(body, {"role": "assistant", "content": "ALL READ"}, tokens)

    def _answer(self, body, message, tokens, finish="stop"):
        usage = {"prompt_tokens": tokens, "completion_tokens": 5, "total_tokens": tokens + 5}
        reply = {"id": "r", "model": body["model"], "usage": usage}
        if not body.get("stream"):
            return self._send(200, reply | {"choices": [{"index": 0, "message": message, "finish_reason": finish}]})
        for i, call in enumerate(message.get("tool_calls") or ()):
            call["index"] = i
        self._send(200, reply | {"choices": [{"index": 0, "delta": message, "finish_reason": finish}]}, stream=True)

    def _send(self, status, payload, stream=False):
        data = json.dumps(payload)
        raw = (f"data: {data}\n\ndata: [DONE]\n\n" if stream else data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def _tool_calls(messages):
    """The ids of the tool calls in ``messages``, each answered by the very next message."""
    calls = [(call["id"], answer.get("tool_call_id")) for message, answer in pairwise(messages)
             for call in message.get("tool_calls") or ()]
    assert all(call == answer for call, answer in calls), calls
    return [call for call, _ in calls]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["fits-once-shortened", "never-fits", "outgrows-the-window-before-the-summary"])
async def test_a_turn_released_by_hygiene_goes_on_with_the_chat_it_shortened(tmp_path, monkeypatch, case):
    refuses_all = case == "never-fits"
    model = ThreadingHTTPServer(("127.0.0.1", 0), _Model)
    model.requests, model.files, model.refuses_all = [], [], refuses_all
    model.turn_started, model.turn_deferred = threading.Event(), threading.Event()
    model.outgrows_window = case == "outgrows-the-window-before-the-summary"
    defer = conversation_loop._compression_deferred_result

    def deferred(*args, **kwargs):
        model.turn_deferred.set()  # only now does the summary arrive: the turn has to wait for it
        return defer(*args, **kwargs)

    monkeypatch.setattr(conversation_loop, "_compression_deferred_result", deferred)
    for i in range(6):  # together with the old history more than the window, with the shortened one far less
        (tmp_path / f"notes{i}.txt").write_text("\n".join(f"note {i}-{n} " + "word " * 12 for n in range(300)), encoding="utf-8")
        model.files.append(str(tmp_path / f"notes{i}.txt"))
    threading.Thread(target=model.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{model.server_port}/v1"
    (get_hermes_home() / "config.yaml").write_text(json.dumps({
        "model": {"provider": "custom", "default": "main-model", "base_url": url, "context_length": WINDOW},
        "compression": {"hygiene_max_turn_hold_seconds": 0.2},
        "memory": {"memory_enabled": False, "user_profile_enabled": False},
        "auxiliary": {"title_generation": {"enabled": False}, "compression": {
            "provider": "custom", "model": "summary-model", "base_url": url, "context_length": 2 * WINDOW}},
        "platform_toolsets": {"discord": ["file"]}}))
    monkeypatch.setenv("OPENAI_API_KEY", "loopback-only")
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "42")
    runner, sent = GatewayRunner(GatewayConfig()), []
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fixture-token", typing_indicator=False))

    async def send(chat_id, content, reply_to=None, metadata=None):
        sent.append(content)
        return SendResult(success=True, message_id=f"m{len(sent)}")

    async def edit(chat_id, message_id, content, **kwargs):
        return SendResult(success=True, message_id=message_id)

    monkeypatch.setattr(adapter, "send", send)
    monkeypatch.setattr(adapter, "edit_message", edit)
    runner.adapters = {Platform.DISCORD: adapter}
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="fixture")
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id="42", chat_type="dm", user_id="42")
    entry = await asyncio.to_thread(runner.session_store.get_or_create_session, source)
    sid, store = entry.session_id, runner.persistence
    model.summary_saved = lambda: any(row.compressed_summary for row in store.messages.read_transcript(sid))
    seed_messages(store, sid, *({"role": role, "content": f"{role} {i} " + "word " * 380}
                                for i in range(75) for role in ("user", "assistant")))
    await asyncio.to_thread(runner.session_store.update_session, entry.session_key,
                            last_prompt_tokens=int(WINDOW * 0.87))  # over hygiene's 85% threshold
    try:
        await adapter.handle_message(MessageEvent(text="Read my notes.", source=source, message_id="in-1"))
        await async_wait_until(lambda: any(end in text for text in sent for end in ("ALL READ", "grown too long", "already running")), timeout=60)
        current = runner.session_store.lookup_by_session_key(entry.session_key).session_id
    finally:
        model.turn_started.set()
        model.turn_deferred.set()
        from gateway.session_runtime_workers import mutation_tasks
        await async_wait_until(lambda: not runner._is_session_running(entry.session_key), timeout=30)
        await asyncio.gather(*mutation_tasks(authority), return_exceptions=True)
        rows = transcript_rows(store, sid)
        model.shutdown()
        model.server_close()
        close_stores_under(authority.persistence.scope.profile_dir)

    if refuses_all:  # a chat no shortening can make fit is kept, and its user is told how to go on
        assert current == sid and not any("auto-reset" in text for text in sent)
        return
    assert current == sid and sent[-1].startswith("ALL READ"), sent
    shortened = ["SAVED SUMMARY" in text for text in model.requests]
    assert shortened == sorted(shortened) and not shortened[0] and shortened[-1]
    assert model.outgrows_window or all(shortened[1:])
    # The turn is stored once, after the one summary, and each request still answers every tool call in order.
    start = next(i for i, row in enumerate(rows) if row["content"] == "Read my notes.")
    assert [row["role"] for row in rows[start:]] == ["user", *["assistant", "tool"] * 6, "assistant"]
    [summary] = [i for i, row in enumerate(rows) if row.get("_compressed_summary")]
    assert summary < start and rows[-1]["content"] == "ALL READ"
    assert _tool_calls(rows[start:]) == [f"call_{n}" for n in range(6, 0, -1)]
    for n, request in enumerate(model.requests):
        assert _tool_calls(json.loads(request)) == [f"call_{i}" for i in range(6, 6 - n, -1)]
        assert request.count("Read my notes.") == 1
