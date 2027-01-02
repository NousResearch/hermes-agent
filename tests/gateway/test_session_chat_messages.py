"""Two real chats on a real gateway message each other: running, idle, woken, asked, watched, and across a kill."""
import asyncio
import json
import sqlite3
import threading
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tests.gateway.fixtures.local_recovery_probe import child_env, daemon, rpc, websocket
from tests.waiting import async_wait_until

pytestmark = pytest.mark.platforms("linux")


class Model(BaseHTTPRequestHandler):
    """Plays the JSON steps of the newest ``PLAY:`` prompt, one per request; answers anything else ``ACK``."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        messages = body.get("messages") or []
        done = max((i for i, m in enumerate(messages) if m["role"] == "assistant" and not m.get("tool_calls")), default=-1)
        start = max((i for i, m in enumerate(messages) if m["role"] == "user" and "PLAY:" in str(m["content"])), default=-1)
        step = "ACK"
        if start > done:
            steps, _end = json.JSONDecoder().raw_decode(messages[start]["content"].split("PLAY:", 1)[1])
            played = sum(m["role"] == "assistant" for m in messages[start:])
            step = steps[played] if played < len(steps) else "ACK"
        if step == "HOLD":
            self.server.held.set()
            self.server.release.wait(60)
            step = {"chat": "nobody", "message": "a tool call, so the turn has one more step"}
        message = {"role": "assistant", "content": step} if isinstance(step, str) else {
            "role": "assistant", "content": None, "tool_calls": [{"id": f"c{len(messages)}", "index": 0, "type": "function",
            "function": {"name": "message_agent", "arguments": json.dumps(step)}}]}
        end = "stop" if isinstance(step, str) else "tool_calls"
        usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        if body.get("stream"):
            frame = {"id": "m", "choices": [{"index": 0, "delta": message, "finish_reason": end}], "usage": usage}
            payload, kind = f"data: {json.dumps(frame)}\n\ndata: [DONE]\n\n".encode(), "text/event-stream"
        else:
            payload = json.dumps({"id": "m", "choices": [{"index": 0, "message": message, "finish_reason": end}], "usage": usage}).encode()
            kind = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class Chats:
    def __init__(self, tmp_path):
        self.root, self.home = Path(__file__).resolve().parents[2], tmp_path / "state"
        user = tmp_path / "user"
        self.home.mkdir(mode=0o700)
        user.mkdir()
        self.model = ThreadingHTTPServer(("127.0.0.1", 0), Model)
        self.model.held, self.model.release = threading.Event(), threading.Event()
        threading.Thread(target=self.model.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.model.server_port}/v1"
        (self.home / "config.yaml").write_text(json.dumps({
            "gateway": {"multiplex_profiles": False, "chat_messages": True},
            "model": {"provider": "custom", "default": "m", "base_url": self.url},
            "auxiliary": {"title_generation": {"enabled": False}}, "platform_toolsets": {"cli": []}}))
        self.env = child_env()
        self.env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(self.home), PYTHONPATH=str(self.root),
                        OPENAI_API_KEY="loopback-only", OPENAI_BASE_URL=self.url)
        self.ids, self.sent = {}, 0

    def gateway(self):
        return daemon(self.root, self.home, self.env, barrier=False)

    def sql(self, query, *args):
        with closing(sqlite3.connect(self.home / "state.db", timeout=10)) as db, db:
            return db.execute(query, args).fetchall()

    def rows(self, name):
        return [(role, content or "", kind) for role, content, kind in self.sql(
            "SELECT role, content, display_kind FROM messages WHERE session_id=? ORDER BY id", self.ids[name])]

    def receipts(self, name):
        return [json.loads(content) for role, content, _kind in self.rows(name) if role == "tool"]

    async def open(self, ws, name):
        made = await rpc(ws, "session.create", request_id=name, source="tui", cwd=str(self.home), model="m",
                         provider="custom", toolsets=[])
        self.ids[name] = made["result"]["session_id"]
        await self.say(ws, name, "hello")
        self.sql("UPDATE sessions SET title=? WHERE id=?", name, self.ids[name])

    async def say(self, ws, name, *steps, settle=True):
        text = "PLAY:" + json.dumps(steps) if steps != ("hello",) else "hello"
        self.sent += 1
        sent = await rpc(ws, "prompt.submit", session_id=self.ids[name], input_id=f"p{self.sent}", text=text)
        assert "result" in sent, sent
        if settle:
            await self.quiet()

    async def quiet(self):
        """No chat has a turn queued or running, and no message waits to start one."""
        def idle():
            busy = self.sql("SELECT 1 FROM session_admissions WHERE status != 'terminal'")
            return not busy and not any(json.loads(p.read_text())["status"] != "queued" or json.loads(p.read_text())["wake"]
                                        for p in (self.home / "runtime").glob("chat_messages/*/*.json"))
        await async_wait_until(idle, timeout=60, interval=.1, what="both chats to be idle")

    def close(self):
        self.model.release.set()
        self.model.shutdown()
        self.model.server_close()


@pytest.fixture
def chats(tmp_path):
    made = Chats(tmp_path)
    yield made
    made.close()


def _labelled(rows, body):
    """Positions of the rows that show *body* as another chat's words, never as the user's."""
    found = [i for i, (_role, content, _kind) in enumerate(rows) if content.startswith("[AGENT MESSAGE from chat") and body in content]
    assert all(rows[i][2] == "internal_notification" for i in found)
    return found


def test_a_message_reaches_a_running_chat_mid_turn_and_an_idle_one_as_asked(chats):
    async def run(desc):
        async with websocket(chats.home, desc) as ws:
            await chats.open(ws, "Alpha")
            await chats.open(ws, "Release")
            await chats.say(ws, "Release", "HOLD", "done", settle=False)
            await asyncio.to_thread(chats.model.held.wait, 30)
            await chats.say(ws, "Alpha", {"chat": "release", "message": "api is v2"}, "told", settle=False)
            await async_wait_until(lambda: chats.receipts("Alpha"), timeout=30, interval=.1, what="the sender's receipt")
            chats.model.release.set()
            await chats.quiet()
            assert chats.receipts("Alpha")[-1]["status"] == "queued"  # still in its model call: not claimed as read
            running = chats.rows("Release")
            assert [role for role, _content, _kind in running[-4:]] == ["assistant", "tool", "user", "assistant"]
            assert _labelled(running, "api is v2") == [len(running) - 2]

            await chats.say(ws, "Alpha", {"chat": "Release", "message": "no hurry"}, "ok")
            assert chats.receipts("Alpha")[-1]["status"] == "queued"
            assert chats.rows("Release") == running  # nothing started in the idle chat

            await chats.say(ws, "Alpha", {"chat": "Release", "message": "act now", "wake": True}, "ok")
            assert chats.receipts("Alpha")[-1]["status"] == "woke"
            woken = chats.rows("Release")[len(running):]
            assert len(_labelled(woken, "no hurry")) == len(_labelled(woken, "act now")) == 1
            assert woken[-1][:2] == ("assistant", "ACK")
    with chats.gateway() as (_owner, desc):
        asyncio.run(run(desc))


def test_asking_watching_and_a_bounce_all_end(chats):
    async def run(desc):
        async with websocket(chats.home, desc) as ws:
            await chats.open(ws, "Alpha")
            await chats.open(ws, "Release")
            await chats.say(ws, "Alpha", {"chat": "Release", "message": 'port? PLAY:["8443"]', "wait_seconds": 30}, "ok")
            answer = chats.receipts("Alpha")[-1]
            assert answer["status"] == "answer" and answer["answer"].endswith("8443")

            # The asked chat asks back: that is its answer, so neither waits on the other.
            back = json.dumps([{"chat": "Alpha", "message": "yours first", "wait_seconds": 30}, "ok"])
            await chats.say(ws, "Alpha", {"chat": "Release", "message": "mine? PLAY:" + back, "wait_seconds": 30}, "ok")
            assert chats.receipts("Alpha")[-1]["answer"].endswith("yours first")
            assert chats.receipts("Release")[-1]["status"] == "answered"

            await chats.say(ws, "Release", "HOLD", "done", settle=False)
            await asyncio.to_thread(chats.model.held.wait, 30)
            await chats.say(ws, "Alpha", {"chat": "Release", "notify_when_done": True}, "ok", settle=False)
            await async_wait_until(lambda: chats.receipts("Alpha")[-1]["status"] == "watching", timeout=30, interval=.1,
                                   what="the watch to be placed")
            chats.model.release.set()
            await async_wait_until(lambda: _labelled(chats.rows("Alpha"), "is idle now"), timeout=30, interval=.1,
                                   what="the one notice")
            await chats.say(ws, "Release", "hello")
            assert len(_labelled(chats.rows("Alpha"), "is idle now")) == 1

            def bounce(n):
                other = ["Release", "Alpha"][n % 2]
                more = f" PLAY:{json.dumps(bounce(n + 1))}" if n < 7 else ""
                return [{"chat": other, "message": f"bounce {n}{more}", "wake": True}, "ok"]
            await chats.say(ws, "Alpha", *bounce(0))
            refused = [r for name in chats.ids for r in chats.receipts(name) if "max_hops" in r.get("error", "")]
            assert len(refused) == 1
    with chats.gateway() as (_owner, desc):
        asyncio.run(run(desc))


def test_a_queued_message_survives_a_killed_gateway_and_a_group_member_is_out_of_reach(chats):
    async def before(desc):
        async with websocket(chats.home, desc) as ws:
            for name in ("Alpha", "Release", "Release notes", "Member"):
                await chats.open(ws, name)
            await chats.say(ws, "Alpha", {"chat": "Relea", "message": "x"}, {"chat": "Release", "message": "kept"}, "ok")
            unsure, queued = chats.receipts("Alpha")
            assert {c["title"] for c in unsure["chats"]} == {"Release", "Release notes"} and "error" in unsure
            assert queued["status"] == "queued"
            chats.sql("UPDATE sessions SET title='Group: team - main', hidden=1 WHERE id=?", chats.ids["Member"])
            for sender, to in (("Alpha", "Member"), ("Member", "Alpha")):
                refused = await rpc(ws, "chat_message.send", id="abc", sender=chats.ids[sender], to=chats.ids[to],
                                    kind="message", body="private", wake=True, hops=1, wait_seconds=0)
                assert refused["error"]["data"]["reason"] == "permission_denied"

    async def after(desc):
        async with websocket(chats.home, desc) as ws:
            await rpc(ws, "session.resume", session_id=chats.ids["Release"])
            await chats.say(ws, "Release", "hello")
            rows = chats.rows("Release")
            assert _labelled(rows, "kept") == [len(rows) - 3]  # before the user's prompt and its reply, once
    with chats.gateway() as (_owner, desc):
        asyncio.run(before(desc))
    with chats.gateway() as (_owner, desc):
        asyncio.run(after(desc))
