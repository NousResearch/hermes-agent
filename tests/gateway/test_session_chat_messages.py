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

    def refuse(self, refusal):
        status, message = refusal
        payload = json.dumps({"error": {"message": message, "type": "invalid_request_error"}}).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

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
        if isinstance(step, str) and step in self.server.gates:
            self.server.held.set()
            self.server.gates[step].wait(60)
        if isinstance(step, str) and step in self.server.fail:
            return self.refuse(self.server.fail.pop(step))
        tool, arguments = ("message_agent", step) if isinstance(step, dict) and "tool" not in step else (
            (step["tool"], step["args"]) if isinstance(step, dict) else ("", {}))
        message = {"role": "assistant", "content": step} if isinstance(step, str) else {
            "role": "assistant", "content": None, "tool_calls": [{"id": f"c{len(messages)}", "index": 0, "type": "function",
            "function": {"name": tool, "arguments": json.dumps(arguments)}}]}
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
        self.model.gates = {}  # step -> the event its request waits for before it answers with the step's name
        self.model.fail = {}  # step -> the (status, message) its first request is refused with
        threading.Thread(target=self.model.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.model.server_port}/v1"
        (self.home / "config.yaml").write_text(json.dumps({
            "gateway": {"multiplex_profiles": False, "chat_messages": True},
            "model": {"provider": "custom", "default": "m", "base_url": self.url},
            "delegation": {"gateway_mode": "background"}, "agent": {"api_max_retries": 1},
            "auxiliary": {"title_generation": {"enabled": False}}, "platform_toolsets": {"cli": []}}), encoding="utf-8")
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

    async def open(self, ws, name, *toolsets):
        made = await rpc(ws, "session.create", request_id=name, source="tui", cwd=str(self.home), model="m",
                         provider="custom", toolsets=list(toolsets))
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

    async def hold(self, ws, name, *after):
        """Start a turn in *name* that stays in its first model call until ``model.release``."""
        self.model.held.clear()
        self.model.release.clear()
        await self.say(ws, name, "HOLD", *after, settle=False)
        await asyncio.to_thread(self.model.held.wait, 30)

    def set_model(self, **settings):
        config = self.home / "config.yaml"
        saved = json.loads(config.read_text(encoding="utf-8-sig"))
        saved["model"].update(settings)
        config.write_text(json.dumps(saved), encoding="utf-8")

    def seed(self, name, *messages):
        """Add rows to a chat while no gateway runs."""
        from persistence_assembly import open_persistence, profile_scope
        from tests.fixtures.storage_seed import seed_messages
        store = open_persistence(profile_scope(home=self.home))
        try:
            seed_messages(store, self.ids[name], *messages)
        finally:
            store.close()

    def waiting(self):
        return [json.loads(p.read_text(encoding="utf-8-sig")) for p in (self.home / "runtime").glob("chat_messages/*/*.json")]

    def seed_compressed(self, name):
        """A CLI chat the gateway never had, compressed once, whose tool list holds ``message_agent``."""
        from persistence.conversation.lineage import CompressionChild
        from persistence.conversation.messages import NewMessage
        from persistence_assembly import open_persistence, profile_scope
        from tests.fixtures.storage_seed import seed_messages, seed_session
        from tools.message_agent_tool import chat_message_tool_schema
        store = open_persistence(profile_scope(home=self.home))
        try:
            seed_session(store, "old-root", "cli", model="m")
            seed_messages(store, "old-root", {"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"})
            store.lineage.publish_compression_child(
                "old-root", CompressionChild("old-tip", "cli", model="m"),
                [NewMessage.from_live({"role": "user", "content": "Summary: they said hello.", "_compressed_summary": True})],
                require_compression_lease=False)
            store.sessions.set_title("old-tip", name)
            store.sessions.update_tool_pin("old-tip", {"tools": [chat_message_tool_schema()]})
        finally:
            store.close()
        self.ids[name] = "old-tip"

    async def quiet(self):
        """No chat has a turn queued or running, and no message waits to start one."""
        def idle():
            busy = self.sql("SELECT 1 FROM session_admissions WHERE status != 'terminal'")
            return not busy and not any(r["status"] != "queued" or r["wake"] for r in self.waiting())
        await async_wait_until(idle, timeout=60, interval=.1, what="both chats to be idle")

    def close(self):
        for gate in (self.model.release, *self.model.gates.values()):
            gate.set()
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
            await chats.hold(ws, "Release", "done")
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
            # Read mid-turn, before a prompt, or as the start of a turn: the same title is stored.
            titles = [json.loads(metadata)["display_text"] for (metadata,) in chats.sql(
                "SELECT display_metadata FROM messages WHERE session_id=? AND content LIKE '[AGENT MESSAGE%'", chats.ids["Release"])]
            assert titles == ['Message from chat "Alpha"'] * 3
    with chats.gateway() as (_owner, desc):
        asyncio.run(run(desc))


def test_asking_watching_and_a_bounce_all_end(chats):
    async def run(desc):
        async with websocket(chats.home, desc) as ws:
            await chats.open(ws, "Alpha")
            await chats.open(ws, "Release")
            await chats.say(ws, "Alpha", {"chat": "Release", "message": 'port? PLAY:["8443"]', "wait_seconds": 30}, "ok")
            answer = chats.receipts("Alpha")[-1]
            assert answer["status"] == "answer" and "8443" in answer["answer"]

            # The asked chat asks back: refused, and its reply is still the answer, so neither waits on the other.
            back = json.dumps([{"chat": "Alpha", "message": "yours first", "wait_seconds": 30}, "9000"])
            await chats.say(ws, "Alpha", {"chat": "Release", "message": "mine? PLAY:" + back, "wait_seconds": 30}, "ok")
            assert "9000" in chats.receipts("Alpha")[-1]["answer"]
            assert "wait forever" in chats.receipts("Release")[-1]["error"]

            await chats.hold(ws, "Release", "done")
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


def test_each_question_to_a_busy_chat_gets_a_turn_and_an_answer_of_its_own(chats):
    async def run(desc):
        async with websocket(chats.home, desc) as ws:
            for name in ("Alpha", "Beta", "Release"):
                await chats.open(ws, name)
            await chats.hold(ws, "Release", "47 passed")
            await chats.say(ws, "Alpha", {"chat": "Release", "message": 'port? PLAY:["8443"]', "wait_seconds": 60}, "ok", settle=False)
            await async_wait_until(lambda: list((chats.home / "runtime").glob("chat_messages/*/*.json")), timeout=30,
                                   interval=.1, what="the first question to be filed")
            await chats.say(ws, "Beta", {"chat": "Release", "message": 'host? PLAY:["example"]', "wait_seconds": 60}, "ok", settle=False)
            await async_wait_until(lambda: len(list((chats.home / "runtime").glob("chat_messages/*/*.json"))) == 2, timeout=30,
                                   interval=.1, what="both questions to be filed")
            chats.model.release.set()
            await chats.quiet()
            rows = chats.rows("Release")[2:]
            # The user's own turn keeps its own reply; then one question per turn.
            assert [(role, content) for role, content, _kind in rows if role == "assistant" and content] == [
                ("assistant", "47 passed"), ("assistant", "8443"), ("assistant", "example")]
            assert _labelled(rows, "port?") == [len(rows) - 4] and _labelled(rows, "host?") == [len(rows) - 2]
            for name, mine, other in (("Alpha", "8443", "example"), ("Beta", "example", "8443")):
                answer = chats.receipts(name)[-1]
                assert answer["status"] == "answer" and mine in answer["answer"]
                assert other not in answer["answer"] and "47 passed" not in answer["answer"]
    with chats.gateway() as (_owner, desc):
        asyncio.run(run(desc))


def test_a_late_answer_names_its_own_question_and_never_answers_the_next(chats):
    async def run(desc):
        async with websocket(chats.home, desc) as ws:
            await chats.open(ws, "Alpha")
            await chats.open(ws, "Release")
            await chats.hold(ws, "Release", "47 passed")
            await chats.say(ws, "Alpha", {"chat": "Release", "message": 'Which file? PLAY:["config.yaml"]', "wait_seconds": 1},
                            {"chat": "Release", "message": 'Which port? PLAY:["8443"]', "wait_seconds": 60}, "ok", settle=False)
            await async_wait_until(lambda: chats.receipts("Alpha"), timeout=30, interval=.1, what="the first bound to pass")
            await async_wait_until(lambda: len(list((chats.home / "runtime").glob("chat_messages/*/*.json"))) == 2, timeout=30,
                                   interval=.1, what="the second question to be filed")
            chats.model.release.set()
            await chats.quiet()
            second = chats.receipts("Alpha")[1]
            assert second["status"] == "answer" and "8443" in second["answer"] and "config.yaml" not in second["answer"]
            rows = chats.rows("Alpha")
            [at] = _labelled(rows, "config.yaml")
            assert "Which file?" in rows[at][1]
            late = chats.receipts("Alpha")[0]
            assert late["status"] == "no_answer_yet" and "busy" in late["detail"] and "answers this next" in late["detail"]
    with chats.gateway() as (_owner, desc):
        asyncio.run(run(desc))


@pytest.mark.parametrize("work", [
    {"tool": "delegate_task", "args": {"tasks": [{"goal": 'Study it. PLAY:["HOLD", "studied"]'}]}},
    {"tool": "terminal", "args": {"command": "while [ ! -e go ]; do sleep 0.2; done", "background": True, "notify": True}},
], ids=["subagent", "background command"])
def test_a_chat_is_not_done_while_its_background_work_will_wake_it(chats, work):
    async def run(desc):
        async with websocket(chats.home, desc) as ws:
            await chats.open(ws, "Alpha")
            await chats.open(ws, "Release", "terminal", "delegation")
            await chats.say(ws, "Release", work, "I started.")
            await chats.say(ws, "Alpha", {"chat": "Release", "notify_when_done": True}, "ok", settle=False)
            await async_wait_until(lambda: chats.receipts("Alpha"), timeout=30, interval=.1, what="the watch to be answered")
            assert chats.receipts("Alpha")[-1]["status"] == "watching"
            await chats.say(ws, "Release", "hello", settle=False)  # a turn in between is not the end of that work
            await async_wait_until(lambda: chats.rows("Release")[-1][:2] == ("assistant", "ACK"), timeout=30, interval=.1,
                                   what="the turn in between")
            assert not _labelled(chats.rows("Alpha"), "is idle now")
            seen = len(chats.rows("Release"))
            chats.model.release.set()
            (chats.home / "go").touch()
            await async_wait_until(lambda: _labelled(chats.rows("Alpha"), "is idle now"), timeout=60, interval=.1,
                                   what="the one notice")
            assert len(chats.rows("Release")) > seen  # the result's own turn came first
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
