"""On a real gateway: a message stays in the mailbox until the chat it is for has it, whatever happened to its turn."""
import asyncio
import json
import os
import subprocess
import sys
import threading

import pytest

from tests.gateway.fixtures.local_recovery_probe import rpc, websocket
from tests.gateway import test_session_chat_messages as live
from tests.waiting import async_wait_until

pytestmark = pytest.mark.platforms("linux")
chats, _labelled = live.chats, live._labelled  # the same real gateway and scripted model


def test_a_chat_compressed_before_the_gateway_knew_it_sends_and_receives(chats):
    """Every place names it by the id adoption gives it: its mailbox, its wait, the receipt and "not this chat"."""
    async def run(desc):
        async with websocket(chats.home, desc) as ws:
            await chats.open(ws, "Alpha")
            for note in ("first", "second"):
                await chats.say(ws, "Alpha", {"chat": "Old plan", "message": note}, "ok")
            assert chats.receipts("Alpha")[-1]["status"] == "queued" and chats.receipts("Alpha")[-1]["chat_id"] == "old-tip"
            await rpc(ws, "session.resume", session_id="old-tip")
            await chats.say(ws, "Old plan", {"chat": "Alpha", "message": 'port? PLAY:["8443"]', "wait_seconds": 20},
                            {"chat": "Old plan", "message": "myself"}, "ok")
            rows = chats.rows("Old plan")
            assert len(_labelled(rows, "first")) == len(_labelled(rows, "second")) == 1
            answered, own = chats.receipts("Old plan")
            assert answered["status"] == "answer" and "8443" in answered["answer"]
            assert "No other chat" in own["error"]
            assert chats.waiting() == []
            waits = json.loads((chats.home / "runtime/chat_messages/waits.json").read_text(encoding="utf-8-sig"))
            assert waits == {}
    chats.seed_compressed("Old plan")
    with chats.gateway() as (_owner, desc):
        asyncio.run(run(desc))


@pytest.mark.parametrize("refusal", [(400, "This model's maximum context length is 10 tokens. Your messages resulted in 99 tokens."),
                                     (500, "the provider is down")], ids=["too long", "provider error"])
def test_a_woken_turn_that_fails_leaves_the_message_with_the_chat_once(chats, refusal):
    async def run(desc):
        async with websocket(chats.home, desc) as ws:
            await chats.open(ws, "Alpha")
            await chats.open(ws, "Release")
            chats.model.fail["BREAK"] = refusal
            await chats.say(ws, "Alpha", {"chat": "Release", "message": 'deploy it PLAY:["BREAK"]', "wake": True}, "ok")
            assert chats.receipts("Alpha")[-1]["status"] == "woke" and not chats.model.fail
            await chats.say(ws, "Release", "hello")
            active = [(content,) for (content,) in chats.sql(
                "SELECT content FROM messages WHERE session_id=(SELECT id FROM sessions WHERE chat_id=? ORDER BY started_at DESC LIMIT 1) "
                "AND active=1 AND content LIKE '[AGENT MESSAGE%deploy it%'", chats.ids["Release"])]
            assert len(active) == 1 and chats.waiting() == []
    with chats.gateway() as (_owner, desc):
        asyncio.run(run(desc))


def test_a_woken_turn_cancelled_in_the_queue_gives_the_message_to_the_next_turn(chats):
    queued = "SELECT admission_id FROM session_admissions WHERE target_session_id=? AND status='queued'"

    async def two_wakes(ws, n):
        """Two messages that wake the chat once its turn is over: the admission of the second, which waits behind the
        turn of the first, or None when that turn started late enough to read both."""
        busy, first = (chats.model.gates.setdefault(f"{step}{n}", threading.Event()) for step in ("BUSY", "FIRST"))
        chats.model.held.clear()
        await chats.say(ws, "Release", f"BUSY{n}", settle=False)
        await asyncio.to_thread(chats.model.held.wait, 30)
        seen = len(chats.receipts("Alpha"))
        await chats.say(ws, "Alpha", {"chat": "Release", "message": f'one PLAY:["FIRST{n}"]', "wake": True},
                        {"chat": "Release", "message": f"two{n}", "wake": True}, "ok", settle=False)
        await async_wait_until(lambda: len(chats.receipts("Alpha")) == seen + 2, timeout=30, interval=.1, what="both receipts")
        chats.model.held.clear()
        busy.set()
        await asyncio.to_thread(chats.model.held.wait, 30)
        waiting = chats.sql(queued, chats.ids["Release"])
        if not waiting:
            first.set()
            await chats.quiet()
        return waiting[0][0] if waiting else None, first

    async def run(desc):
        async with websocket(chats.home, desc) as ws:
            await chats.open(ws, "Alpha")
            await chats.open(ws, "Release")
            for n in range(6):
                admission, first = await two_wakes(ws, n)
                if admission:
                    break
            cancelled = await rpc(ws, "prompt.cancel", session_id=chats.ids["Release"], admission_id=admission)
            assert cancelled["result"]["outcome"] == "cancelled"
            first.set()
            await chats.quiet()
            assert not _labelled(chats.rows("Release"), f"two{n}")
            assert [(r["body"], r["status"], r["wake"]) for r in chats.waiting()] == [(f"two{n}", "queued", False)]
            await chats.say(ws, "Release", "hello")
            assert len(_labelled(chats.rows("Release"), f"two{n}")) == 1 and chats.waiting() == []
    with chats.gateway() as (_owner, desc):
        asyncio.run(run(desc))


def test_a_woken_turn_refused_before_any_request_gives_the_message_to_the_next_turn(chats):
    """A chat too long for its model: the turn ends without its input in the history."""
    long = "error 42 at line 7; " * 25_000

    async def refused(desc):
        async with websocket(chats.home, desc) as ws:
            await rpc(ws, "session.resume", session_id=chats.ids["Alpha"])
            await chats.say(ws, "Alpha", {"chat": "Release", "message": "deploy it", "wake": True}, "ok")
            assert [(r["body"], r["status"], r["wake"]) for r in chats.waiting()] == [("deploy it", "queued", False)]

    async def setup(desc):
        async with websocket(chats.home, desc) as ws:
            await chats.open(ws, "Alpha")
            await chats.open(ws, "Release")

    async def bigger_model(desc):
        async with websocket(chats.home, desc) as ws:
            await rpc(ws, "session.resume", session_id=chats.ids["Release"])
            await chats.say(ws, "Release", "hello")
            active = chats.sql("SELECT 1 FROM messages WHERE active=1 AND content LIKE '[AGENT MESSAGE%deploy it%'")
            assert len(active) == 1 and chats.waiting() == []
    chats.set_model(context_length=64_000)
    with chats.gateway() as (_owner, desc):
        asyncio.run(setup(desc))
    chats.seed("Release", {"role": "user", "content": long}, {"role": "assistant", "content": "I read it."})
    with chats.gateway() as (_owner, desc):
        asyncio.run(refused(desc))
    chats.set_model(context_length=1_000_000)
    with chats.gateway() as (_owner, desc):
        asyncio.run(bigger_model(desc))


@pytest.mark.parametrize("on", [False, True])
def test_the_handler_is_loaded_with_the_others_off_the_loop_and_only_when_the_key_is_on(tmp_path, on):
    (tmp_path / "config.yaml").write_text(json.dumps({"gateway": {"chat_messages": on}}), encoding="utf-8")
    code = (
        "import sys; from gateway import session_controls as sc; sc.preload_handler_modules(); before = set(sys.modules)\n"
        "handlers = sc.AuthorityConnection.__new__(sc.AuthorityConnection).handlers()\n"
        "assert 'chat_message.send' in handlers and set(sys.modules) == before\n"
        "print([m in before for m in ('gateway.session_chat_messages', 'bots.chat_mailbox')])")
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", timeout=120, check=False,
                         env={**os.environ, "HERMES_HOME": str(tmp_path)})
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.strip().splitlines()[-1] == str([on, on])
