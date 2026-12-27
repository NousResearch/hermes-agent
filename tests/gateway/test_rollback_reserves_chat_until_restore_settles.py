"""An accepted ``/stop`` or ``/new`` during a gateway ``/rollback`` keeps the chat reserved until the restore settles.

The restore runs on a worker thread, and cancelling the awaiting session task cannot stop that thread.
If the chat were released at the cancellation, a queued message would start while the checkout is still
pending. It would read a half-restored tree, and the checkout would overwrite what it wrote. The
restore is paused for real between its undo snapshot and its checkout (``undo_gap``). While it is
paused, a second chat must still be served and nothing may start in this chat. Once the restore
settles, the queued message runs exactly once, on the restored bytes, and its own write survives.
"""

import asyncio
import shutil
import threading

import pytest

import agent.checkpoints.manager as cpm
import gateway.run as gateway_run
from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource
from tests.waiting import async_wait_until

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git required for /rollback")

# Longer than cancel_session_processing's 5 s bound, so a release at that bound is caught too.
_PAST_CANCEL_BOUND = 6.5


class _Adapter(BasePlatformAdapter):
    def __init__(self):
        super().__init__(PlatformConfig(enabled=True, token="x"), Platform.TELEGRAM)
        self.sent: list[tuple[str, str]] = []

    @property
    def name(self):
        return "telegram"

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        pass

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append((chat_id, content))
        return SendResult(success=True)

    async def get_chat_info(self, chat_id):
        return {"id": chat_id, "type": "private"}


def _event(text: str, chat: str = "chat-1", mid: str = "") -> MessageEvent:
    source = SessionSource(platform=Platform.TELEGRAM, user_id="user-1", chat_id=chat,
                           user_name="tester", chat_type="dm")
    return MessageEvent(text=text, message_type=MessageType.TEXT, source=source, message_id=mid or text)


@pytest.fixture()
def project(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("checkpoints:\n  enabled: true\n", encoding="utf-8")
    monkeypatch.setattr(gateway_run, "_hermes_home", home, raising=False)
    work = tmp_path / "project"
    work.mkdir()
    (work / "main.py").write_text("before\n", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_CWD", str(work))
    assert cpm.CheckpointManager(enabled=True, max_snapshots=50).ensure_checkpoint(str(work), "baseline") is True
    (work / "main.py").write_text("after\n", encoding="utf-8")
    return work


class _Restore:
    """Pauses the real restore after its undo snapshot, before its checkout, and records when it settles."""

    def __init__(self, monkeypatch, *, fail: bool = False):
        self.paused, self.resume, self.settled = threading.Event(), threading.Event(), threading.Event()
        self.calls = 0
        real_gap, real_restore = cpm.undo_gap, cpm.CheckpointManager.restore

        def gap(*args, **kwargs):
            self.paused.set()
            assert self.resume.wait(30), "test never resumed the restore"
            if fail:
                raise RuntimeError("store vanished mid-restore")
            return real_gap(*args, **kwargs)

        def restore(mgr, *args, **kwargs):
            self.calls += 1
            try:
                return real_restore(mgr, *args, **kwargs)
            finally:
                self.settled.set()
        monkeypatch.setattr(cpm, "undo_gap", gap)
        monkeypatch.setattr(cpm.CheckpointManager, "restore", restore)


class _Chat:
    """A real adapter whose handler routes /rollback to the gateway's real handler. /stop and /new
    give the runner's verdict (accept_interrupt). Any other text is a turn that records what it saw."""

    def __init__(self, project, restore: _Restore):
        self.adapter, self.project, self.restore = _Adapter(), project, restore
        self.runner = object.__new__(gateway_run.GatewayRunner)
        self.runner.session_store, self.runner.config = None, None
        self.turns: list[dict] = []
        self.turn_started = asyncio.Event()
        self.adapter.set_message_handler(self._handle)

    async def _handle(self, event: MessageEvent):
        cmd = event.get_command()
        if cmd == "rollback":
            return await self.runner._handle_rollback_command(event)
        if cmd in ("stop", "new"):
            event.accept_interrupt()
            return f"{cmd} accepted"
        main = self.project / "main.py"
        self.turns.append({"chat": event.source.chat_id, "text": event.text,
                           "restore_settled": self.restore.settled.is_set(),
                           "saw": main.read_text(encoding="utf-8")})
        if event.source.chat_id == "chat-1":
            main.write_text(f"{event.text}\n", encoding="utf-8")
        self.turn_started.set()
        return None

    def key(self, chat: str = "chat-1") -> str:
        return self.adapter._event_session_key(_event("x", chat))

    async def start_rollback(self):
        await self.adapter.handle_message(_event("/rollback 1 --all"))
        assert await asyncio.to_thread(self.restore.paused.wait, 10), "restore never reached its checkout"

    async def nothing_starts_in_chat_1(self, *waiters):
        """While the restore is paused, no turn starts in chat-1, even past the 5 s cancel bound."""
        chat1 = asyncio.ensure_future(self._chat1_turn())
        done, _ = await asyncio.wait({chat1, *waiters}, timeout=_PAST_CANCEL_BOUND,
                                     return_when=asyncio.FIRST_COMPLETED)
        chat1.cancel()
        assert not [t for t in self.turns if t["chat"] == "chat-1"], (
            f"chat-1 was released while its restore was still pending: {self.turns}")
        assert not (done - {chat1}), "a /stop or /new finished while the restore was still pending"

    async def _chat1_turn(self):
        while not [t for t in self.turns if t["chat"] == "chat-1"]:
            self.turn_started.clear()
            await self.turn_started.wait()

    async def settle(self, *tasks):
        self.restore.resume.set()
        await asyncio.wait_for(asyncio.gather(*tasks), 30)
        for _ in range(200):  # the drained successor runs on its own task
            if [t for t in self.turns if t["chat"] == "chat-1"] and not self.adapter._session_tasks:
                break
            await asyncio.sleep(0.02)

    def successor_ran_once_on_restored_bytes(self, text: str):
        mine = [t for t in self.turns if t["chat"] == "chat-1"]
        assert [t["text"] for t in mine] == [text], mine
        assert mine[0]["restore_settled"] is True and mine[0]["saw"] == "before\n", mine
        assert (self.project / "main.py").read_text(encoding="utf-8") == f"{text}\n", (
            "the checkout overwrote what the successor wrote")
        assert self.restore.calls == 1


async def _unrelated_chat_is_served(chat: _Chat):
    await chat.adapter.handle_message(_event("other chat", chat="chat-2"))
    for _ in range(250):
        if any(t["chat"] == "chat-2" for t in chat.turns):
            return
        await asyncio.sleep(0.02)
    raise AssertionError("an unrelated chat was not served while the restore was paused")


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["/stop", "/new"])
async def test_accepted_stop_or_new_keeps_the_chat_until_the_restore_settles(project, monkeypatch, command):
    restore = _Restore(monkeypatch)
    chat = _Chat(project, restore)
    await chat.start_rollback()
    await chat.adapter.handle_message(_event("queued successor"))  # held behind the busy chat
    stop = asyncio.create_task(chat.adapter.handle_message(_event(command)))
    await _unrelated_chat_is_served(chat)
    await chat.nothing_starts_in_chat_1(stop)
    assert restore.settled.is_set() is False
    await chat.settle(stop)
    chat.successor_ran_once_on_restored_bytes("queued successor")
    assert f"{command[1:]} accepted" in [content for _, content in chat.adapter.sent]


@pytest.mark.asyncio
async def test_repeated_cancellation_still_waits_for_the_restore(project, monkeypatch):
    """A second accepted command while the first one waits: neither releases the chat early."""
    restore = _Restore(monkeypatch)
    chat = _Chat(project, restore)
    await chat.start_rollback()
    await chat.adapter.handle_message(_event("queued successor"))
    owner = chat.adapter._session_tasks[chat.key()]
    first = asyncio.create_task(chat.adapter.handle_message(_event("/stop", mid="s1")))
    await async_wait_until(lambda: owner.cancelling() or owner.done(), timeout=10,
                           what="the first command cancelled the rollback's task")
    second = asyncio.create_task(chat.adapter.handle_message(_event("/new", mid="s2")))
    await chat.nothing_starts_in_chat_1(first, second)
    await chat.settle(first, second)
    chat.successor_ran_once_on_restored_bytes("queued successor")


@pytest.mark.asyncio
async def test_a_failed_restore_after_stop_still_releases_the_chat_once_it_settles(project, monkeypatch):
    restore = _Restore(monkeypatch, fail=True)
    chat = _Chat(project, restore)
    await chat.start_rollback()
    await chat.adapter.handle_message(_event("queued successor"))
    stop = asyncio.create_task(chat.adapter.handle_message(_event("/stop")))
    await chat.nothing_starts_in_chat_1(stop)
    await chat.settle(stop)
    mine = [t for t in chat.turns if t["chat"] == "chat-1"]
    assert [t["text"] for t in mine] == ["queued successor"] and mine[0]["restore_settled"] is True, mine
    assert not chat.adapter._active_sessions or chat.key() not in chat.adapter._active_sessions


@pytest.mark.asyncio
async def test_uncancelled_rollback_drains_the_queued_message_after_the_restore(project, monkeypatch):
    """Control: with no /stop the queued message already waits for the reply (base and fix alike)."""
    restore = _Restore(monkeypatch)
    chat = _Chat(project, restore)
    await chat.start_rollback()
    await chat.adapter.handle_message(_event("queued successor"))
    await chat.settle()
    chat.successor_ran_once_on_restored_bytes("queued successor")


@pytest.mark.asyncio
async def test_shutdown_during_the_restore_starts_nothing_and_the_restore_completes(project, monkeypatch):
    restore = _Restore(monkeypatch)
    chat = _Chat(project, restore)
    await chat.start_rollback()
    await chat.adapter.handle_message(_event("queued successor"))
    owner = chat.adapter._session_tasks[chat.key()]
    shutdown = asyncio.create_task(chat.adapter.cancel_background_tasks())
    await asyncio.wait_for(shutdown, 15)  # bounded: shutdown is never wedged by the worker
    restore.resume.set()
    assert await asyncio.to_thread(restore.settled.wait, 30)
    await async_wait_until(owner.done, timeout=10, what="the rollback's task ended after its worker")
    await asyncio.sleep(0)  # its finally has run: anything it would drain is now scheduled
    assert not [t for t in chat.turns if t["chat"] == "chat-1"], chat.turns
    assert (project / "main.py").read_text(encoding="utf-8") == "before\n"
