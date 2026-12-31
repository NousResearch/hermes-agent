"""A bot whose first login fails while the gateway starts gets what waited for it when it logs in later.

The real ``GatewayRunner.start()``, handoff watcher, process watcher, cron queue drain, delivery ledger and reconnect
pass run. Stubbed: the platform, the model turn of the handoff, and the store re-check of the state.db warning (it
would find this throwaway store healthy).
"""

import asyncio
import time

import pytest

from gateway import run as gateway_run
from gateway import session_native_recovery_routes
from gateway.config import GatewayConfig, HomeChannel, Platform, PlatformConfig
from gateway.platform_registry import PlatformEntry, platform_registry
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.run import GatewayRunner
from tests.waiting import async_wait_until

BOT = "latebot"
KINDS = ("OWED-REPLY", "HANDOFF-REPLY", "CRON-RESULT", "make probe", "Session database", "Cron store")


class _Bot(BasePlatformAdapter):
    refuse_logins = 0
    sent: list = []

    def __init__(self, config):
        super().__init__(config, Platform(BOT))

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        if _Bot.refuse_logins:
            _Bot.refuse_logins -= 1
            self._set_fatal_error("connect_error", "network is unreachable", retryable=True)
            return False
        self._mark_connected()
        return True

    async def disconnect(self) -> None:
        self._mark_disconnected()

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        _Bot.sent.append(content)
        return SendResult(success=True, message_id=str(len(_Bot.sent)))

    async def get_chat_info(self, chat_id):
        return {"id": chat_id, "type": "dm"}


def _delivered() -> dict:
    return {kind: sum(kind in text for text in _Bot.sent) for kind in KINDS}


def _leave_one_of_each(runner, home, monkeypatch):
    """What a previous gateway, a CLI and the start itself leave waiting for the bot."""
    from cron import delivery_queue, store_health
    from gateway import delivery_ledger
    from persistence import SessionId
    from persistence.conversation.sessions import NewSession
    from terminal_backends.process_registry import ProcessSession, process_registry

    delivery_ledger.record_crash_left_reply(
        obligation_id="owed", session_key=f"agent:main:{BOT}:dm:u", platform=BOT, chat_id="u", thread_id=None,
        content="OWED-REPLY", since=time.time() - 5, adapter_profile="default")
    sid = SessionId("cli-1")
    runner.persistence.sessions.create(NewSession(session_id=sid, source="cli"))
    assert runner.persistence.coordination.request_handoff(session_id=sid, platform=BOT)

    async def turn(event):
        return "HANDOFF-REPLY"

    monkeypatch.setattr(runner, "_handle_message", turn)
    delivery_queue.enqueue("exec-1", {"id": "job-1", "name": "nightly", "deliver": f"{BOT}:c"}, "CRON-RESULT")
    process_registry._finished["proc_late00001"] = ProcessSession(
        id="proc_late00001", command="make probe", exited=True, exit_code=0, started_at=time.time() - 60,
        exited_at=time.time(), output_buffer="done\n")
    process_registry.pending_watchers.append({
        "session_id": "proc_late00001", "check_interval": 1, "platform": BOT, "chat_id": "job", "chat_type": "dm",
        "session_key": f"agent:main:{BOT}:dm:job", "thread_id": "", "notify_on_complete": False})
    runner._session_db_init_error = "disk I/O error"
    monkeypatch.setattr(runner, "_open_session_db_for_active_scope", lambda *a, **k: None)
    (home / "cron").mkdir(exist_ok=True)
    store_health.note_unwritable(OSError(28, "No space left on device"), "probe", "probe", cron_dir=home / "cron")


async def _retry_login(runner):
    """The reconnect watcher's pass, without its 30 s backoff."""
    runner._failed_platforms[Platform(BOT)]["next_retry"] = 0.0
    await runner._reconnect_failed_platform(Platform(BOT), time.monotonic())


async def _drain_cron(runner):
    await asyncio.to_thread(gateway_run._drain_restart_safe_cron_deliveries, runner.adapters,
                            asyncio.get_running_loop(), runner)


@pytest.fixture
def runner(tmp_path, monkeypatch):
    from cron import store_health
    from terminal_backends.process_registry import process_registry

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(f"platforms:\n  {BOT}:\n    enabled: true\n    token: t\n")
    monkeypatch.setitem(platform_registry._entries, BOT, PlatformEntry(
        name=BOT, label="Late", adapter_factory=_Bot, check_fn=lambda: True, source="plugin"))
    bot = Platform(BOT)
    _Bot.sent, _Bot.refuse_logins = [], 0
    runner = GatewayRunner(GatewayConfig(platforms={bot: PlatformConfig(
        enabled=True, token="t", home_channel=HomeChannel(platform=bot, chat_id="home", name="Home"))},
        sessions_dir=tmp_path / "sessions"))
    _leave_one_of_each(runner, tmp_path, monkeypatch)
    yield runner
    store_health.note_writable(tmp_path / "cron")
    store_health.set_transition_listener(None)
    process_registry._finished.pop("proc_late00001", None)
    process_registry.pending_watchers = []


@pytest.mark.asyncio
@pytest.mark.parametrize("refused", [0, 1], ids=["normal-start", "first-login-fails"])
async def test_what_waited_for_the_bot_is_delivered_once(runner, monkeypatch, refused):
    recovered = []

    async def recover(_runner):
        recovered.append(Platform(BOT) in _runner.adapters)

    monkeypatch.setattr(session_native_recovery_routes, "recover_after_late_connection", recover)
    _Bot.refuse_logins = refused
    try:
        assert await runner.start() is True
        if refused:
            await asyncio.sleep(8)  # health: allow HX013 -- the handoff watcher starts after 5 s; nothing may go out
            await _drain_cron(runner)
            assert _Bot.sent == []
            await _retry_login(runner)
        await _drain_cron(runner)
        await async_wait_until(lambda: all(_delivered().values()))
        # An ordinary drop and reconnect later in the run repeats nothing.
        await runner._handle_adapter_fatal_error_impl(_dropped(runner))
        await _retry_login(runner)
        await _drain_cron(runner)
        await asyncio.sleep(4)  # health: allow HX013 -- two handoff polls in which nothing may repeat
        assert _delivered() == dict.fromkeys(KINDS, 1)
        assert recovered == [True] * refused  # queued chat input: once, with the bot there
    finally:
        await runner.stop()


def _dropped(runner):
    adapter = runner.adapters[Platform(BOT)]
    adapter._set_fatal_error("connect_error", "connection reset", retryable=True)
    return adapter


@pytest.mark.asyncio
async def test_a_login_that_never_succeeds_holds_nothing_for_good(runner, monkeypatch):
    from cron import delivery_queue
    from persistence import SessionId

    monkeypatch.setattr("gateway.run_first_login.FIRST_LOGIN_WAIT_SECONDS", 0.0)
    _Bot.refuse_logins = 100

    def handoff():
        return runner.persistence.coordination.get_handoff(session_id=SessionId("cli-1"))

    try:
        assert await runner.start() is True
        await async_wait_until(lambda: handoff().error is not None)
        assert "not active" in handoff().error
        await _drain_cron(runner)
        assert delivery_queue.get_status("exec-1")["status"] == "failed"
        assert _Bot.sent == []
    finally:
        await runner.stop()
