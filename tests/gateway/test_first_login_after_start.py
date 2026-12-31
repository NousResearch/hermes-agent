"""A bot whose first login fails while the gateway starts gets what waited for it when it logs in later.

The real ``GatewayRunner.start()``, handoff watcher, process watcher, cron queue drain, delivery ledger and reconnect
pass run. Stubbed: the platform and the store re-check of the state.db warning (it would find this throwaway store
healthy).
"""

import asyncio
import time
from types import SimpleNamespace

import pytest

from gateway import run as gateway_run
from gateway import session_native_recovery_routes
from gateway.config import GatewayConfig, HomeChannel, Platform, PlatformConfig
from gateway.platform_registry import PlatformEntry, platform_registry
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.run import GatewayRunner
from tests.waiting import async_wait_until

BOT = "latebot"
EARLY = "earlybot"  # another platform, connected all along
KINDS = ("OWED-REPLY", "CRON-RESULT", "make probe", "Session database", "Cron store")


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


class _EarlyBot(_Bot):
    def __init__(self, config=None):
        BasePlatformAdapter.__init__(self, config or PlatformConfig(enabled=True, token="t"), Platform(EARLY))
        self.got, self.refuses = [], False

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        if self.refuses:
            return SendResult(success=False, error="chat not found")
        self.got.append(content)
        return SendResult(success=True, message_id=str(len(self.got)))


def _delivered() -> dict:
    return {kind: sum(kind in text for text in _Bot.sent) for kind in KINDS}


def _leave_one_of_each(runner, home, monkeypatch):
    """What a previous gateway, a CLI and the start itself leave waiting for the bot."""
    from cron import delivery_queue, store_health
    from gateway import delivery_ledger
    from terminal_backends.process_registry import ProcessSession, process_registry

    delivery_ledger.record_crash_left_reply(
        obligation_id="owed", session_key=f"agent:main:{BOT}:dm:u", platform=BOT, chat_id="u", thread_id=None,
        content="OWED-REPLY", since=time.time() - 5, adapter_profile="default")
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


def _cli_session(runner):
    from persistence import SessionId
    from persistence.conversation.sessions import NewSession
    runner.persistence.sessions.create(NewSession(session_id=SessionId("cli-1"), source="cli"))
    return SessionId("cli-1")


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
    (tmp_path / "config.yaml").write_text("platforms:\n" + "".join(
        f"  {name}:\n    enabled: true\n    token: t\n    home_channel:\n      platform: {name}\n"
        "      chat_id: home\n      name: Home\n" for name in (BOT, EARLY)))
    monkeypatch.setitem(platform_registry._entries, EARLY, PlatformEntry(
        name=EARLY, label="Early", adapter_factory=_EarlyBot, check_fn=lambda: True, source="plugin"))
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

    monkeypatch.setattr("gateway.run_first_login.FIRST_LOGIN_WAIT_SECONDS", 0.0)
    _Bot.refuse_logins = 100
    sid = _cli_session(runner)
    assert runner.persistence.coordination.request_handoff(session_id=sid, platform=BOT)

    def handoff():
        return runner.persistence.coordination.get_handoff(session_id=sid)

    try:
        assert await runner.start() is True
        await async_wait_until(lambda: handoff().error is not None)
        assert "not active" in handoff().error
        await _drain_cron(runner)
        assert delivery_queue.get_status("exec-1")["status"] == "failed"
        assert _Bot.sent == []
    finally:
        await runner.stop()


@pytest.mark.asyncio
async def test_a_handoff_client_waits_past_its_minute_for_a_later_retry(runner, monkeypatch, capsys):
    """The real CLI wait, handoff verbs and watcher. Stubbed: the socket between them, its authorization and the
    model turn; the client's 60 s are 4 s."""
    from cli import HermesCLI, _handed_off_session_ids
    from gateway import session_handoff
    from hermes_cli import gateway_cli_commands

    async def turn(event):
        return "HANDOFF-REPLY"

    monkeypatch.setattr(runner, "_handle_message", turn)
    monkeypatch.setattr(HermesCLI, "_HANDOFF_PENDING_TIMEOUT", 4.0)
    monkeypatch.setattr(session_handoff, "authorize", lambda *a: None)
    monkeypatch.setattr(session_handoff, "authority_persistence", lambda authority: runner.persistence)
    sid, loop = _cli_session(runner), asyncio.get_running_loop()
    verbs = session_handoff.handlers(SimpleNamespace(authority=SimpleNamespace(
        runner=runner, sessions={sid: SimpleNamespace(task=None)})))

    def call(method, **params):
        return asyncio.run_coroutine_threadsafe(
            verbs[method](SimpleNamespace(session_id=sid), params), loop).result(20)

    cli = HermesCLI.__new__(HermesCLI)
    cli.session_id, cli._agent_running, cli._should_exit = sid, False, False
    _Bot.refuse_logins = 2
    try:
        assert await runner.start() is True
        await asyncio.sleep(6)  # health: allow HX013 -- the handoff watcher starts after 5 s
        client = asyncio.create_task(asyncio.to_thread(
            gateway_cli_commands._handoff, cli, SimpleNamespace(call=call), f"/handoff {BOT}"))
        await _retry_login(runner)  # refused again
        await asyncio.sleep(6)  # health: allow HX013 -- longer than the client waits for a silent gateway
        assert not client.done(), capsys.readouterr().out
        await _retry_login(runner)
        assert await asyncio.wait_for(client, 30) is gateway_cli_commands.EXIT_SESSION
        assert sum("HANDOFF-REPLY" in text for text in _Bot.sent) == 1
        assert f"Waiting for {BOT} to log in" in capsys.readouterr().out
    finally:
        _handed_off_session_ids.discard(sid)
        await runner.stop()


def test_a_handoff_is_held_only_while_a_client_that_knows_polls(monkeypatch):
    """An older client, one that went away (Ctrl+C) and a row no client asked for here are claimed as ever."""
    from gateway import run_first_login as late

    runner = _late_runner()
    row = SimpleNamespace(session_id="s", platform=BOT)
    assert not late.holds_handoff(runner, None, row)
    late.handoff_requested(runner, "s")
    assert late.holds_handoff(runner, None, row) and late.handoff_waits(runner, "s", False)
    now = time.monotonic()
    monkeypatch.setattr(late.time, "monotonic", lambda: now + 9)
    late.handoff_waits(runner, "s", True)
    monkeypatch.setattr(late.time, "monotonic", lambda: now + 25)
    late.handoff_waits(runner, "s", False)  # keeps nothing
    assert late.holds_handoff(runner, None, row)
    monkeypatch.setattr(late.time, "monotonic", lambda: now + 45)
    assert not late.holds_handoff(runner, None, row)


def _late_runner(platform=BOT, **maps):
    """A runner past its start whose launch bot on *platform* has yet to log in."""
    from gateway.run_first_login import note_first_login_owed
    runner = SimpleNamespace(adapters={}, _profile_adapters={}, _profile_bot_platforms={}, config=None, **maps)
    note_first_login_owed(runner, None, SimpleNamespace(value=platform))
    return runner


@pytest.fixture
def cron_home(tmp_path, monkeypatch, runner):
    from cron import delivery_queue
    delivery_queue.claim_next(execution_id="exec-1")  # the fixture's own row is out of the way
    return delivery_queue


@pytest.mark.asyncio
@pytest.mark.parametrize("deliver", [f"{BOT}:c,{EARLY}:c", f"local,{BOT}:c"], ids=["other-platform", "local"])
async def test_a_result_with_one_reachable_destination_goes_out_at_once(cron_home, deliver):
    late, early = _late_runner(), _EarlyBot()
    late.adapters[Platform(EARLY)] = early
    cron_home.enqueue("mixed", {"id": "j", "name": "alert", "deliver": deliver}, "MIXED")
    await _drain_cron(late)
    assert cron_home.get_status("mixed")["status"] == "failed"  # the late one fails, as without this change
    assert sum("MIXED" in text for text in early.got) == (EARLY in deliver)  # and the usual failure notice


@pytest.mark.asyncio
async def test_a_late_relay_does_not_hold_another_agents_inbox(cron_home, tmp_path, monkeypatch):
    """Stubbed: the inbox write, and the served-profile walk."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    home = tmp_path / "profiles" / "b"
    home.mkdir(parents=True)
    filed = []
    monkeypatch.setattr("cron.inbox.file_run", lambda job, content: filed.append(content))
    monkeypatch.setattr(gateway_run, "_handoff_watch_scopes", lambda _r: [(None, None), ("b", home)])
    late = _late_runner("relay")
    late._profile_adapters["b"] = {}
    token = set_hermes_home_override(home)
    try:
        cron_home.enqueue("inbox", {"id": "j", "name": "report", "deliver": "inbox"}, "INBOX")
        await _drain_cron(late)
        assert cron_home.get_status("inbox")["status"] == "delivered"
    finally:
        reset_hermes_home_override(token)
    assert len(filed) == 1


@pytest.mark.asyncio
async def test_an_alert_made_by_the_drain_waits_for_the_late_bot(cron_home):
    late, early = _late_runner(), _EarlyBot()
    early.refuses, late.adapters[Platform(EARLY)] = True, early
    cron_home.enqueue("run", {"id": "j", "name": "report", "deliver": f"{EARLY}:c", "failure_deliver": f"{BOT}:c"}, "X")
    await _drain_cron(late)
    assert cron_home.get_status("run")["status"] == "failed"
    with cron_home._transaction() as conn:
        rows = [tuple(row) for row in conn.execute("SELECT status FROM deliveries WHERE for_failure=1")]
    assert rows == [("pending",)]
