"""A bot whose first login fails while the gateway starts gets what waited for it when it logs in later.

The real ``GatewayRunner.start()``, handoff watcher, process watcher, cron queue drain, delivery ledger and reconnect
pass run. Stubbed: the platform and the store re-check of the state.db warning (it would find this throwaway store
healthy).
"""

import asyncio
import contextlib
import sqlite3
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
    degraded = False

    @property
    def send_path_degraded(self):
        return self.degraded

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
        if self.degraded:
            return SendResult(success=False, error="send_path_degraded", retryable=True)
        _Bot.sent.append(content)
        return SendResult(success=True, message_id=str(len(_Bot.sent)))

    async def get_chat_info(self, chat_id):
        return {"id": chat_id, "type": "dm"}


class _EarlyBot(_Bot):
    degraded = False

    def __init__(self, config=None):
        BasePlatformAdapter.__init__(self, config or PlatformConfig(enabled=True, token="t"), Platform(EARLY))
        self.got, self.refuses = [], False

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        if self.refuses or self.degraded:
            return SendResult(success=False, error="chat not found" if self.refuses else "send_path_degraded")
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


async def _retry_login(runner, platform=None):
    """The reconnect watcher's pass, without its 30 s backoff."""
    platform = platform or Platform(BOT)
    runner._failed_platforms[platform]["next_retry"] = 0.0
    await runner._reconnect_failed_platform(platform, time.monotonic())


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
    _Bot.sent, _Bot.refuse_logins, _Bot.degraded, _EarlyBot.degraded = [], 0, False, False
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

    async def recover(_runner, **_kwargs):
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
    monkeypatch.setattr("cron.inbox.file_run", lambda job, content, **_outcome: filed.append(content))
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


async def _start_live(runner):
    """What a settings change runs for this platform in a gateway that is up."""
    bot = Platform(BOT)
    runner._failed_platforms.pop(bot, None)
    await runner._hot_start_primary_platforms(
        [(bot, runner.config.platforms[bot], runner._primary_build_print(bot, runner.config.platforms[bot]))])


def _ledger(home):
    with contextlib.closing(sqlite3.connect(home / "state.db")) as conn:
        return dict(conn.execute("SELECT obligation_id, attempts FROM delivery_obligations WHERE state != 'delivered'"))


@pytest.mark.asyncio
async def test_one_bots_login_spends_nothing_of_a_bot_that_cannot_send_yet(runner, tmp_path):
    """Both fail their first login; the other one is back too, but still refuses sends."""
    from gateway import delivery_ledger
    early = Platform(EARLY)
    runner.config.platforms[early] = PlatformConfig(enabled=True, token="t2")
    for name in ("fresh", "last"):
        delivery_ledger.record_crash_left_reply(
            obligation_id=name, session_key=f"agent:main:{EARLY}:dm:{name}", platform=EARLY, chat_id=name,
            thread_id=None, content=f"REPLY-{name}", since=time.time() - 5, adapter_profile="default")
    with contextlib.closing(sqlite3.connect(tmp_path / "state.db")) as conn, conn:
        conn.execute("UPDATE delivery_obligations SET attempts=2 WHERE obligation_id='last'")
    before = {name: spent for name, spent in _ledger(tmp_path).items() if name != "owed"}
    _Bot.refuse_logins = 2
    try:
        assert await runner.start() is True
        assert not runner.adapters
        _EarlyBot.degraded = True
        await _retry_login(runner, early)
        await _retry_login(runner)
        await async_wait_until(lambda: _delivered()["OWED-REPLY"] == 1)
        await asyncio.sleep(1)  # health: allow HX013 -- the other bot's rows must stay as they are
        assert _ledger(tmp_path) == before
        _EarlyBot.degraded = False
        other = runner.adapters[early]
        await async_wait_until(lambda: not _ledger(tmp_path))
        assert [sum(f"REPLY-{name}" in text for text in other.got) for name in ("fresh", "last")] == [1, 1]
    finally:
        await runner.stop()


@pytest.mark.asyncio
async def test_one_bots_login_runs_no_chat_of_a_bot_that_cannot_send_yet(tmp_path, monkeypatch):
    """Two agents with a Telegram bot each and a queued message each. Stubbed: the model turn and the send."""
    from gateway.run_first_login import after_first_login, note_first_login_owed
    from tests.gateway.test_command_bypass_active_session import _StubAdapter
    from tests.gateway.test_startup_native_owner_scope import _restarted

    async with _restarted(tmp_path, monkeypatch) as (runner, _homes, adapters, _saved):
        ran, refusing = [], [adapters["beta"]]

        async def turn(event):
            ran.append(event.text)
            return "done"

        async def nothing(*_args, **_kwargs):
            return []

        monkeypatch.setattr(runner, "_handle_message", turn)
        monkeypatch.setattr(runner, "_claim_pending_obligations", nothing)
        monkeypatch.setattr("gateway.run_first_login.send_start_warnings", nothing)
        monkeypatch.setattr(_StubAdapter, "send_path_degraded", property(lambda self: self in refusing))
        runner._start_warned = [None]
        for profile in (None, "beta"):
            note_first_login_owed(runner, profile, Platform.TELEGRAM)
        after_first_login(runner, None, Platform.TELEGRAM, adapters["default"])
        await async_wait_until(lambda: "default-follower" in ran)
        await asyncio.sleep(1)  # health: allow HX013 -- the other agent's chat must not run
        assert not [text for text in ran if text.startswith("beta")]
        after_first_login(runner, "beta", Platform.TELEGRAM, adapters["beta"])
        refusing.clear()
        await async_wait_until(lambda: "beta-follower" in ran)
        assert sorted(ran) == ["beta-allowed", "beta-follower", "default-allowed", "default-follower"]


@pytest.mark.asyncio
async def test_a_retried_chat_recovery_uses_the_bot_that_reconnected_meanwhile(tmp_path, monkeypatch):
    """A store error in the first pass; the bot is gone at the first retry and back, as a new adapter, at the
    next. Stubbed: the model turn, the send, the retry delays."""
    from gateway import run_runtime
    from gateway.platforms.base import SendResult as Sent
    from gateway.run_first_login import after_first_login, note_first_login_owed
    from tests.gateway.test_command_bypass_active_session import _StubAdapter
    from tests.gateway.test_startup_native_owner_scope import _restarted

    real, passes = run_runtime._native_recovery_bindings, []

    def flaky(*args):
        passes.append(1)
        if len(passes) == 1:
            raise sqlite3.OperationalError("database is locked")
        return real(*args)

    async with _restarted(tmp_path, monkeypatch) as (runner, _homes, adapters, _saved):
        ran, sent, waits, old = [], [], [], adapters["default"]
        bots, new = runner.adapters, _StubAdapter(old.config, Platform.TELEGRAM)

        async def turn(event):
            ran.append(event.text)
            return f"answer to {event.text}"

        async def send(chat_id, content, **_kwargs):
            sent.append((chat_id, content))
            return Sent(success=True, message_id="1")

        async def nothing(*_args, **_kwargs):
            return []

        class Clock:
            """``asyncio`` for the retry loop: each delay is one step of the bot's reconnect."""
            create_task = staticmethod(asyncio.create_task)

            @staticmethod
            async def sleep(delay):
                waits.append(delay)
                if len(waits) == 1:
                    del bots[Platform.TELEGRAM]
                elif len(waits) == 2:
                    bots[Platform.TELEGRAM] = new

        monkeypatch.setattr(new, "send", send)
        new.gateway_runner = runner
        runner._wire_adapter_handlers(new)
        monkeypatch.setattr(run_runtime, "_native_recovery_bindings", flaky)
        monkeypatch.setattr(session_native_recovery_routes, "asyncio", Clock)
        monkeypatch.setattr(runner, "_handle_message", turn)
        monkeypatch.setattr(runner, "_claim_pending_obligations", nothing)
        monkeypatch.setattr("gateway.run_first_login.send_start_warnings", nothing)
        runner._start_warned = [None]
        note_first_login_owed(runner, None, Platform.TELEGRAM)
        runner._running = True  # the retries end with the gateway
        after_first_login(runner, None, Platform.TELEGRAM, old)
        await async_wait_until(lambda: "default-follower" in ran and len(sent) >= 2)
        await asyncio.sleep(0.5)  # health: allow HX013 -- the second agent's own retry must repeat nothing
        assert sent == [("default-allowed", "answer to default-allowed"),
                        ("default-allowed", "answer to default-follower")]
        assert ran == ["default-allowed", "default-follower"]
        assert len(waits) >= 2


@pytest.mark.asyncio
async def test_a_bot_replaced_just_before_the_claim_still_gets_its_reply_and_warnings(runner, monkeypatch):
    bot, claim, claims = Platform(BOT), runner._claim_pending_obligations, []

    async def replaced_first(only=None):
        claims.append(only)
        if only is not None and claims.count(only) == len([c for c in claims if c is not None]) == 1:
            replacement = _Bot(runner.config.platforms[bot])
            replacement._mark_connected()
            runner.adapters[bot] = replacement
        return await claim(only=only)

    _Bot.refuse_logins = 1
    monkeypatch.setattr(runner, "_claim_pending_obligations", replaced_first)
    try:
        assert await runner.start() is True
        await _retry_login(runner)
        await async_wait_until(lambda: _delivered()["OWED-REPLY"] and _delivered()["Session database"]
                               and _delivered()["Cron store"])
        assert [_delivered()[kind] for kind in ("OWED-REPLY", "Session database", "Cron store")] == [1, 1, 1]
    finally:
        await runner.stop()


@pytest.mark.asyncio
async def test_a_bot_first_logged_in_by_a_settings_change_gets_what_waited(runner):
    _Bot.refuse_logins = 1
    try:
        assert await runner.start() is True
        await _start_live(runner)
        await _drain_cron(runner)
        await async_wait_until(lambda: all(_delivered().values()))
        await runner._handle_adapter_fatal_error_impl(_dropped(runner))
        await _retry_login(runner)
        await asyncio.sleep(2)  # health: allow HX013 -- a later drop repeats nothing
        assert _delivered() == dict.fromkeys(KINDS, 1)
    finally:
        await runner.stop()


@pytest.mark.asyncio
async def test_a_failed_settings_change_does_not_make_a_bot_late(runner):
    from gateway.run_first_login import awaits_first_login
    try:
        assert await runner.start() is True
        await runner._handle_adapter_fatal_error_impl(_dropped(runner))
        _Bot.refuse_logins = 1
        await _start_live(runner)
        assert Platform(BOT) not in runner.adapters
        assert not awaits_first_login(runner, None, BOT)
    finally:
        await runner.stop()


@pytest.mark.asyncio
async def test_a_second_agents_bot_first_logged_in_live_gets_what_waited(runner, tmp_path, monkeypatch):
    from gateway import run_first_login
    from gateway.run_adapters_recovery import _StagedProfileAdapter
    served = []

    async def deliver(_runner, profile, platform, adapter, *_rest):
        served.append((profile, platform, adapter))

    monkeypatch.setattr(run_first_login, "_deliver", deliver)
    run_first_login.note_first_login_owed(runner, "b", Platform(EARLY))
    adapter = _EarlyBot()
    assert await runner._connect_prepared_profile_adapter(
        _StagedProfileAdapter("b", tmp_path, Platform(EARLY), adapter), {}) == 1
    await asyncio.sleep(0)
    assert served == [("b", EARLY, adapter)]


@pytest.mark.asyncio
async def test_a_failing_reply_step_does_not_stop_the_chats_and_warnings(runner, monkeypatch, caplog):
    recovered = []

    async def recover(*_args, **_kwargs):
        recovered.append(1)

    async def broken(_claimed):
        raise RuntimeError("session store lookup failed")

    monkeypatch.setattr(session_native_recovery_routes, "recover_after_late_connection", recover)
    _Bot.refuse_logins = 1
    try:
        assert await runner.start() is True
        monkeypatch.setattr(runner, "_redeliver_claimed_obligations", broken)
        await _retry_login(runner)
        await async_wait_until(lambda: _delivered()["Session database"] and _delivered()["Cron store"])
        assert recovered == [1]
        assert "session store lookup failed" in caplog.text
    finally:
        await runner.stop()


def test_a_handoffs_ten_seconds_start_at_the_watchers_first_look(monkeypatch):
    from gateway import run_first_login as late
    runner, row = _late_runner(), SimpleNamespace(session_id="s", platform=BOT)
    late.handoff_requested(runner, "s")
    now = time.monotonic()
    monkeypatch.setattr(late.time, "monotonic", lambda: now + 40)  # the start was still running
    assert late.holds_handoff(runner, None, row) and late.handoff_waits(runner, "s", False)
    monkeypatch.setattr(late.time, "monotonic", lambda: now + 51)
    assert not late.holds_handoff(runner, None, row)


@pytest.mark.asyncio
async def test_a_finished_process_reaches_the_agent_after_the_login(runner, monkeypatch):
    """Stubbed: the hand-over to the agent, refused while the bot is away, and its pauses."""
    from terminal_backends.process_registry import process_registry
    process_registry.pending_watchers[0]["notify_on_complete"] = True
    asked = []

    async def hand_over(_text, _event):
        asked.append(Platform(BOT) in runner.adapters)
        return asked[-1]

    monkeypatch.setattr(runner, "_enqueue_process_completion_notification", hand_over)
    monkeypatch.setattr("gateway.run_notifications.jittered_backoff", lambda *_a, **_k: 0.01)
    _Bot.refuse_logins = 1
    try:
        assert await runner.start() is True
        await async_wait_until(lambda: asked)
        await asyncio.sleep(1)  # health: allow HX013 -- eight refusals would be through by now
        await _retry_login(runner)
        await async_wait_until(lambda: asked[-1])
        assert asked.count(True) == 1
    finally:
        await runner.stop()


@pytest.mark.asyncio
async def test_a_bot_that_could_not_send_during_the_starts_warnings_gets_them_later(runner):
    from gateway.run_first_login import after_first_login, note_first_login_owed, send_start_warnings
    bot = Platform(BOT)
    adapter = _Bot(runner.config.platforms[bot])
    note_first_login_owed(runner, None, bot)
    _Bot.degraded, runner.adapters[bot] = True, adapter
    after_first_login(runner, None, bot, adapter)
    await send_start_warnings(runner)
    await asyncio.sleep(0.1)  # health: allow HX013 -- lets the refused notices of that pass end
    _Bot.degraded = False
    await async_wait_until(lambda: _delivered()["Session database"] and _delivered()["Cron store"])
    assert (_delivered()["Session database"], _delivered()["Cron store"]) == (1, 1)


@pytest.mark.asyncio
async def test_a_notice_waits_for_the_bot_that_received_the_chat(runner, tmp_path, monkeypatch):
    """A ``bot_profile`` route: the chat runs as the launch agent, whose own bot is fine, but agent b's bot got it."""
    from gateway.run_first_login import note_first_login_owed
    from gateway.session import SessionSource
    from gateway.session_identity import _IDENTITY_ATTR, RoutingIdentity
    early = Platform(EARLY)
    launch, second = _EarlyBot(), _EarlyBot()
    runner.adapters[early], runner._profile_adapters = launch, {"b": {}}
    runner._profile_bot_platforms = {"b": {early}}
    note_first_login_owed(runner, "b", early)
    source = SessionSource(platform=early, chat_id="c", chat_type="dm", profile="default")
    setattr(source, _IDENTITY_ATTR, RoutingIdentity("b", "default", tmp_path, tmp_path))
    monkeypatch.setattr(runner, "_build_process_event_source", lambda _watcher: source)
    notice = asyncio.create_task(runner._send_watcher_message(EARLY, "c", None, "PROCESS-DONE", {}))
    await asyncio.sleep(0.5)  # health: allow HX013 -- the notice must still wait
    assert not notice.done()
    runner._profile_adapters["b"][early] = second
    await asyncio.wait_for(notice, 20)
    assert (launch.got, second.got) == ([], ["PROCESS-DONE"])
