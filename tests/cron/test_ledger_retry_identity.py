"""No gateway delivery-ledger row is sent under a cron job's identity.

A cron fire whose live send was rejected retryably ("Not connected") records the payload in the
gateway delivery ledger and arms one redelivery worker per bot identity (``_queue_for_live_reconnect``
→ ``GatewayRunner._schedule_flood_redelivery``). asyncio copies the caller's context into that task,
so the worker used to carry the arming fire's identity and send every later row, any job's, as that
fire. The ledger stores no job or execution per row, so a retried row is sent with no identity:
identity-gated platforms refuse it (fail closed) rather than admit it as another job's report.
The same holds for adapter recovery a cron send happens to trigger (a secondary profile's bridge
dies under the send, and its reconnect drains the ledger), and for the common ledger-send boundary
whatever context calls it.
"""
import asyncio
import os
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from cron.execution_identity import current_cron_execution, enter_cron_execution, exit_cron_execution
from cron.scheduler_delivery_standalone import _queue_for_live_reconnect
import gateway.run as gateway_run
from gateway import delivery_ledger as dl
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.helpers import MessageDeduplicator
from persistence_assembly import profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

CHAT = "42"


@pytest.fixture(autouse=True)
def ledger(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(dl, "_scope", lambda: profile_scope(home=home))
    monkeypatch.setattr(dl, "_owner_stamp", lambda: (os.getpid(), 202))
    monkeypatch.setattr(dl, "ledger_enabled", lambda config=None: True)
    # Scale the retry backoff and the timer's slack from seconds to tens of milliseconds.
    monkeypatch.setattr(dl, "_RETRY_BACKOFF_SECONDS", (0.05, 0.05))
    monkeypatch.setattr(dl, "FLOOD_RETRY_SLACK_SECONDS", 0.01)


class _GatedAdapter:
    """Admits a send only inside a cron identity, as an identity-gated platform plugin does, and
    records which job each send was attributed to."""

    _owner_profile = None

    def __init__(self):
        self.seen = []
        self.gateway_runner = None

    async def send(self, chat_id, content, metadata=None):
        execution = current_cron_execution()
        self.seen.append((content, execution.job_id if execution else None))
        if execution is None:
            return SendResult(success=False, error="report lacks exact authorized job identity")
        return SendResult(success=True, message_id=str(len(self.seen)))


def _runner(adapter, *, running=True):
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner._running = running

    async def obligation_adapter(row):
        return adapter

    async def clear_resume_pending(claimed, require_success=True):
        return claimed

    runner._obligation_adapter = obligation_adapter
    runner._clear_resume_pending_for_claimed_obligations = clear_resume_pending
    adapter.gateway_runner = runner
    return runner


def _fire(job_id, content, adapter, loop):
    """One cron fire, on the scheduler's thread, whose live send was rejected before sending."""
    token = enter_cron_execution({"id": job_id, "name": job_id}, f"exec-{job_id}", {"source": "builtin"})
    try:
        target = SimpleNamespace(
            live_error="Not connected", live_retryable=True, platform_name="telegram", chat_id=CHAT,
            thread_id=None, job={"id": job_id}, transport=SimpleNamespace(adapter=adapter), loop=loop,
            where=f"telegram:{CHAT}")
        errors = []
        _queue_for_live_reconnect(target, content, [], errors)
        assert errors and "queued text" in errors[0]
    finally:
        exit_cron_execution(token)


async def _sent(adapter, content, times, timeout=10.0):
    from tests.waiting import async_wait_until

    await async_wait_until(
        lambda: sum(sent.endswith(content) for sent, _ in adapter.seen) >= times,
        timeout=timeout,
    )


async def _stop(runner):
    runner._running = False
    for wake in list(getattr(runner, "_flood_redelivery_wakes", {}).values()):
        wake.set()
    tasks = list(getattr(runner, "_flood_redelivery_tasks", {}).values())
    if not tasks:
        return
    try:
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 2)
    except TimeoutError:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 25)


def _state(content):
    with raw_holder(storage_handle(dl._scope().profile_dir))._read_ctx() as conn:
        return conn.execute("SELECT state FROM delivery_obligations WHERE content=?", (content,)).fetchone()[0]


@pytest.mark.asyncio
async def test_the_worker_job_a_armed_sends_job_b_row_without_a_identity():
    loop = asyncio.get_running_loop()
    adapter = _GatedAdapter()
    runner = _runner(adapter)
    try:
        await asyncio.to_thread(_fire, "job-a", "report A", adapter, loop)
        await asyncio.to_thread(_fire, "job-b", "report B", adapter, loop)
        await _sent(adapter, "report B", 1)
        await _sent(adapter, "report A", 1)
    finally:
        await _stop(runner)
    assert len(runner._flood_redelivery_tasks) == 0
    # Neither row went out as job A, the fire that armed the shared worker: both are refused.
    assert {job for _, job in adapter.seen} == {None}
    assert _state("report B") != "delivered" and _state("report A") != "delivered"


@pytest.mark.asyncio
async def test_a_row_from_before_a_restart_is_never_sent_as_a_later_job(monkeypatch):
    loop = asyncio.get_running_loop()
    adapter = _GatedAdapter()
    # The old process: job A's live send is rejected and its row is ledgered; the process dies
    # before any retry runs.
    await asyncio.to_thread(_fire, "job-a", "report A", adapter, loop)
    _runner(adapter, running=False)

    # The replacement process. Its adapter is still connecting when job C fires, so C's rejection
    # arms the shared worker first; then the boot sweep adopts A's row from the dead owner.
    monkeypatch.setattr(dl, "_owner_stamp", lambda: (os.getpid(), 303))
    runner = _runner(adapter)
    try:
        await asyncio.to_thread(_fire, "job-c", "report C", adapter, loop)
        claimed = await asyncio.to_thread(dl.sweep_recoverable)
        assert "report A" in [row["content"] for row in claimed]
        await runner._redeliver_claimed_obligations(claimed)  # the boot send: no identity, refused
        await _sent(adapter, "report A", 2)  # then the worker C armed retries it
        await _sent(adapter, "report C", 1)
    finally:
        await _stop(runner)
    a_sends = [job for sent, job in adapter.seen if sent.endswith("report A")]
    assert a_sends and set(a_sends) == {None}  # never attributed to job C
    assert _state("report A") != "delivered"


class _BridgeAdapter(_GatedAdapter):
    """A secondary profile's adapter (WhatsApp-style managed bridge) as the reconnect path sees it."""

    platform = Platform.DISCORD
    _owner_profile = "reviewer"

    def __init__(self):
        super().__init__()
        self.fatal_error_retryable = True
        self.fatal_error_code = "bridge_exited"
        self.fatal_error_message = "managed bridge exited"
        self._dedup = MessageDeduplicator()

    async def disconnect(self):
        pass

    def __getattr__(self, name):  # set_message_handler, set_fatal_error_handler, ...
        if name.startswith("set_"):
            return lambda *_a, **_k: None
        raise AttributeError(name)


def _multiplex_runner(monkeypatch, tmp_path, replacement):
    runner = _runner(replacement)
    runner.config = GatewayConfig(multiplex_profiles=True)
    runner.adapters, runner._profile_adapters, runner._profile_failed_platforms = {}, {}, {}
    runner._background_tasks = set()
    runner.session_store = object()
    runner._handle_active_session_busy_message = object()
    runner._recover_telegram_topic_thread_id = object()
    runner._busy_text_mode = "queue"
    runner._make_adapter_auth_check = lambda platform, profile_name=None: object()
    runner._adapter_disconnect_timeout_secs = lambda: 0
    runner._sync_voice_mode_state_to_adapter = lambda adapter: None
    # Runs on the reconnect task outside the ledger-send boundary: what identity recovery carries.
    runner.recovery_identity = []
    runner._schedule_restart_notice_replay = lambda: runner.recovery_identity.append(current_cron_execution())
    runner._schedule_resume_pending_sessions = lambda **_k: None

    @contextmanager
    def scope(profile_home, *, hydrate_secrets=True):
        yield

    monkeypatch.setattr(gateway_run, "_profile_runtime_scope", scope)
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda name: tmp_path / "profiles" / name)
    monkeypatch.setattr("gateway.config.load_gateway_config", lambda: GatewayConfig(
        multiplex_profiles=True, platforms={Platform.DISCORD: PlatformConfig(enabled=True, token="t")}))
    monkeypatch.setattr(runner, "_create_adapter", lambda platform, config: replacement)

    async def connect(adapter, platform, *, is_reconnect=False):
        return True

    monkeypatch.setattr(runner, "_connect_adapter_with_timeout", connect)
    return runner


def _ledger_row(job_id, content, *, profile):
    """A row the ledger holds for an earlier send of *job_id*, due for a retry now."""
    oid = dl.compute_obligation_id(f"cron:discord:{CHAT}", f"job:{job_id}", content)
    dl.record_obligation(obligation_id=oid, session_key=f"cron:discord:{CHAT}", platform="discord",
                         chat_id=CHAT, thread_id=None, content=content, adapter_profile=profile)
    dl.mark_failed(oid, "Not connected")


@pytest.mark.asyncio
async def test_a_reconnect_job_a_triggered_drains_job_b_row_without_a_identity(monkeypatch, tmp_path):
    stale, replacement = _BridgeAdapter(), _BridgeAdapter()
    runner = _multiplex_runner(monkeypatch, tmp_path, replacement)
    runner._profile_adapters["reviewer"] = {Platform.DISCORD: stale}
    await asyncio.to_thread(_ledger_row, "job-b", "report B", profile="reviewer")
    await asyncio.sleep(0.1)  # health: allow HX013 -- waiting past the scaled delivery-ledger retry backoff

    # Job A's send is the first to notice the bridge exited: the adapter runs the fatal handler in
    # the send's context (BasePlatformAdapter._notify_fatal_error → ensure_future).
    token = enter_cron_execution({"id": "job-a", "name": "job-a"}, "exec-job-a", {"source": "builtin"})
    try:
        await asyncio.ensure_future(
            runner._handle_profile_adapter_fatal_error("reviewer", Platform.DISCORD, stale))
    finally:
        exit_cron_execution(token)
    await asyncio.wait_for(asyncio.gather(*runner._background_tasks), 10)

    assert runner._profile_adapters["reviewer"][Platform.DISCORD] is replacement
    assert [(sent.endswith("report B"), job) for sent, job in replacement.seen] == [(True, None)]  # refused
    assert _state("report B") != "delivered"
    assert runner.recovery_identity == [None]  # the reconnect task itself carries no job either


@pytest.mark.asyncio
async def test_the_ledger_send_boundary_clears_identity_in_any_caller_context():
    adapter = _GatedAdapter()
    runner = _runner(adapter)
    runner._arm_flood_timers_for_waiting_rows = lambda: asyncio.sleep(0)
    row = {"obligation_id": "o1", "platform": "telegram", "chat_id": CHAT, "content": "report B",
           "thread_id": None, "attempts": 1}
    token = enter_cron_execution({"id": "job-a", "name": "job-a"}, "exec-job-a", {"source": "builtin"})
    try:
        assert await runner._redeliver_claimed_obligations([row]) == 0
        assert current_cron_execution().job_id == "job-a"  # the caller's own identity is restored
    finally:
        exit_cron_execution(token)
    assert adapter.seen == [("report B", None)]
