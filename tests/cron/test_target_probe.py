"""A cron job must not be saved with a chat the live bot says it cannot reach (#168980)."""

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import patch

import gateway.run  # the probe only runs where a gateway is loaded
import pytest

from cron import scheduler_delivery, target_probe
from cron.jobs import list_jobs, update_job
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.profile_routing import parse_profile_routes
from gateway.session_context import clear_session_vars, set_session_vars
from tools.cronjob_tools import cronjob

GOOD, GONE, FORUM = "111000111", "222000222", "-100333000333"


class FakeTelegram:
    """Answers like the Telegram adapter: a failed lookup is an ``error`` key, never an exception."""

    def __init__(self):
        self.errors = {GONE: "Chat not found"}
        self.asked = []

    async def get_chat_info(self, chat_id):
        self.asked.append(chat_id)
        if self.errors.get(chat_id) == "hang":
            await asyncio.Event().wait()
        if chat_id in self.errors:
            return {"name": chat_id, "type": "dm", "error": self.errors[chat_id]}
        return {"name": "Home", "type": "dm"}


@pytest.fixture(autouse=True)
def _cron_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("cron.jobs.CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr("cron.jobs.JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr("cron.jobs.OUTPUT_DIR", tmp_path / "cron" / "output")


@pytest.fixture
def bot():
    """A live gateway: its loop runs on another thread, as it does for a tool call."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    adapter = FakeTelegram()
    runner = SimpleNamespace(adapters={Platform.TELEGRAM: adapter}, _gateway_loop=loop)
    with patch("gateway.run._gateway_runner_ref", return_value=runner):
        yield SimpleNamespace(adapter=adapter, loop=loop)
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)
    loop.close()


@pytest.fixture
def satellite(bot, tmp_path, monkeypatch):
    """Profile ``sec`` has no bot of its own: it borrows the default one, for the routed targets only.
    Real ``GatewayRunner`` authorization and routes; only the transport is fake."""
    home = tmp_path / "hh"
    (home / "profiles" / "sec").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    runner = object.__new__(gateway.run.GatewayRunner)
    runner.config = GatewayConfig(multiplex_profiles=True)
    runner.config.platforms = {Platform.TELEGRAM: PlatformConfig(enabled=True, extra={})}
    runner.config.profile_routes = parse_profile_routes([
        {"name": "chat", "platform": "telegram", "profile": "sec", "chat_id": GOOD},
        {"name": "topic", "platform": "telegram", "profile": "sec", "chat_id": FORUM, "thread_id": "7"}])
    runner.config._runtime_profile_homes = [("default", home), ("sec", home / "profiles" / "sec")]
    runner._primary_profile_name = "default"
    runner._profile_failed_platforms = {}
    runner._profile_bot_platforms = {}
    runner.adapters = {Platform.TELEGRAM: bot.adapter}
    runner._profile_adapters = {"sec": {}}
    runner._gateway_loop = bot.loop
    with patch("gateway.run._gateway_runner_ref", return_value=runner), \
            patch("hermes_cli.profiles.get_active_profile_name", return_value="sec"):
        yield bot


def _create(**kw):
    return json.loads(cronjob(action="create", prompt="Say hi", schedule="every 1h", **kw))


@pytest.mark.parametrize("field", ["deliver", "failure_deliver"])
@pytest.mark.parametrize("target", [f"telegram:{GONE}", f"telegram:{GONE}:6794", f"local,telegram:{GONE}"])
def test_create_refuses_a_chat_the_bot_cannot_reach(bot, field, target):
    result = _create(**{field: target})
    assert result["success"] is False
    assert GONE in result["error"] and "Chat not found" in result["error"]
    assert list_jobs(include_disabled=True) == []


@pytest.mark.parametrize("field", ["deliver", "failure_deliver"])
def test_update_refuses_and_keeps_the_stored_target(bot, field):
    job_id = _create(**{field: f"telegram:{GOOD}"})["job_id"]
    result = json.loads(cronjob(action="update", job_id=job_id, **{field: f"telegram:{GONE}"}))
    assert result["success"] is False
    assert list_jobs()[0][field] == f"telegram:{GOOD}"


def test_refusal_lists_chats_the_bot_knows(bot):
    directory = {"platforms": {"telegram": [{"id": GOOD, "name": "Home"}, {"id": GONE, "name": "Old"}]}}
    with patch("gateway.channel_directory.load_directory", return_value=directory):
        error = _create(deliver=f"telegram:{GONE}")["error"]
    assert f"telegram:{GOOD} (Home)" in error
    assert "Old" not in error
    assert "not checked now" in error


def test_refusal_does_not_suggest_another_topic_of_the_same_chat(bot):
    directory = {"platforms": {"telegram": [
        {"id": f"{GONE}:5", "name": "Old topic"}, {"id": f"{GONE}9:5", "name": "Longer id"}]}}
    with patch("gateway.channel_directory.load_directory", return_value=directory):
        error = _create(deliver=f"telegram:{GONE}:6794")["error"]
    assert "Old topic" not in error
    assert "Longer id" in error


def test_a_removed_bot_is_refused(bot):
    bot.adapter.errors[GOOD] = "Forbidden: bot was kicked from the supergroup chat"
    assert _create(deliver=f"telegram:{GOOD}")["success"] is False


@pytest.mark.parametrize("error", ["Timed out", "Too Many Requests: retry after 9", "Bad Gateway", "hang"])
def test_an_inconclusive_answer_does_not_block_the_job(bot, monkeypatch, error):
    monkeypatch.setattr(target_probe, "_PROBE_TIMEOUT_SECS", 0.2)
    bot.adapter.errors[GOOD] = error
    assert _create(deliver=f"telegram:{GOOD}")["success"] is True
    assert bot.adapter.asked == [GOOD]


def test_one_wait_covers_every_target_of_a_save(bot, monkeypatch):
    monkeypatch.setattr(target_probe, "_PROBE_TIMEOUT_SECS", 0.5)
    # A clock that barely moves: the timeout itself must end the wait, not the measured time.
    monkeypatch.setattr(target_probe, "time", SimpleNamespace(monotonic=lambda: 0.0))
    chats = [f"44400044{n}" for n in range(8)]
    bot.adapter.errors.update(dict.fromkeys(chats, "hang"))
    targets = [f"telegram:{chat}" for chat in chats]
    assert target_probe.unreachable_target_error(",".join(targets[:4]), ",".join(targets[4:])) is None
    assert bot.adapter.asked == chats[:1]  # the first one used up the whole wait


def test_slow_target_resolution_does_not_use_up_the_wait(bot, monkeypatch):
    """The first resolve can load plugins; that must not skip the lookup."""
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(target_probe, "time", SimpleNamespace(monotonic=lambda: clock.now))
    resolve = scheduler_delivery._resolve_single_delivery_target

    def slow_resolve(job, part):
        clock.now += 60
        return resolve(job, part)

    monkeypatch.setattr(scheduler_delivery, "_resolve_single_delivery_target", slow_resolve)
    assert "Chat not found" in target_probe.unreachable_target_error(f"telegram:{GONE}")


def test_create_and_update_ask_about_a_chat_once(bot):
    fields = {"deliver": f"telegram:{GOOD},telegram:{GOOD}:5", "failure_deliver": f"telegram:{GOOD}:6"}
    job_id = _create(**fields)["job_id"]
    assert bot.adapter.asked == [GOOD]
    assert json.loads(cronjob(action="update", job_id=job_id, **fields))["success"] is True
    assert bot.adapter.asked == [GOOD, GOOD]


@pytest.mark.parametrize("field", ["deliver", "failure_deliver"])
def test_a_shared_bot_profile_is_refused_a_chat_no_route_gives_it(satellite, field):
    result = _create(**{field: f"telegram:{FORUM}"})
    assert result["success"] is False
    assert "profile_routes" in result["error"]
    assert satellite.adapter.asked == []
    assert list_jobs(include_disabled=True) == []


def test_a_shared_bot_profile_keeps_its_routed_chat(satellite):
    assert _create(deliver=f"telegram:{GOOD}")["success"] is True
    assert satellite.adapter.asked == [GOOD]


def test_update_checks_the_topic_delivery_inherits_from_the_job_origin(satellite):
    """Only topic 7 is routed, and a chat-only target on the origin chat is delivered to the origin's topic."""
    job_id = _create(deliver="local")["job_id"]
    update_job(job_id, {"origin": {"platform": "telegram", "chat_id": FORUM, "thread_id": "7"}})
    result = json.loads(cronjob(action="update", job_id=job_id, deliver=f"telegram:{FORUM}"))
    assert result["success"] is True, result


def test_create_checks_the_topic_delivery_inherits_from_the_conversation(satellite):
    tokens = set_session_vars(platform="telegram", chat_id=FORUM, thread_id="7")
    try:
        result = _create(deliver=f"telegram:{FORUM}")
    finally:
        clear_session_vars(tokens)
    assert result["success"] is True, result


def test_routing_tokens_are_not_probed(bot):
    assert _create(deliver="local")["success"] is True
    assert target_probe.unreachable_target_error("origin,all,telegram,bot-chat") is None
    assert bot.adapter.asked == []


def test_without_a_live_bot_the_job_is_saved():
    with patch("gateway.run._gateway_runner_ref", return_value=None):
        assert _create(deliver=f"telegram:{GONE}")["success"] is True


def test_a_call_on_the_gateway_loop_does_not_wait_for_itself(bot):
    async def on_loop():
        return target_probe.unreachable_target_error(f"telegram:{GONE}")

    assert asyncio.run_coroutine_threadsafe(on_loop(), bot.loop).result(timeout=3) is None
    assert bot.adapter.asked == []


def test_the_real_telegram_adapter_reports_a_missing_chat_the_way_the_probe_reads_it(bot):
    """Ties FakeTelegram to the adapter it stands in for."""
    error = pytest.importorskip("telegram.error")
    from plugins.platforms.telegram.adapter import TelegramAdapter

    async def get_chat(chat_id):
        raise error.BadRequest("Chat not found")

    adapter = object.__new__(TelegramAdapter)
    adapter.platform = Platform.TELEGRAM
    adapter._bot = SimpleNamespace(get_chat=get_chat)
    runner = SimpleNamespace(adapters={Platform.TELEGRAM: adapter}, _gateway_loop=bot.loop)
    with patch("gateway.run._gateway_runner_ref", return_value=runner):
        result = _create(deliver=f"telegram:{GONE}")
    assert result["success"] is False
    assert "Chat not found" in result["error"]
