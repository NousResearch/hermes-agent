"""A cron job must not be saved with a chat the live bot says it cannot reach (#168980)."""

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import patch

import gateway.run  # the probe only runs where a gateway is loaded
import pytest

from cron import target_probe
from cron.jobs import list_jobs
from gateway.config import Platform
from tools.cronjob_tools import cronjob

GOOD, GONE = "111000111", "222000222"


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


def test_a_removed_bot_is_refused(bot):
    bot.adapter.errors[GOOD] = "Forbidden: bot was kicked from the supergroup chat"
    assert _create(deliver=f"telegram:{GOOD}")["success"] is False


@pytest.mark.parametrize("error", ["Timed out", "Too Many Requests: retry after 9", "Bad Gateway", "hang"])
def test_an_inconclusive_answer_does_not_block_the_job(bot, monkeypatch, error):
    monkeypatch.setattr(target_probe, "_PROBE_TIMEOUT_SECS", 0.2)
    bot.adapter.errors[GOOD] = error
    assert _create(deliver=f"telegram:{GOOD}")["success"] is True
    assert bot.adapter.asked == [GOOD]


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
