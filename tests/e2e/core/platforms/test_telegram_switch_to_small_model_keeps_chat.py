"""A Telegram chat its user switches with ``/model`` to a model too small for it stays the same chat, also when the
gateway restarts in between, and goes on after switching back. The failed message is closed, not merged into the next
one. Counterpart of ``test_telegram_exhausted_request_replayed.py``, where nobody switched and the chat resets.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing

import pytest

from tests.e2e.core.platforms._drv_telegram import TelegramDriver
from tests.e2e.core.platforms._helpers import Director, GatewayUnderTest
from tests.fakes.fake_llm_provider import Error, FakeLLMServer
from tests.fakes.platforms._standin import wait_until

pytestmark = [pytest.mark.spawns_gateway_lookalike, pytest.mark.platforms("posix")]


def _too_small(_record):
    return Error(400, "prompt is too long: 233153 tokens > 200000 maximum")


@pytest.mark.parametrize("small_model", ["small-model", "big-model"], ids=["another-model", "same-name-elsewhere"])
def test_a_chat_switched_to_a_model_too_small_for_it_goes_on_after_switching_back(tmp_path, small_model):
    drv = TelegramDriver()
    drv.start()
    director = Director()
    llm, small = FakeLLMServer(director), FakeLLMServer(_too_small)
    llm.start()
    small.start()
    routes = {"custom_providers": [{"name": name, "base_url": server.base_url, "api_key": "sk-fake", "model": model,
                                    "models": {model: {"context_length": 200000}}}
                                   for name, server, model in (("big", llm, "big-model"), ("small", small, small_model))]}
    gw = GatewayUnderTest(tmp_path / "rig", llm_base_url=llm.base_url, config={**drv.gateway_config(), **routes},
                          env=drv.gateway_env(), ready=drv.connected)

    def replies(answer):
        return sum(answer in (v.text or "").replace("\\", "") for v in drv.standin.visible(drv.user_id))

    def say(text, answer, timeout=60):
        before = replies(answer)
        drv.dm(text)
        wait_until(lambda: replies(answer) > before, f"{answer!r} after {text!r}", timeout=timeout, on_timeout=gw.tail)
        gw.wait_idle()

    try:
        gw.start()
        say("/model big-model --provider custom:big", "Provider: big")
        say("warm [in:warm]", "reply to warm")
        say(f"/model {small_model} --provider custom:small", "Provider: small")
        gw.stop()
        gw.start()
        say("book the dentist [in:ex]", "grown too long", timeout=120)
        say("/model big-model --provider custom:big", "Provider: big")
        say("what now [in:next]", "reply to next")
        with closing(sqlite3.connect(f"file:{gw.hermes_home / 'state.db'}?mode=ro", uri=True)) as db:
            sessions = db.execute("SELECT end_reason FROM sessions").fetchall()
    finally:
        gw.stop()
        llm.stop()
        small.stop()
        drv.stop()
    assert not any("auto-reset" in (v.text or "").lower() for v in drv.standin.visible(drv.user_id))
    assert sessions == [(None,)]
    [request] = director.requests["next"]
    assert "[in:warm]" in json.dumps(request["messages"])
    assert "[in:ex]" not in json.dumps(request["messages"][-1])  # a message of its own, already closed
