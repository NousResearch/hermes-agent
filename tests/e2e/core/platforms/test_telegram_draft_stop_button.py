"""Telegram's native Stop button (Bot API 10.3, opt-in ``rich_draft_stop``) on a streamed reply: a tap
ends that turn like a typed /stop and nothing else. REAL gateway + adapter against the Bot API stand-in,
which only delivers update types the bot asked for.
"""

from __future__ import annotations

import pytest

from tests.e2e.core.platforms._contract import answer, foot, merge, norm
from tests.e2e.core.platforms._drv_telegram import TelegramDriver
from tests.e2e.core.platforms._helpers import Director, GatewayUnderTest
from tests.fakes.fake_llm_provider import FakeLLMServer
from tests.fakes.platforms._standin import wait_until

pytestmark = [pytest.mark.spawns_gateway_lookalike, pytest.mark.platforms("posix")]
CHAT = TelegramDriver.user_id


@pytest.fixture
def rig(tmp_path):
    drv = TelegramDriver()
    drv.start()
    director = Director()
    llm = FakeLLMServer(director)
    llm.start()
    cfg = merge(drv.gateway_config(), {
        "platforms": {"telegram": {"extra": {"rich_draft_stop": True}}},
        "streaming": {"enabled": True, "edit_interval": 0.3, "transport": "auto"},
        "display": {"busy_input_mode": "queue", "platforms": {"telegram": {"streaming": True}}}})
    gw = GatewayUnderTest(tmp_path / "rig", llm_base_url=llm.base_url, config=cfg, env=drv.gateway_env(),
                          ready=drv.connected)
    try:
        gw.start()
        yield drv, director, gw
    finally:
        gw.stop()
        llm.stop()
        drv.stop()


def _drafts(drv):
    return [d for (_chat, d) in list(drv.standin.drafts)]


def _shown(drv):
    return [norm(v.text) for v in drv.visible(CHAT)]


def test_tap_ends_its_own_turn_and_a_late_tap_ends_nothing(rig):
    drv, director, gw = rig
    slow = " ".join(f"w{i:04d}" for i in range(400))
    director.script("one", answer("A-one", slow, chunk_chars=20, delay_per_chunk=0.1))
    director.script("two", answer("A-two", " ".join(["b"] * 60), chunk_chars=20, delay_per_chunk=0.1))
    director.script("three", answer("A-three", " ".join(["c"] * 80), chunk_chars=20, delay_per_chunk=0.1))

    def ctx():
        return f"{drv.describe()}\n{gw.tail(4000)}"

    drv.dm("[in:one]")
    first = wait_until(lambda: _drafts(drv), "a draft", on_timeout=ctx)[0]
    drv.standin.tap_stop(first)
    wait_until(lambda: any("topped" in t for t in _shown(drv)), "the stop reply", timeout=15, on_timeout=ctx)

    # The next turn streams; "three" waits behind it, so it starts the moment "two" is answered.
    drv.dm("[in:two]")
    second = wait_until(lambda: set(_drafts(drv)) - {first}, "the second turn's draft", on_timeout=ctx).pop()
    drv.dm("[in:three]")
    wait_until(lambda: any(foot("A-two") in t for t in _shown(drv)), "the second answer", on_timeout=ctx)
    drv.standin.tap_stop(first)
    drv.standin.tap_stop(second)
    wait_until(lambda: any(foot("A-three") in t for t in _shown(drv)), "the third answer", on_timeout=ctx)

    shown = _shown(drv)
    assert len(shown) == 3 and not any("w0001" in t for t in shown), ctx()
