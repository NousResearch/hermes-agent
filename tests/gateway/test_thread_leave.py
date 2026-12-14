"""/leave: the bot stops following one thread until someone @mentions it there again."""
import asyncio
from types import SimpleNamespace

from gateway.config import PlatformConfig
from gateway.platforms.helpers import ThreadLeaveMixin, ThreadParticipationTracker
from plugins.platforms.slack.adapter import SlackAdapter


def _slack_adapter():
    adapter = SlackAdapter(PlatformConfig(extra={"allowed_channels": ["C123"]}))
    adapter._bot_user_id = "UBOT"
    adapter._team_bot_user_ids["T1"] = "UBOT"
    adapter._has_active_session_for_thread = lambda **_: True  # a live session is a wake path too

    async def empty(*_, **__):
        return ""

    adapter._fetch_thread_context = empty
    adapter._fetch_thread_parent_text = empty
    adapter._resolve_user_name = lambda *_, **__: asyncio.sleep(0, "Sebastian")
    handled = []

    async def capture(event):
        handled.append(event)

    adapter.handle_message = capture
    return adapter, handled


def _reply(text, ts):
    return {"type": "message", "channel": "C123", "channel_type": "channel", "team": "T1",
            "user": "U123", "text": text, "ts": ts, "thread_ts": "100.000"}


def test_slack_left_thread_needs_a_mention_and_the_mention_rejoins_it_across_restarts():
    adapter, handled = _slack_adapter()
    asyncio.run(adapter._handle_slack_message(_reply("<@UBOT> look at this", "101.000")))
    asyncio.run(adapter._handle_slack_message(_reply("and this", "102.000")))
    assert [e.text for e in handled][-1] == "and this"  # following: no mention needed

    assert asyncio.run(adapter.leave_thread(handled[-1].source)) is True
    asyncio.run(adapter._handle_slack_message(_reply("thanks all", "103.000")))
    assert handled[-1].text == "and this"

    # A restarted gateway (fresh adapter, same home) still stays out of the thread...
    restarted, handled2 = _slack_adapter()
    restarted._register_mentioned_thread("100.000", team_id="T1")
    asyncio.run(restarted._handle_slack_message(_reply("one more", "104.000")))
    assert handled2 == []
    # ...until someone @mentions it there, which brings it back for later replies too.
    asyncio.run(restarted._handle_slack_message(_reply("<@UBOT> back please", "105.000")))
    asyncio.run(restarted._handle_slack_message(_reply("follow-up", "106.000")))
    assert [e.text for e in handled2][-1] == "follow-up"


def test_tracker_leave_survives_plain_marks_restarts_and_routed_homes(tmp_path, monkeypatch):
    """Discord/Matrix: only a mentioning message rejoins. A command or the bot's own reply re-marks
    the thread too, and a /leave run from a turn routed to another profile stays in the owner's home."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "owner"))

    class Adapter(ThreadLeaveMixin):
        _threads = ThreadParticipationTracker("probe")

    adapter = Adapter()
    asyncio.run(adapter._threads.mark_async("T9"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "routed"))
    assert asyncio.run(adapter.leave_thread(SimpleNamespace(thread_id="T9", chat_type="thread"))) is True
    asyncio.run(adapter._threads.mark_async("T9"))  # an un-mentioned /status, or the bot's reply
    assert "T9" not in adapter._threads

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "owner"))
    restarted = ThreadParticipationTracker("probe")
    assert "T9" not in restarted and restarted.is_left("T9")
    asyncio.run(restarted.mark_async("T9", rejoin=True))
    assert "T9" in restarted and "T9" in ThreadParticipationTracker("probe")
    for source in (SimpleNamespace(thread_id=None, chat_type="group"),
                   SimpleNamespace(thread_id="T9", chat_type="dm")):
        assert asyncio.run(adapter.leave_thread(source)) is False
