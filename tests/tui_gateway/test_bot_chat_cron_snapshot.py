"""Reconnecting during a scheduled Bot Chat turn keeps only the streamed reply."""

import pytest

from cron.scheduler_delivery import bot_chat_message
from tui_gateway import server


@pytest.mark.parametrize(("kind", "expected"), [("internal_notification", "hidden"), (None, None)])
def test_bot_chat_cron_snapshot(kind, expected):
    session = {}
    handoff = bot_chat_message({"name": "Check publishing"}, "Job output")
    server._start_inflight_turn(session, handoff, display_kind=kind)
    server._append_inflight_delta(session, "The check needs attention.")

    snapshot = server._inflight_snapshot(session)

    assert snapshot.get("display_kind") == expected
    assert snapshot["assistant"] == "The check needs attention."
    assert session["inflight_turn"]["user"] == handoff
    assert session["inflight_turn"].get("display_kind") == kind
