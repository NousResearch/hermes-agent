"""The second of two quick Telegram messages is waiting when the agent asks a question (#177636): it joins
the turn that asks, once, instead of sitting behind a question it may already answer. REAL gateway +
adapter against the Bot API stand-in."""

from __future__ import annotations

import json
import sqlite3

import pytest

from tests.e2e.core.platforms import _contract as C
from tests.e2e.core.platforms._drv_telegram import TelegramDriver
from tests.e2e.core.platforms._suite import rig_fixtures
from tests.fakes.fake_llm_provider import ToolCall
from tests.fakes.platforms._standin import wait_until

pytestmark = [
    pytest.mark.spawns_gateway_lookalike,
    pytest.mark.platforms("posix"),  # POSIX process-group gateway harness
]

rig, rig_stream = rig_fixtures(TelegramDriver)
QUESTION = "Which page should become the PDF?"


def _outcomes(rig: C.Rig, needle: str) -> list:
    conn = sqlite3.connect(f"file:{rig.gw.db_path}?mode=ro", uri=True, timeout=30)
    try:
        return [(status, outcome) for text, status, outcome in conn.execute(
            "SELECT json_extract(payload_json, '$.text'), status, outcome FROM session_admissions") if needle in text]
    finally:
        conn.close()


def _ask_after(rig: C.Rig, tag: str, user: str, second: str) -> None:
    """The turn works for 2 s, then asks; *second* is sent while it works."""
    rig.director.script(tag, ToolCall("terminal", {"command": "sleep 2"}),
                        ToolCall("clarify", {"questions": [{"question": QUESTION}]}),
                        C.answer(f"A-{tag}", "done"), C.answer(f"B-{tag}", "own turn"))
    rig.drv.dm(f"make a PDF of the page [in:{tag}]", user_id=user)
    wait_until(lambda: rig.director.requests.get(tag), "the turn started", timeout=30, on_timeout=rig.ctx)
    rig.drv.dm(f"{second} [in:{tag}]", user_id=user)


def _asked(rig: C.Rig, user: str) -> bool:
    return any(QUESTION in C.norm(v.text) for v in rig.drv.visible(user))


def test_the_waiting_message_joins_the_turn_instead_of_a_question(rig) -> None:
    user = rig.drv.stream_users[0]
    _ask_after(rig, "pdf", user, "https://example.org/spec")
    C.wait_reply(rig, user, "A-pdf")
    assert not _asked(rig, user), rig.ctx()
    messages = rig.director.requests["pdf"][-1]["messages"]
    asked_at = next(i for i, m in enumerate(messages) if m.get("role") == "tool" and "was not shown" in str(m["content"]))
    [result] = json.loads(messages[asked_at]["content"])["responses"]
    assert result["user_response"] is None, "text sent before the question is never recorded as its answer"
    assert sum("example.org/spec" in str(m["content"]) for m in messages[asked_at + 1:]) == 1
    wait_until(lambda: _outcomes(rig, "example.org/spec") == [("terminal", "steered")],
               "the message settled with that turn", timeout=30, on_timeout=rig.ctx)


def test_a_message_sent_with_queue_still_waits_for_its_own_turn(rig) -> None:
    user = rig.drv.stream_users[1]
    _ask_after(rig, "own", user, "/queue https://example.org/later")
    wait_until(lambda: _asked(rig, user), "the question", timeout=30, on_timeout=rig.ctx)
    rig.drv.dm("the readme", user_id=user)
    C.wait_reply(rig, user, "B-own")
    assert _outcomes(rig, "example.org/later") == [("terminal", "completed")]
