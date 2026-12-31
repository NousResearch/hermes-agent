"""Ticket-identity regression for leftover handback when refreshing #128052.

Froraut's tail-only placement mechanism avoids inserting into persisted history.
This test-only offer protects the newer ticket contract at the separate handback
seam; it is not a port of that PR or a gateway end-to-end reproduction.
"""

import threading

from agent.interrupt_control import InterruptControlMixin, SteerPart, hand_back_unapplied_redirect, name_leftover_row
from run_agent import AIAgent
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home


class _Control(InterruptControlMixin):
    def __init__(self):
        self._pending_steer = None
        self._pending_steer_lock = threading.Lock()


def test_leftover_handback_keeps_identical_text_tickets_independently_withdrawable():
    control = _Control()
    assert control.steer("same note", ticket="first") is True
    assert control.steer("same note") is True
    assert control.steer("same note", ticket="second") is True

    assert control._drain_leftover_steer() == "same note"
    assert control._drain_leftover_steer() is None
    assert control.withdraw_steer("first") is True
    assert control.withdraw_steer("first") is False
    assert control.withdraw_steer("second") is True
    assert control._drain_pending_steer() is None


def test_leftover_handback_does_not_resurrect_consumed_same_text_ticket():
    control = _Control()
    assert control.steer("same note", ticket="consumed") is True
    assert control._drain_pending_steer() == "same note"
    assert control.steer("same note") is True
    assert control.steer("same note", ticket="unread") is True

    assert control._drain_leftover_steer() == "same note"
    assert control.withdraw_steer("consumed") is False
    assert control.withdraw_steer("unread") is True
    assert control._drain_pending_steer() is None


def test_corrections_the_restart_cap_left_unapplied_keep_their_submission_ids():
    """Interrupts in quick succession: the ones past the cap run as the next turn, each under its own id."""
    control = _Control()
    control._pending_redirect_lock = threading.Lock()
    control._pending_redirect_parts = [
        SteerPart(None, "first", submission="send-1"), SteerPart("transfer", "queued"),
        SteerPart(None, "second", submission="send-2")]
    control._pending_redirect = "first, queued, second"

    hand_back_unapplied_redirect(control)
    row = {"role": "user", "content": control._drain_leftover_steer()}
    name_leftover_row(control, row["content"], row)

    assert row["content"] == "first\nsecond"
    assert row["display_metadata"] == {"submission_id": "send-1", "submission_ids": ["send-1", "send-2"]}


def test_the_turn_a_leftover_steer_becomes_carries_its_submission_id(tmp_path, monkeypatch):
    """Two messages a second apart: the second lands after the last tool batch and runs as the next turn. The
    client holds the id its acceptance returned, so that turn's row must carry it; no other turn's may."""
    from agent.turn_finalizer import _settle_leftover_steer

    with FakeLLMServer([Text("one"), Text("two"), Text("three")]) as main:
        home = write_hermes_home(tmp_path / ".hermes", main.base_url)
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = AIAgent(
            model="fake-model", provider="custom", base_url=main.base_url, api_key="sk-fake-e2e",
            quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"])
        history = None
        for next_turn in ("something else", "same words", "same words"):
            if len(history or []) < 4:
                agent.steer("same words", submission=f"send-{len(history or [])}")
                _settle_leftover_steer(agent, {})
                assert agent._drain_leftover_steer() is None
            history = agent.run_conversation(next_turn, conversation_history=history)["messages"]

    rows = [(m["content"], (m.get("display_metadata") or {}).get("submission_id")) for m in history if m["role"] == "user"]
    assert rows == [("something else", None), ("same words", "send-2"), ("same words", None)]
