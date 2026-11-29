"""A finished turn hands its follow-ups to its own worker.

The user's leftover steer is queued in the same locked step that releases ``running``, and no completion
notification can claim the chat until that worker has drained its queue (``_hand_off_turn_followups``).
"""

from __future__ import annotations

import threading

import pytest

from agent.interrupt_control import InterruptControlMixin
from tui_gateway import server


class _InlineThread:
    """Run turns synchronously so the test sees the whole hand-off."""

    def __init__(self, target=None, daemon=None, args=(), kwargs=None, name=None):
        self._target, self._args, self._kwargs = target, args, kwargs or {}

    def start(self):
        if self._target is not None:
            self._target(*self._args, **self._kwargs)

    def is_alive(self):
        return False

    def join(self, timeout=None):
        return None


class _Agent(InterruptControlMixin):
    """Its first turn takes a steer that it never reads, as an early return (a refused provider call) leaves it."""

    def __init__(self, steer_text):
        self.session_id = "agent-sid"
        self._pending_steer_lock = threading.Lock()
        self._pending_steer = None
        self.steer_text = steer_text
        self.messages = []

    def clear_interrupt(self):
        return None

    def run_conversation(self, message, **_kwargs):
        self.messages.append(message)
        if len(self.messages) == 1:
            assert self.steer(self.steer_text)
        return {"final_response": "done", "messages": []}


def _session(agent):
    return {
        "agent": agent, "session_key": "gw-session-key", "history": [], "history_lock": threading.Lock(),
        "history_version": 0, "running": True, "attached_images": [], "image_counter": 0, "cols": 80,
        "slash_worker": None, "show_reasoning": False, "tool_progress_mode": "all", "inflight_turn": None,
        "transport": None,
    }


@pytest.fixture()
def turn_env(monkeypatch, tmp_path):
    """Neutralize the turn pipeline's environment-heavy side paths."""
    monkeypatch.setattr(server.threading, "Thread", _InlineThread)
    monkeypatch.setattr(server, "_emit", lambda *a, **k: None)
    monkeypatch.setattr(server, "_wire_callbacks", lambda sid: None)
    monkeypatch.setattr(server, "_sync_agent_model_with_config", lambda sid, session: None)
    monkeypatch.setattr(server, "_session_cwd", lambda session: str(tmp_path))
    monkeypatch.setattr(server, "_register_session_cwd", lambda session: None)
    monkeypatch.setattr(server, "_tts_stream_begin", lambda: None)
    monkeypatch.setattr(server, "_sync_session_key_after_compress", lambda *a, **k: None)
    monkeypatch.setattr(server, "_get_usage", lambda agent: {})
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda session: False)
    monkeypatch.setattr(server, "_replace_queued_user_row_for_turn", lambda *a, **k: None)


# A steer whose text equals the turn's own prompt is still the user's next message (the queue's duplicate
# scrub compares against a live turn only).
@pytest.mark.parametrize("steer_text", ["and the invoice too", "Send the quote"])
def test_leftover_steer_is_queued_at_release_and_runs_before_any_notification(turn_env, monkeypatch, steer_text):
    agent = _Agent(steer_text)
    session = _session(agent)
    seen = {}

    def between_release_and_followups(_sid, live, _st):
        # The memory trim runs here: after the first turn released running, before its worker drains the queue.
        if not seen:
            seen.update(running=live["running"], queued=(live.get("queued_prompt") or {}).get("text"),
                        notification_claimed=server._notif_claim_turn(live))

    monkeypatch.setattr(server, "_post_turn_housekeeping", between_release_and_followups)
    server._run_prompt_submit("rid", "ui-sid", session, "Send the quote")

    assert seen == {"running": False, "queued": steer_text, "notification_claimed": False}
    assert len(agent.messages) == 2 and agent.messages[1].endswith(steer_text)
    assert session.get("queued_prompt") is None
    assert session.get("_turn_followups_owner") is None
    assert session["running"] is False


def test_compute_host_turn_holds_notifications_until_its_queue_drain_ran(monkeypatch):
    session = {"history_lock": threading.Lock(), "running": True, "history": [],
               "queued_prompt": {"text": "person", "transport": None}}
    claimed_during_drain = []

    def drain(_rid, _sid, live):
        claimed_during_drain.append(server._notif_claim_turn(live))
        return False

    monkeypatch.setattr(server, "_compute_host_adopt_frame_meta", lambda *a: None)
    monkeypatch.setattr(server, "_emit", lambda *a, **k: None)
    monkeypatch.setattr(server, "_apply_compute_host_metadata_mirror", lambda *a: None)
    monkeypatch.setattr(server, "_release_deferred_active_session_lease", lambda *a: None)
    monkeypatch.setattr(server, "_compute_host_session_info", lambda *a: {})
    monkeypatch.setattr(server, "_drain_queued_prompt", drain)
    server._on_compute_host_turn_done("rid", "sid", session, {"type": "turn.done", "session_info_emitted": True})

    assert claimed_during_drain == [False]
    assert session.get("_turn_followups_owner") is None
    # Once the hand-off is over, a queued prompt nothing is about to drain does not block notifications.
    assert server._notif_claim_turn(session) is True
