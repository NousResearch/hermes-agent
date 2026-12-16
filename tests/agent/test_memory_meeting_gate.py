"""WORK-043: automatic memory leaves meeting-tagged sessions alone.

Recording a meeting is not consent to recall it in unrelated chats, so for a session
``agent.meeting_recall.is_meeting(store, session_id)`` tags, no automatic path (turn sync,
prefetch, turn ticks, end-of-session or compression extraction, checkpoint export,
memory-write mirror, delegation note, background memory/skill review) reaches a provider.
Untagged sessions on the same manager keep every hook. The marker module is faked here only.
"""

import types
from types import SimpleNamespace

import pytest

from agent.memory_manager import MemoryManager
from agent.memory_provider import PRE_COMPRESS_CHECKPOINT_API_VERSION, MemoryProvider

_STORE = object()
_MEETING, _ORDINARY = "sess-meeting", "sess-ordinary"


@pytest.fixture
def marker(monkeypatch):
    """Fake ``agent.meeting_recall``: records every lookup, tags ``_MEETING`` in ``_STORE`` only."""
    lookups = []

    def is_meeting(store, session_id):
        lookups.append((store, session_id))
        if session_id == "sess-broken":
            raise RuntimeError("store unavailable")
        return store is _STORE and session_id == _MEETING

    monkeypatch.setattr("agent.memory_manager.meeting_recall", types.SimpleNamespace(
        is_meeting=is_meeting, inherit_meeting=lambda *a, **k: False))
    return lookups


class _RecordingProvider(MemoryProvider):
    pre_compress_checkpoint_api_version = PRE_COMPRESS_CHECKPOINT_API_VERSION

    def __init__(self):
        self.calls = []

    @property
    def name(self):
        return "recording"

    def is_available(self):
        return True

    def initialize(self, session_id, **kwargs):
        self.calls.append(("initialize", session_id))

    def get_tool_schemas(self):
        return []

    def on_turn_start(self, turn_number, message, **kwargs):
        self.calls.append(("on_turn_start", message))

    def prefetch(self, query, *, session_id=""):
        self.calls.append(("prefetch", session_id))
        return "recalled"

    def queue_prefetch(self, query, *, session_id=""):
        self.calls.append(("queue_prefetch", session_id))

    def sync_turn(self, user_content, assistant_content, *, session_id="", **kwargs):
        self.calls.append(("sync_turn", session_id))

    def on_session_end(self, messages):
        self.calls.append(("on_session_end", messages[0]["content"] if messages else ""))

    def on_session_switch(self, new_session_id, **kwargs):
        self.calls.append(("on_session_switch", new_session_id))

    def on_delegation(self, task, result, *, child_session_id="", **kwargs):
        self.calls.append(("on_delegation", task))

    def on_pre_compress(self, messages, require_checkpoint=False):
        self.calls.append(("on_pre_compress", messages[0]["content"]))
        return "checkpoint"

    def on_memory_write(self, action, target, content, metadata=None):
        self.calls.append(("on_memory_write", content))


def _drive(mgr, sid, text):
    """Every automatic hook a turn, compression and memory write fire, keyed on ``sid``."""
    mgr.on_turn_start(1, text)
    recall = mgr.prefetch_all(text, session_id=sid)
    mgr.sync_all(text, "reply", session_id=sid)
    mgr.queue_prefetch_all(text, session_id=sid)
    mgr.flush_pending(timeout=5)
    checkpoint = mgr.on_pre_compress([{"role": "user", "content": text}], require_checkpoint=True)
    mgr.notify_memory_tool_write('{"success": true}', {"action": "add", "content": text})
    mgr.on_delegation(text, "result", child_session_id="child")
    return recall, checkpoint


def test_meeting_session_reaches_no_provider_while_ordinary_sessions_keep_every_hook(marker):
    provider = _RecordingProvider()
    mgr = MemoryManager()
    mgr.add_provider(provider)
    mgr.bind_session_store(_STORE)
    mgr.initialize_all(_MEETING)
    provider.calls.clear()

    # Meeting session: nothing leaves, and a required checkpoint does not stall compression.
    assert _drive(mgr, _MEETING, "meeting decision") == ("", "")
    mgr.on_session_end([{"role": "user", "content": "meeting decision"}])
    assert provider.calls == []

    # /new out of the meeting: extraction judges the ENDING session, the switch still rebinds.
    mgr.commit_session_boundary_async([{"role": "user", "content": "meeting decision"}],
                                      new_session_id=_ORDINARY, parent_session_id=_MEETING)
    mgr.flush_pending(timeout=5)
    assert provider.calls == [("on_session_switch", _ORDINARY)]
    provider.calls.clear()

    # Ordinary session on the same manager: every hook reaches the provider.
    assert _drive(mgr, _ORDINARY, "ordinary") == ("recalled", "checkpoint")
    mgr.on_session_end([{"role": "user", "content": "ordinary"}])
    assert [c[0] for c in provider.calls] == [
        "on_turn_start", "prefetch", "sync_turn", "queue_prefetch", "on_pre_compress",
        "on_memory_write", "on_delegation", "on_session_end"]
    assert all(store is _STORE for store, _ in marker)

    # A failing lookup blocks; an unbound manager (no store) never asks and stays open.
    provider.calls.clear()
    mgr.on_session_switch("sess-broken")
    provider.calls.clear()
    assert _drive(mgr, "sess-broken", "x") == ("", "")
    assert provider.calls == []
    unbound = MemoryManager()
    unbound.add_provider(_RecordingProvider())
    unbound.initialize_all(_MEETING)
    asked = len(marker)
    assert unbound.prefetch_all("q", session_id=_MEETING) == "recalled"
    assert len(marker) == asked


@pytest.mark.parametrize("session_id, explicit, runs", [
    (_MEETING, False, False), (_MEETING, True, True), (_ORDINARY, False, False)])
def test_background_review_skips_meeting_sessions_at_spawn_and_run(marker, monkeypatch, session_id, explicit, runs):
    import agent.background_review as br
    from agent.turn_finalizer import _mirror_turn_to_memory

    ran, spawned = [], []
    monkeypatch.setattr(br, "_run_review_in_thread", lambda *a, **k: ran.append(k))
    agent = SimpleNamespace(session_id=session_id, _session_db=_STORE, persistence=None,
                            _sync_external_memory_for_turn=lambda **k: None,
                            _spawn_background_review=lambda **k: spawned.append(k))

    _mirror_turn_to_memory(agent, original_user_message="hi", final_response="ok", interrupted=False,
                           messages=[], review_memory=True, review_skills=True, vetoed=False)
    assert bool(spawned) is (session_id == _ORDINARY)

    # Queued review: the agent rotated away before it ran. Only trusted /refine still runs; an automatic
    # review never feeds the old session's snapshot to a fork bound to the new one.
    target, _ = br.spawn_background_review_thread(agent, [], review_memory=True, review_skills=True,
                                                  task_cfg={}, explicit=explicit)
    agent.session_id = "sess-later"
    target()
    assert bool(ran) is runs
