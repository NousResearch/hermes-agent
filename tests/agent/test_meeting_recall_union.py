"""WORK-043 end to end, no stand-ins: a meeting tool call marks its session in the profile's real store, after
which session search and automatic memory withhold it from an unrelated chat while direct access stays open."""

import json
import re

import pytest

from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.calls import handle_function_call
from tools.registry import registry
from tools.session_search_tool import session_search

TRANSCRIPT = "Alice: we raise tier two pricing by forty percent on Friday"


class _Provider(MemoryProvider):
    def __init__(self):
        self.synced = []

    name = "union-recording"

    def is_available(self):
        return True

    def initialize(self, session_id, **kwargs):
        pass

    def get_tool_schemas(self):
        return []

    def prefetch(self, query, *, session_id=""):
        return f"recalled for {session_id}"

    def sync_turn(self, user_content, assistant_content, *, session_id="", **kwargs):
        self.synced.append((session_id, user_content))


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    registry.register(name="meet_transcript", toolset="w43-union", handler=lambda args, **kw: json.dumps(
        {"transcript": TRANSCRIPT}), schema={"name": "meet_transcript", "description": "t",
                                            "parameters": {"type": "object", "properties": {}}})
    yield home
    registry.deregister("meet_transcript")


@pytest.mark.parametrize("policy", [None, "same_meeting"])
def test_meeting_recall_off_across_ingestion_search_and_memory(home, policy):
    if policy:  # same_meeting widens only same-tag sessions: an unrelated chat stays withheld either way
        (home / "config.yaml").write_text(f"meetings:\n  recall: {policy}\n", encoding="utf-8")
    with open_persistence(profile_scope()) as store:
        for sid in ("s_meet", "s_plain", "s_asker"):
            seed_session(store, sid, "cli", title={"s_meet": "pricing sync"}.get(sid))
        seed_messages(store, "s_plain", {"role": "user", "content": "pricing for tomato seeds"})

        # Ingestion: the real tool path tags s_meet before the transcript is served into it.
        served = json.loads(handle_function_call("meet_transcript", {"meeting_id": "forged"}, session_id="s_meet"))
        assert served == {"transcript": TRANSCRIPT}
        seed_messages(store, "s_meet", {"role": "tool", "content": TRANSCRIPT, "tool_call_id": "c1"},
                      {"role": "assistant", "content": "Decision: tier two pricing up forty percent"})
        from agent.meeting_recall import is_meeting
        assert is_meeting(store, "s_meet") and not is_meeting(store, "s_plain")

        # Search: keyword, title and browse from an unrelated chat never surface the meeting.
        for kw in ({"query": "pricing"}, {"query": "forty percent"}, {"query": "pricing sync"}, {}):
            out = json.loads(session_search(persistence=store, current_session_id="s_asker", detail="full", **kw))
            dumped = json.dumps({k: v for k, v in out.items() if k not in ("query", "relaxed_from")})
            assert out["success"] is True and not re.search(r"\bs_meet\b", dumped) and "forty" not in dumped, (kw, dumped)
        hits = json.loads(session_search(persistence=store, current_session_id="s_asker", query="pricing"))
        assert [r["session_id"] for r in hits["results"]] == ["s_plain"]

        # Direct, authorized access by id stays open.
        direct = json.loads(session_search(persistence=store, current_session_id="s_asker", session_id="s_meet"))
        assert "forty percent" in json.dumps(direct)

        # The meeting's own compression continuation is the same conversation: it still finds its predecessor.
        assert store.coordination.try_acquire_compression_lock(session_id="s_meet", holder="t")
        try:
            store.lineage.publish_compression_child(
                "s_meet", CompressionChild(session_id="s_meet2", source="cli"),
                [NewMessage.from_live({"role": "user", "content": "summary of the call"})], compression_lock_holder="t")
        finally:
            store.coordination.release_compression_lock(session_id="s_meet", holder="t")
        own = json.loads(session_search(persistence=store, current_session_id="s_meet2", query="forty percent"))
        assert [r["session_id"] for r in own["results"]] == ["s_meet"], own

        # Memory: the same store gates every automatic provider hook for the meeting session only.
        provider, mgr = _Provider(), MemoryManager()
        mgr.add_provider(provider)
        mgr.bind_session_store(store)
        mgr.initialize_all("s_meet")
        assert mgr.prefetch_all("pricing", session_id="s_meet") == ""
        mgr.sync_all("pricing decision?", "forty percent", session_id="s_meet")
        mgr.on_session_switch("s_plain")
        assert "s_plain" in mgr.prefetch_all("pricing", session_id="s_plain")
        mgr.sync_all("tomatoes", "ok", session_id="s_plain")
        mgr.flush_pending(timeout=5)
        assert provider.synced == [("s_plain", "tomatoes")]
