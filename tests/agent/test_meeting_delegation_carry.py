"""A meeting-tagged subagent's summary makes the receiving parent meeting-tagged (WORK-043), over a real store.

The parent holds the child's content once the summary arrives, so the child's tag is copied onto the parent before
the summary is persisted, noted to memory or handed to hooks, and it stays after the child row is removed. A carry
the store cannot complete withholds the summary. Ordinary children change nothing.
"""

from types import SimpleNamespace

from agent import meeting_recall
from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider
from agent.subagents.results import _finalize_child_results
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope


class _Provider(MemoryProvider):
    def __init__(self):
        self.notes = []

    @property
    def name(self):
        return "recording"

    def is_available(self):
        return True

    def initialize(self, session_id, **kwargs):
        pass

    def get_tool_schemas(self):
        return []

    def on_delegation(self, task, result, *, child_session_id="", **kwargs):
        self.notes.append(result)


def _parent(db, provider):
    mgr = MemoryManager()
    mgr.add_provider(provider)
    mgr.bind_session_store(db)
    mgr.initialize_all("parent")
    return SimpleNamespace(session_id="parent", _session_db=db, _memory_manager=mgr)


def _deliver(parent, child_sid, summary, **extra):
    entry = {"task_index": 0, "status": "completed", "summary": summary, **extra}
    _finalize_child_results([entry], [{"goal": "g"}], [(0, {"goal": "g"}, SimpleNamespace(session_id=child_sid))],
                            parent)
    return entry


def test_tagged_child_summary_tags_the_untagged_parent_before_memory_and_survives_child_removal(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    with open_persistence(profile_scope(home=home)) as db:
        for sid, parent in (("parent", None), ("plain", "parent"), ("meet", "parent"), ("other", None)):
            db.sessions.create(NewSession(session_id=sid, source="cli", parent_session_id=parent))
        meeting_recall.mark_meeting(db, "meet", meeting_id="board", workspace="acme")
        provider = _Provider()
        parent = _parent(db, provider)

        # Ordinary control: an untagged child leaves the parent untagged and its note reaches memory.
        assert _deliver(parent, "plain", "ORDINARY_RESULT")["summary"] == "ORDINARY_RESULT"
        assert provider.notes == ["ORDINARY_RESULT"]
        assert not meeting_recall.is_meeting(db, "parent")

        assert _deliver(parent, "meet", "MEETING_DECISION")["summary"] == "MEETING_DECISION"
        assert provider.notes == ["ORDINARY_RESULT"]  # the meeting summary reached no provider
        assert meeting_recall.is_meeting(db, "parent")
        assert not meeting_recall.can_recall(db, "parent", current_session_id="other")  # unrelated chat

        assert "meet" in db.sessions.delete("meet", media_root=str(home / "media"))
        assert meeting_recall.is_meeting(db, "parent")  # the parent owns its copy


def test_carry_the_store_cannot_complete_withholds_the_summary_everywhere(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    with open_persistence(profile_scope(home=home)) as db:
        for sid, parent in (("parent", None), ("meet", "parent")):
            db.sessions.create(NewSession(session_id=sid, source="cli", parent_session_id=parent))
        meeting_recall.mark_meeting(db, "meet", meeting_id="board", workspace="acme")
        provider = _Provider()
        parent = _parent(db, provider)

        class _ReadOnly:
            """The real store whose tag writes fail (read-only, disk full, owner gone)."""

            def __getattr__(self, name):
                return getattr(db, name)

            @property
            def state_meta(self):
                real = db.state_meta

                def refuse(key, value):
                    raise OSError("attempt to write a readonly database")

                return SimpleNamespace(list_prefix=real.list_prefix, set=refuse)

        parent._session_db = _ReadOnly()
        parent._memory_manager.bind_session_store(parent._session_db)
        entry = _deliver(
            parent, "meet", "MEETING_DECISION", schema_errors=["MEETING_DECISION rejected"],
            unread_completions=[{"output_tail": "MEETING_DECISION"}], error="MEETING_DECISION",
            _child_cost_usd=0.25, cost_usd=0.25,
        )
        assert "MEETING_DECISION" not in str(entry)
        assert entry["status"] == "failed" and "withheld" in entry["summary"]
        assert parent.session_estimated_cost_usd == entry["cost_usd"] == 0.25
        # A direct on_delegation call with the child id fails closed the same way.
        parent._memory_manager.on_delegation("g", "MEETING_DECISION", child_session_id="meet")
        assert provider.notes == []
        assert not meeting_recall.is_meeting(db, "parent")
