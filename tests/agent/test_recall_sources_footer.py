"""A reply records which recalled records were supplied to it, privately, and never ships them outward."""

from agent.memory_manager import MemoryManager
from agent.memory_provider import RecallEvidence, RecallStatus
from agent.message_metadata import RECALL_SOURCES, strip_private_display_metadata
from agent.turn_finalizer import _stamp_turn_recall_sources
from tests.agent.test_memory_provider import FakeMemoryProvider


class _NotesProvider(FakeMemoryProvider):
    """Three openable notes and one item without a handle; access to a note can be revoked later."""

    def __init__(self):
        super().__init__("notes")
        self.notes = {"n1": "Allergic to peanuts", "n2": "Prefers metric units", "n3": "Sister is Ana"}

    def prefetch_evidence(self, query, *, session_id=""):
        items = [RecallEvidence(text, recorded_at=f"2026-11-0{i + 1}", source="Notes", ref=ref)
                 for i, (ref, text) in enumerate(self.notes.items())]
        return items + [RecallEvidence("Summary without a record handle")]

    def open_recall_source(self, ref):
        text = self.notes.get(ref)
        return RecallEvidence(text, source="Notes", ref=ref) if text else None


class _OpaqueProvider(FakeMemoryProvider):
    def prefetch(self, query, *, session_id=""):
        return "a synthesized answer"

    def recall_status(self):
        return RecallStatus(provider_label="Opaque", count=4)


def test_reply_footer_lists_supplied_records_opens_them_live_and_counts_opaque_ones():
    notes = _NotesProvider()
    mgr = MemoryManager()
    mgr.add_provider(notes)
    assert mgr.prefetch_all("what should I cook for my sister?", session_id="s")

    sources = mgr.recall_sources()
    assert [row["ref"] for row in sources["items"]] == ["n1", "n2", "n3"]
    assert sources["items"][0] == {"provider": "notes", "source": "Notes", "recorded_at": "2026-11-01", "ref": "n1"}
    # The receipt names records; it never copies what they say.
    assert "peanuts" not in repr(sources)
    # An item, or a whole provider, that cannot name its records reports how many, nothing else.
    assert sources["opaque"] == [{"provider": "notes", "count": 1}]
    opaque_mgr = MemoryManager()
    opaque_mgr.add_provider(_OpaqueProvider("opaque"))
    assert opaque_mgr.prefetch_all("what should I cook?", session_id="s")
    assert opaque_mgr.recall_sources() == {"items": [], "opaque": [{"provider": "Opaque", "count": 4}]}

    assert mgr.open_recall_source("notes", "n1").text == "Allergic to peanuts"
    del notes.notes["n2"]  # deleted or no longer shared: checked when opened, not when recalled
    assert mgr.open_recall_source("notes", "n2") is None
    assert mgr.open_recall_source("missing-provider", "n1") is None


def test_receipt_rides_the_reply_row_and_is_stripped_from_exports():
    class _Agent:
        _turn_recall_sources = {"items": [{"provider": "notes", "source": "Notes", "recorded_at": None,
                                           "ref": "n1"}], "opaque": []}

    agent = _Agent()
    earlier_reply = {"role": "assistant", "content": "earlier"}
    messages = [earlier_reply, {"role": "user", "content": "q"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c"}]},
                {"role": "tool", "content": "r", "tool_call_id": "c"},
                {"role": "assistant", "content": "the answer", "display_metadata": {"reasoning_tokens": 7}}]
    _stamp_turn_recall_sources(agent, messages)

    reply = messages[-1]
    assert reply["display_metadata"][RECALL_SOURCES]["items"][0]["ref"] == "n1"
    assert reply["display_metadata"]["reasoning_tokens"] == 7
    assert "display_metadata" not in earlier_reply and "display_metadata" not in messages[2]
    assert agent._turn_recall_sources == {}  # never carried onto the next turn's reply

    exported = strip_private_display_metadata(reply)
    assert RECALL_SOURCES not in exported["display_metadata"]
    assert exported["display_metadata"] == {"reasoning_tokens": 7} and exported["content"] == "the answer"
    assert strip_private_display_metadata({"role": "assistant", "display_metadata": {RECALL_SOURCES: {}}}
                                          )["display_metadata"] is None
