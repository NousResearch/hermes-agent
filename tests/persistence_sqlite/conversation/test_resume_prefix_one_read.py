"""The resume read carries the ancestor display prefix from its own lineage read: equal to the separate
``ancestor_display_prefix`` read for a compression lineage, a /branch fork, a plain and a missing session,
and the lineage is fetched once. A separate decode keeps the prefix independent of display history."""
import pytest

from persistence.sqlite.conversation._store import messages as M
from persistence.sqlite.conversation._store.sessions import create_session, end_session


@pytest.fixture
def store(backend, scope_a):
    return backend.open(scope_a)


def _seed(db):
    prev = None
    for i in range(3):
        sid = f"seg-{i}"
        create_session(db, session_id=sid, source="tui", **({"parent_session_id": prev} if prev else {}))
        M.append_messages_batch(db, sid, [
            {"role": "user", "content": [{"type": "text", "text": f"{sid} q"},
                                         {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]},
            {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function",
                                                                "function": {"name": "terminal", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": f"c{i}", "content": f"out {i}"},
            {"role": "assistant", "content": f"{sid} a", "reasoning": "r"}])
        if i == 1:
            M.archive_and_compact(db, sid, [{"role": "user", "content": "[CONTEXT COMPACTION] s"},
                                            *M.get_messages_as_conversation(db, sid)[-2:]])
        if i < 2:
            end_session(db, sid, "compression")
        prev = sid
    create_session(db, session_id="fork", source="tui", parent_session_id="seg-2", model_config={"_branched_from": "seg-2"})
    M.append_messages_batch(db, "fork", [{"role": "user", "content": "f"}, {"role": "assistant", "content": "g"}])
    create_session(db, session_id="plain", source="tui")
    M.append_messages_batch(db, "plain", [{"role": "user", "content": "p"}])


@pytest.mark.parametrize("target", ["seg-2", "seg-1", "fork", "plain", "nope"])
def test_resume_read_carries_the_separate_prefix_read(store, target):
    _seed(store.holder())
    resume = store.messages.read_resume_conversations(target, with_ancestor_prefix=True)
    assert resume.ancestor_prefix == store.lineage.ancestor_display_prefix(target)
    if target == "seg-2":
        assert len(resume.ancestor_prefix) > 0
        # Editing the prefix for presentation must not change the displayed history.
        first = resume.ancestor_prefix[0].as_openai_message()["content"]
        first[0]["text"] = "changed"
        assert resume.display[0].as_openai_message()["content"][0]["text"] == "seg-0 q"


def test_prefix_is_opt_in_so_callers_that_discard_it_pay_nothing(store, monkeypatch):
    """Classic CLI resume and /branch read only model/display: no prefix, no extra decode pass."""
    _seed(store.holder())
    decodes = []
    real = M._rows_to_conversation
    monkeypatch.setattr(M, "_rows_to_conversation", lambda *a, **k: decodes.append(1) or real(*a, **k))
    plain = store.messages.read_resume_conversations("seg-2")
    assert plain.ancestor_prefix is None and len(decodes) == 2
    full = store.messages.read_resume_conversations("seg-2", with_ancestor_prefix=True)
    assert (full.model, full.display) == (plain.model, plain.display) and full.ancestor_prefix


def test_deeply_nested_stored_ancestor_payload_reads_into_the_prefix(store):
    """A stored assistant ancestor with deeply nested reasoning_details (the writer and the separate read accept it)
    reaches the one-read prefix intact instead of raising RecursionError."""
    db = store.holder()
    nested: list = ["leaf"]
    for _ in range(540):
        nested = [nested]
    create_session(db, session_id="deep-0", source="tui")
    M.append_messages_batch(db, "deep-0", [{"role": "user", "content": "q"}, {
        "role": "assistant", "content": "a", "reasoning_details": [{"type": "reasoning.text", "text": "t", "x": nested}]}])
    end_session(db, "deep-0", "compression")
    create_session(db, session_id="deep-1", source="tui", parent_session_id="deep-0")
    M.append_messages_batch(db, "deep-1", [{"role": "user", "content": "q2"}])
    resume = store.messages.read_resume_conversations("deep-1", with_ancestor_prefix=True)
    assert resume.ancestor_prefix == store.lineage.ancestor_display_prefix("deep-1")
    assert resume.ancestor_prefix[1].as_openai_message()["reasoning_details"][0]["x"] == nested


def test_resume_history_read_fetches_the_lineage_once(store, monkeypatch):
    """tui_gateway.resume.read_history (session.resume cold/eager) reads the lineage rows once."""
    from tui_gateway.resume import read_history
    _seed(store.holder())
    calls = []
    real = M._fetch_conversation_rows
    monkeypatch.setattr(M, "_fetch_conversation_rows", lambda *a, **k: calls.append(1) or real(*a, **k))
    model, display, prefix = read_history(store, "seg-2", omit_messages=False)
    assert model and display and prefix
    assert len(calls) == 1
