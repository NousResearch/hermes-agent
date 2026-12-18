"""The resume read carries the ancestor display prefix from its own lineage read: equal to the separate
``ancestor_display_prefix`` read for a compression lineage, a /branch fork, a plain and a missing session,
and the lineage is fetched and decoded once."""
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
    resume = store.messages.read_resume_conversations(target)
    assert resume.ancestor_prefix == store.lineage.ancestor_display_prefix(target)
    if target == "seg-2":
        assert len(resume.ancestor_prefix) > 0
        # Editing the prefix for presentation must not change the displayed history.
        first = resume.ancestor_prefix[0].as_openai_message()["content"]
        first[0]["text"] = "changed"
        assert resume.display[0].as_openai_message()["content"][0]["text"] == "seg-0 q"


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
