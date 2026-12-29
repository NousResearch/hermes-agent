"""The top match lists the prompts that follow it past its window: a correction need not repeat the words that matched."""
import json

from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import ConversationRequest, NewMessage
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.session_search_tool import session_search

OK = {"role": "assistant", "content": "ok"}


def _user(text):
    return {"role": "user", "content": text}


def test_first_match_lists_the_prompts_its_window_and_bookends_miss(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as db:
        def top(**args):
            return json.loads(session_search(persistence=db, **{"query": "zebrahost", "current_session_id": "asking", **args}))["results"][0]

        def listed(entry):
            return [m["content"] for m in entry.get("later_user_messages", ())]

        key = "sk-proj-" + "Ab3dEf6hJk" * 5
        parts = [f"part {i}" for i in range(12)]
        parts[4], parts[5] = "Actually, 9090.", "x " * 130 + key
        seed_session(db, "s", "cli", title="Ports")
        seed_messages(db, "s", *(m for text in ["Set up zebrahost on 8080.", *parts] for m in (_user(text), OK)))
        found = top()
        # The window shows parts 0 and 1, the bookends part 11.
        assert [text[:15] for text in listed(found)] == [*parts[2:5], parts[5][:15], *parts[6:10]]
        assert key[10:26] not in json.dumps(found) and len(listed(found)[3]) <= 301
        around = json.loads(session_search(persistence=db, session_id="s", around_message_id=found["later_user_messages_continue_at"]))
        assert next(m["content"] for m in around["messages"] if m.get("anchor")) == "part 10"
        assert "later_user_messages" not in around
        assert not any(listed(top(**other)) for other in ({"sort": "newest"}, {"query": "Ports"}, {"session_id": "s"}))

        # Prompts still in the asking session's own live transcript are not repeated; the archived ones before them are.
        live = [m.as_openai_message() for m in db.messages.read_conversation("s", ConversationRequest(include_row_ids=True))]
        db.messages.compact("s", [NewMessage.from_live(m) for m in (_user("[CONTEXT COMPACTION] summary"), *live[14:])], carried_tail_count=12)
        assert [text[:15] for text in listed(top(current_session_id="s"))] == [*parts[2:5], parts[5][:15]]

        # `before` bounds the session's start: a continuation that started later stays out.
        db.lineage.publish_compression_child("s", CompressionChild("later", "cli"), [NewMessage.from_live(OK)], require_compression_lease=False)
        seed_messages(db, "later", _user("Use 7070 from now on."), OK)
        raw_holder(db)._execute_write(lambda conn: conn.execute("UPDATE sessions SET started_at = CASE id WHEN 's' THEN 1767225600 ELSE 1769904000 END"))
        bounded = top(before="2026-01-15")
        assert listed(bounded) and "Use 7070" not in json.dumps(bounded)
