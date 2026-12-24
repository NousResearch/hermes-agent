"""Discovery lists user messages in send order, counts what it leaves out, and scroll continues from there."""
import json
import pytest
from hermes_constants import get_hermes_home
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.registry import registry
import tools.session_search_tool as sst
OK = {"role": "assistant", "content": "ok"}
PAD = "\nRequirement line." * 400
@pytest.fixture
def db():
    with open_persistence(profile_scope(home=get_hermes_home()), eager=True) as handle: yield handle
def u(x): return {"role": "user", "content": x}
def call(**a): return json.loads(registry.get_entry("session_search").handler(a))
def listed(**a): return call(**{"query": "zebrahost", **a})["results"][0]["user_messages_in_order"]["messages"]
def test_scroll_keeps_the_middle_of_a_correction_and_resumes_at_first_omission(db):
    seed_session(db, "s", "cli")
    anchor, _ = seed_messages(db, "s", u("Set up zebrahost."), OK)
    correction = "before " * 90 + "Keep port 9090 instead." + " after" * 120
    seed_messages(db, "s", u(correction), OK)
    for i in range(6):
        seed_messages(db, "s", u(f"Part {i}. " + "x" * 2200), OK)
    def page(mid):
        return call(session_id="s", around_message_id=mid, window=1)["user_messages_in_order"]["messages"]
    rows = page(anchor)
    assert rows[1]["content"] == correction
    assert "chars omitted" in rows[2]["content"]
    assert rows[-1]["not_shown"] == 3
    assert page(rows[-1]["first_id"])[0]["content"].startswith("Part 3.")


def test_a_request_sent_twice_is_listed_twice_in_order(db):
    seed_session(db, "s", "cli")
    for t in ("Set up zebrahost, port 8443.", "Cancel that.", "Set up zebrahost, port 8443."): seed_messages(db, "s", u(t), OK)
    assert [m["content"] for m in listed()] == ["Set up zebrahost, port 8443.", "Cancel that.", "Set up zebrahost, port 8443."]
def test_every_later_user_message_is_shown_or_counted_and_reachable(db):
    seed_session(db, "s", "cli"); seed_messages(db, "s", u("Set up zebrahost."), OK)
    for i in range(40): seed_messages(db, "s", u(f"part {i}"), *[OK] * 3)
    got, l = [], listed()
    for _ in range(9):
        got += [m["content"] for m in l if "id" in m]; gap = l[-1]
        if "not_shown" not in gap: break
        assert len(got) + gap["not_shown"] == 41
        l = call(session_id="s", around_message_id=gap["first_id"], window=1)["user_messages_in_order"]["messages"]
    assert got == ["Set up zebrahost.", *(f"part {i}" for i in range(40))]
def test_many_matches_stay_bounded_and_the_rest_is_counted(db):
    seed_session(db, "s", "cli")
    for i in range(30): seed_messages(db, "s", u(f"zebrahost {i}" + PAD), OK)
    o = call(query="zebrahost")["results"][0]["user_messages_in_order"]
    assert o["earlier_matches_not_shown"] == 26 and len(json.dumps(o)) < 12000
def test_keys_are_redacted_before_the_cut(db):
    k = "sk-proj-" + "Ab3dEf6hJk" * 5; seed_session(db, "s", "cli")
    seed_messages(db, "s", u("zebrahost" + " x" * 285 + " " + k + PAD), OK, u("note" + " y" * 90 + " " + k + PAD), OK)
    d = json.dumps(listed()); assert k[10:26] not in d and k[-16:] not in d and "chars omitted" in d
def test_undone_messages_are_neither_listed_nor_counted(db):
    seed_session(db, "s", "cli"); seed_messages(db, "s", u("Set up zebrahost."), OK, u("undone secret plan"), OK)
    db.messages.rewind_user_turn("s", 1); seed_messages(db, "s", u("kept"), OK)
    assert [m.get("content") for m in listed()] == ["Set up zebrahost.", "kept"]
def test_a_date_sorted_search_lists_nothing(db):
    seed_session(db, "s", "cli"); seed_messages(db, "s", u("zebrahost"), OK)
    assert "user_messages_in_order" not in call(query="zebrahost", sort="newest")["results"][0]
def shift(sid, keep):
    """What compaction does to rows: archive all, store the last *keep* again under new ids with the same uid and time."""
    import sqlite3
    c = sqlite3.connect(get_hermes_home() / "state.db"); cols = [r[1] for r in c.execute("PRAGMA table_info(messages)") if r[1] not in ("id", "display_order")]; k = ",".join(cols)
    ids = [r[0] for r in c.execute("SELECT id FROM messages WHERE session_id=? AND active=1 ORDER BY id DESC LIMIT ?", (sid, keep))][::-1]
    c.execute("UPDATE messages SET active=0, compacted=1 WHERE session_id=? AND active=1", (sid,))
    for i in ids: c.execute(f"INSERT INTO messages({k}) SELECT {','.join('1' if x == 'active' else '0' if x == 'compacted' else x for x in cols)} FROM messages WHERE id=?", (i,))
    c.commit(); c.close()
def own(**a): return json.loads(registry.get_entry("session_search").handler({"query": "zebrahost", **a}, current_session_id="s"))["results"][0]["user_messages_in_order"]["messages"]
def test_messages_still_in_context_are_named_and_the_question_is_not_counted(db):
    seed_session(db, "s", "cli"); seed_messages(db, "s", u("Set up zebrahost."), OK, u("part 1"), OK, u("part 2"), OK, u("part 3"), OK); shift("s", 4)
    seed_messages(db, "s", u("Which port should it use?"))
    assert [m.get("content") or m for m in own()] == ["Set up zebrahost.", "part 1", {"already_in_your_context": 2, "first": "part 2", "last": "part 3"}]
def test_a_page_id_still_works_after_two_more_compactions(db):
    seed_session(db, "s", "cli"); seed_messages(db, "s", u("Set up zebrahost."), OK)
    for i in range(40): seed_messages(db, "s", u(f"part {i}"), OK)
    shift("s", 40); gap = next(m for m in listed() if "not_shown" in m); shift("s", 30); shift("s", 10)
    got = call(session_id="s", around_message_id=gap["first_id"], window=1)["user_messages_in_order"]["messages"]
    assert got[0]["content"] == f"part {40 - gap['not_shown']}" and sum(m.get("not_shown", 1) for m in got) == gap["not_shown"]
def test_a_match_late_in_a_long_chat_is_listed_without_reading_from_the_start(db, monkeypatch):
    monkeypatch.setattr(sst, "_ORDER_PAGE", 5, raising=False); seed_session(db, "s", "cli")
    for i in range(30): seed_messages(db, "s", u(f"part {i}"), OK)
    seed_messages(db, "s", u("Set up zebrahost."), OK, u("Cancel that."), OK)
    assert [m["content"] for m in listed()] == ["Set up zebrahost.", "Cancel that."]
