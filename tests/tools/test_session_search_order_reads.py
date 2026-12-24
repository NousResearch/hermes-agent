"""Listing user messages in order takes a number of store reads that does not grow with the chat: each listed row's session and
live state come with the timeline read, never from a lookup per message."""
import collections
import json
import pytest
from hermes_constants import get_hermes_home
from persistence.conversation.sessions import SessionLineageKind
from persistence_assembly import open_persistence, profile_scope
from session_rules.turns import STEER_DISPLAY_KIND, STEER_MARKER_CLOSE, STEER_MARKER_OPEN
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.tools.test_session_search_read_counts import _Counting
from tools.session_search_tool import session_search
OK = {"role": "assistant", "content": "ok"}


@pytest.fixture
def db():
    with open_persistence(profile_scope(home=get_hermes_home()), eager=True) as handle:
        yield handle


def _chat(db, shape, n):
    """A chat of *n* later messages. rotated: compacted into a child session; branch: rotated, and a branch of the child asks."""
    a, b, c = (f"{shape}{n}{x}" for x in "abc")
    word = f"zebra{shape}{n}"
    parts = [{"role": "user", "content": f"part {i}"} for i in range(n)]
    seed_session(db, a, "cli")
    if shape == "single":
        seed_messages(db, a, {"role": "user", "content": f"Set up {word}."}, *(m for p in parts for m in (p, OK)))
        return word, None, [f"part {i}" for i in range(n)]
    seed_messages(db, a, {"role": "user", "content": f"Set up {word}."}, OK, *parts[:n // 2])
    seed_session(db, b, "cli", parent_session_id=a)
    seed_messages(db, b, *parts[n // 2:], OK)
    raw_holder(db)._execute_write(lambda x: x.execute("UPDATE sessions SET end_reason='compression' WHERE id=?", (a,)))
    if shape == "rotated":
        return word, None, [f"part {i}" for i in range(n)]
    seed_session(db, c, "cli", parent_session_id=b)
    return word, c, [f"part {i}" for i in range(n // 2)]


def test_distant_matches_do_not_read_the_whole_transcript(db):
    word, current, _ = _chat(db, "single", 510)
    seed_messages(db, "single510a", {"role": "user", "content": f"Move {word}."}, OK)
    listed, calls = _search(db, word, current)
    assert any(m.get("content") == f"Move {word}." for m in listed)
    assert not sum(n for (_, verb, _), n in calls.items() if verb == "read_transcript")


@pytest.mark.parametrize("sidecar", [False, True])
def test_brief_steer_respects_timeline_visibility(db, sidecar):
    word, current, _ = _chat(db, "single", 10)
    steer = f"{STEER_MARKER_OPEN}\nActually use port 9090.\n{STEER_MARKER_CLOSE}"
    row = {"role": "user", "content": steer, "display_kind": STEER_DISPLAY_KIND}
    if sidecar:
        row.update(content="Continue setting up the host.", api_content=steer)
    seed_messages(db, "single10a", row, OK)
    listed, _ = _search(db, word, current)
    if sidecar:
        # Legacy prompt duplicates are deliberately excluded by the timeline (#132165).
        assert len(listed) == 11 and listed[-1]["content"] == "part 9"
    else:
        assert listed[-1]["content"] == "Actually use port 9090."


def test_reset_matches_do_not_reread_previous_transcripts(db):
    seed_session(db, "archive", "cli")
    for i in range(12):
        seed_messages(db, "archive", {"role": "user", "content": f"Please check the build for module {i}"}, OK)
    db.sessions.end("archive", "session_reset")
    seed_session(db, "fresh", "cli", parent_session_id="archive", lineage_kind=SessionLineageKind.RESET)
    seed_messages(db, "fresh", {"role": "user", "content": "build test"}, OK)
    listed, calls = _search(db, "build OR test", None)
    assert [m["content"] for m in listed if "id" in m] == ["build test"]
    assert not sum(n for (_, verb, _), n in calls.items() if verb == "read_transcript")


def _search(db, word, current):
    calls = collections.Counter()
    out = json.loads(session_search(query=word, current_session_id=current, persistence=_Counting(db, calls)))
    return out["results"][0]["user_messages_in_order"]["messages"], calls


@pytest.mark.parametrize("shape", ["single", "rotated", "branch"])
def test_reads_do_not_grow_with_the_chat(db, shape):
    def reads(n):
        listed, calls = _search(db, *_chat(db, shape, n)[:2])
        assert sum("id" in m for m in listed) == 25  # the match, 8 after it, 16 short lines: equal work both times
        by_verb = collections.Counter()
        for (_, verb, _), k in calls.items():
            by_verb[verb] += k
        return by_verb
    small, large = reads(80), reads(320)
    assert small == large
    # The asking lineage's own hit may be checked once; nothing is looked up for the listed messages.
    assert large["message_storage_state"] <= (1 if shape == "branch" else 0)


@pytest.mark.parametrize("shape", ["single", "rotated", "branch"])
def test_every_listed_message_is_read_from_the_session_that_stores_it(db, shape):
    word, current, later = _chat(db, shape, 12)
    listed, _ = _search(db, word, current)
    assert [m["content"] for m in listed if "id" in m] == [f"Set up {word}.", *later]
    held = [m for m in listed if "already_in_your_context" in m]
    assert held == ([{"already_in_your_context": 6, "first": "part 6", "last": "part 11"}] if shape == "branch" else [])
