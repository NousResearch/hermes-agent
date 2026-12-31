"""The warm fork seed through the real persistence interface on a temp HERMES_HOME store: the composed request is
prefix + goal, the seed read writes nothing, a U2 tail yields a seed ending on the hidden interrupted closure row
with no unanswered tool call, a U1 tail is copied verbatim and carries the replay-projected orphan notice once the
request path's repair pass runs, the seed dicts are fresh objects, and the gate is strict."""

from dataclasses import asdict
import hashlib
import json
from types import SimpleNamespace

from agent.subagents.fork_seed import compose_warm_request, read_fork_seed, warm_fork_gate
from persistence import SessionId
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from session_rules.recovery import is_projected_orphan
from session_rules.turns import _DB_PERSISTED_MARKER, repair_message_sequence

PARENT, U1_PARENT = SessionId("parent"), SessionId("parent-u1")


def _call(cid, name):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": "{}"}}


def _turn(n):
    return [NewMessage(role="user", content=f"prompt {n}", timestamp=float(n)),
            NewMessage(role="assistant", content=f"reply {n}", timestamp=float(n) + 0.5)]


def _rows_digest(db, sid):
    rows = [(r.id, asdict(r)) for r in db.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.ALL))]
    return len(rows), hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest()


def _unanswered(messages):
    answered = {m.get("tool_call_id") for m in messages if m.get("role") == "tool"}
    return [call.get("id") for m in messages if m.get("role") == "assistant" for call in (m.get("tool_calls") or ())
            if call.get("id") not in answered]


def _store(tmp_path):
    db = open_persistence(profile_scope(home=tmp_path), eager=True)
    db.sessions.create(NewSession(session_id=PARENT, source="cli", model="m", system_prompt="p"))
    for n in (1, 2):
        db.messages.append_batch(PARENT, _turn(n))
    # U2 tail: the assistant calls write_file, the tool answers, the assistant's continuation never arrived.
    db.messages.append_batch(PARENT, [
        NewMessage(role="assistant", content="", tool_calls=(_call("c1", "write_file"),), timestamp=3.0),
        NewMessage(role="tool", content=json.dumps({"ok": True}), tool_call_id="c1", tool_name="write_file", timestamp=3.5),
    ])
    db.sessions.create(NewSession(session_id=U1_PARENT, source="cli", model="m", system_prompt="p"))
    for n in (1, 2):
        db.messages.append_batch(U1_PARENT, _turn(n))
    # U1 tail: the assistant calls write_file and no result was ever written.
    db.messages.append_batch(U1_PARENT, [NewMessage(role="assistant", content="", tool_calls=(_call("c9", "write_file"),), timestamp=3.0)])
    return db


def _parent(db, sid):
    return SimpleNamespace(persistence=db, session_id=sid)


def test_composed_request_is_prefix_plus_goal(tmp_path):
    db = _store(tmp_path)
    seed = read_fork_seed(_parent(db, PARENT), after_turn=1)          # boundary: after_turn=1, a completed turn
    assert [m["role"] for m in seed] == ["user", "assistant"]
    request = compose_warm_request(seed, "audit the config")
    assert [m["role"] for m in request] == ["user", "assistant", "user"]
    assert request[-1] == {"role": "user", "content": "audit the config"}
    assert request[:2] == seed
    request[0]["content"] = "mutated"
    assert seed[0]["content"] == "prompt 1"                            # the composed rows are fresh copies
    db.close()


def test_seed_read_writes_nothing(tmp_path):
    db = _store(tmp_path)
    before = (_rows_digest(db, PARENT), _rows_digest(db, U1_PARENT))
    parent = _parent(db, PARENT)
    rows = db.messages.read_transcript(PARENT, TranscriptRead(view=TranscriptView.ALL))
    read_fork_seed(parent)                                            # boundary: the parent's current tail
    read_fork_seed(parent, after_turn=1)                              # boundary: after_turn=1
    read_fork_seed(parent, through_row_id=rows[1].id)                # boundary: through_row_id on a plain assistant row
    read_fork_seed(parent, through_row_id=rows[4].id)                # boundary: through_row_id on the assistant that carries tool rows
    read_fork_seed(_parent(db, U1_PARENT))
    assert (_rows_digest(db, PARENT), _rows_digest(db, U1_PARENT)) == before
    db.close()


def test_boundaries_follow_the_verb_attachment_rule(tmp_path):
    db = _store(tmp_path)
    parent = _parent(db, PARENT)
    rows = db.messages.read_transcript(PARENT, TranscriptRead(view=TranscriptView.ALL))
    assert len(read_fork_seed(parent, after_turn=2)) == 7             # the last turn runs to the tail: 6 rows + the closure of its raw tool tail
    assert len(read_fork_seed(parent)) == 7                           # no boundary: the current tail, closed the same way
    carried = read_fork_seed(parent, through_row_id=rows[4].id)       # the assistant row with tool_calls carries its tool rows, then the closure
    assert [m["role"] for m in carried] == ["user", "assistant"] * 2 + ["assistant", "tool", "assistant"]
    for bad in ({"after_turn": 0}, {"after_turn": 3}, {"through_row_id": rows[0].id},
                {"after_turn": 1, "through_row_id": rows[1].id}):
        try:
            read_fork_seed(parent, **bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad} must be refused")
    db.close()


def test_u2_tail_seed_ends_on_the_hidden_closure_with_no_unanswered_call(tmp_path):
    db = _store(tmp_path)
    seed = read_fork_seed(_parent(db, PARENT))                       # boundary: the parent's current (unfinished) tail
    assert _unanswered(seed) == []
    assert seed[-2]["role"] == "tool" and seed[-2]["tool_call_id"] == "c1"
    last = seed[-1]                                                  # the hidden interrupted closure row
    assert last["role"] == "assistant" and last.get("display_kind") == "hidden"
    assert last["content"] == "" and "interrupt" in last["api_content"]
    assert _rows_digest(db, PARENT)[0] == 6                          # the parent keeps its own 6 rows: the closure lives in the seed only
    db.close()


def test_u1_tail_is_copied_verbatim_and_projects_the_orphan_notice(tmp_path):
    db = _store(tmp_path)
    seed = read_fork_seed(_parent(db, U1_PARENT))                    # boundary: the parent's current (U1) tail
    rows = db.messages.read_transcript(U1_PARENT, TranscriptRead(view=TranscriptView.ALL))
    assert len(seed) == len(rows) == 5                               # verbatim: no closure row appended
    assert seed[-1]["tool_calls"][0]["id"] == "c9" and seed[-1]["role"] == "assistant"
    # The request path: every row born durable, then the store-read repair pass.
    stamped = [{**m, _DB_PERSISTED_MARKER: True} for m in seed]
    repair_message_sequence(None, stamped, store_read=True)
    notices = [m for m in stamped if is_projected_orphan(m)]
    assert len(notices) == 1 and "write_file" in json.dumps(notices[0])
    assert _unanswered(stamped) == []
    assert seed[-1]["role"] == "assistant"                           # the repair pass worked on the stamped copies
    db.close()


def test_seed_dicts_are_fresh_objects(tmp_path):
    db = _store(tmp_path)
    seed = read_fork_seed(_parent(db, PARENT), after_turn=1)
    live = db.messages.read_transcript(PARENT, TranscriptRead(view=TranscriptView.ALL))
    parent_dicts = [{k: getattr(r, k) for k in ("role", "content", "tool_calls", "tool_call_id", "tool_name", "api_content",
                                                 "display_kind", "display_metadata", "finish_reason", "timestamp")}
                    for r in live[:2]]
    seed[0]["content"] = "changed"
    seed[0]["tool_calls"] = [{"id": "x"}]
    assert parent_dicts[0]["content"] == "prompt 1" and parent_dicts[0]["tool_calls"] in (None, ())
    db.close()


def test_warm_fork_gate_is_strict():
    names = ["read_file", "terminal", "write_file"]
    same = lambda order: list(order)
    assert warm_fork_gate("SYS", names, "SYS", same(reversed(names))) is True
    assert warm_fork_gate(b"SYS", names, "SYS", names) is True       # bytes and str compare by content
    assert warm_fork_gate("SYS", names, "SYS ", names) is False       # prompt bytes differ
    assert warm_fork_gate("SYS", names, "SYS", names[:-1]) is False   # tool names differ
    assert warm_fork_gate("", names, "", names) is False              # an empty prompt never passes
    assert warm_fork_gate("SYS", [], "SYS", []) is False              # an empty tool set never passes
    assert warm_fork_gate(None, names, None, names) is False
