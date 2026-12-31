"""The warm fork seed through the real persistence interface on a temp HERMES_HOME store: the composed request is
prefix + goal, the seed read writes nothing, a U2 tail yields a seed ending on the hidden interrupted closure row
with no unanswered tool call, a U1 tail is copied verbatim and carries the replay-projected orphan notice once the
request path's repair pass runs, the seed dicts are fresh objects, and the gate is strict."""

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

from tests.fakes.fake_llm_provider import Text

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
    from persistence.sqlite.conversation._store.messages import get_resume_conversations
    rows = get_resume_conversations(db._bound_store().holder(), PARENT)[0]   # boundary ids are the replay rows'
    read_fork_seed(parent)                                            # boundary: the parent's current tail
    read_fork_seed(parent, after_turn=1)                              # boundary: after_turn=1
    read_fork_seed(parent, through_row_id=rows[1]["_row_id"])        # boundary: through_row_id on a plain assistant row
    read_fork_seed(parent, through_row_id=rows[3]["_row_id"])        # boundary: through_row_id on the assistant before the tool tail
    read_fork_seed(_parent(db, U1_PARENT))
    assert (_rows_digest(db, PARENT), _rows_digest(db, U1_PARENT)) == before
    db.close()


def test_boundaries_follow_the_verb_attachment_rule(tmp_path):
    db = _store(tmp_path)
    parent = _parent(db, PARENT)
    from persistence.sqlite.conversation._store.messages import get_resume_conversations
    replay = get_resume_conversations(db._bound_store().holder(), PARENT)[0]   # what the parent's resumed replay sends
    assert replay[0]["role"] == "user" and len(replay) == 5           # the replay starts at the first model row
    assert len(read_fork_seed(parent, after_turn=2)) == len(replay) + 1   # the last turn runs to the tail: the replay rows + the closure of its raw tool tail
    assert len(read_fork_seed(parent)) == len(replay) + 1             # no boundary: the current tail, closed the same way
    carried = read_fork_seed(parent, through_row_id=replay[3]["_row_id"])   # an assistant boundary carries its directly following tool rows, then the closure
    assert [m["role"] for m in carried] == ["user", "assistant"] * 2 + ["tool", "assistant"]   # the tool row that directly follows, then the closure
    for bad in ({"after_turn": 0}, {"after_turn": 3}, {"through_row_id": replay[0]["_row_id"]},
                {"after_turn": 1, "through_row_id": replay[1]["_row_id"]}):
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
    from persistence.sqlite.conversation._store.messages import get_resume_conversations
    replay = get_resume_conversations(db._bound_store().holder(), U1_PARENT)[0]
    assert [m["role"] for m in seed] == [m["role"] for m in replay]   # row for row the parent's resumed replay
    assert any(m.get("tool_calls") and m["tool_calls"][0]["id"] == "c9" for m in seed)   # the U1 tail rides verbatim
    # The request path: every row born durable, then the store-read repair pass.
    stamped = [{**m, _DB_PERSISTED_MARKER: True} for m in seed]
    repair_message_sequence(None, stamped, store_read=True)
    notices = [m for m in stamped if is_projected_orphan(m)]
    assert len(notices) == 1 and "write_file" in json.dumps(notices[0])
    assert _unanswered(stamped) == []
    assert seed[-1]["role"] == "tool" and "Orphan recovery" in seed[-1]["content"]   # the replay's own closure of the unanswered call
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
    tools = [{"type": "function", "function": {"name": "read_file", "description": "d1"}},
             {"type": "function", "function": {"name": "terminal", "description": "d2"}}]

    def copy(value):
        return json.loads(json.dumps(value))

    assert warm_fork_gate("SYS", copy(tools), "SYS", copy(tools)) is True            # equal lists pass
    assert warm_fork_gate(b"SYS", copy(tools), "SYS", copy(tools)) is True           # bytes and str compare by content
    described = copy(tools)
    described[1]["function"]["description"] = "changed"
    assert warm_fork_gate("SYS", copy(tools), "SYS", described) is False             # same names, same order, ONE description changed
    assert warm_fork_gate("SYS", copy(tools), "SYS", list(reversed(copy(tools)))) is False  # same names in another order
    assert warm_fork_gate("SYS", copy(tools), "SYS ", copy(tools)) is False           # prompt bytes differ
    assert warm_fork_gate("SYS", copy(tools), "SYS", copy(tools)[:-1]) is False       # fewer tools
    assert warm_fork_gate("", copy(tools), "", copy(tools)) is False                  # an empty prompt never passes
    assert warm_fork_gate("SYS", [], "SYS", []) is False                              # an empty tool list never passes
    assert warm_fork_gate(None, copy(tools), None, copy(tools)) is False


def test_deactivated_row_is_absent_from_the_seed_and_not_counted(tmp_path):
    db = _store(tmp_path)
    rows = db.messages.read_transcript(PARENT, TranscriptRead(view=TranscriptView.ALL))
    assert db.messages.deactivate_message(PARENT, rows[0].id) is True    # prompt 1 rewound
    parent = _parent(db, PARENT)
    tail = read_fork_seed(parent)                                       # boundary: the current tail
    assert "prompt 1" not in json.dumps(tail) and len(tail) == 5        # the 4 remaining replay rows + the closure
    after_one = read_fork_seed(parent, after_turn=1)                    # boundary: after_turn=1 is now the LAST active turn: it runs to the tail
    assert [m["content"] for m in after_one[:2]] == ["reply 1", "prompt 2"] and len(after_one) == 5
    try:
        read_fork_seed(parent, after_turn=2)                            # the rewound turn is not counted
    except ValueError:
        pass
    else:
        raise AssertionError("after_turn=2 must be refused once turn 1 is rewound")
    db.close()


def test_seed_dict_carries_the_reasoning_keys_the_loader_restores(tmp_path):
    db = _store(tmp_path)
    db.messages.append_batch(PARENT, [NewMessage(role="user", content="prompt 3", timestamp=4.0),
                                      NewMessage(role="assistant", content="reply 3", timestamp=4.5,
                                                 reasoning_content="thought", reasoning_details='[{"type":"x"}]')])
    from persistence.sqlite.conversation._store.messages import get_resume_conversations
    last = get_resume_conversations(db._bound_store().holder(), PARENT)[0][-1]  # the last replay row carries the sidecars
    seed = read_fork_seed(_parent(db, PARENT), through_row_id=last["_row_id"])  # boundary: through_row_id on the plain assistant row
    assert seed[-1]["reasoning_content"] == "thought" and seed[-1]["reasoning_details"] == [{"type": "x"}]   # decoded, as the replay sends it
    assert "observed" not in seed[-1] and "_row_id" not in seed[-1]   # `observed` rides only when set; storage-only keys never
    db.close()


def _e2e_parent(home, srv, tools=None, turns=("prompt one", "prompt two")):
    """A parent whose turns are real store rows. Every turn after the first runs on a RESUMED parent with
    ``conversation_history=`` the rows ``get_resume_conversations(holder, "parent")`` loads (session_meta dropped;
    the loader the CLI resume path ends in), so each recorded request carries the earlier turns in stored form."""
    from persistence.sqlite.conversation._store.messages import get_resume_conversations
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    db = open_persistence(profile_scope(home=home))
    excluded = {"clarify", "delegate_task", "manage_connections", "memory"}

    def build():
        parent = AIAgent(provider="custom", base_url=srv.base_url, api_key="sk-fake-e2e", model="fake-model",
                         session_db=db, persistence=db, session_id="parent", quiet_mode=True, platform="cli")
        # The gate compares the wire tool bytes, so the parent carries exactly the tools a child gets: a real
        # child's list when one was harvested, else the default list minus the tools a child never gets.
        parent.tools = json.loads(json.dumps(tools)) if tools is not None else [
            tl for tl in parent.tools if tl["function"]["name"] not in excluded]
        parent._ensure_db_session()
        return parent

    parent = None
    for n, prompt in enumerate(turns):
        if parent is not None:
            parent.close()
        parent = build()
        restored, _display = get_resume_conversations(db._bound_store().holder(), "parent")
        restored = [m for m in restored if m.get("role") != "session_meta"]
        srv.push(Text(f"reply {n + 1}"))
        if restored:
            parent.run_conversation(prompt, conversation_history=restored)
        else:
            parent.run_conversation(prompt)
    return parent, db


def _harvest_child_tools(home, srv, monkeypatch):
    """The tools a real child gets, harvested through a plain task BEFORE the parent's turns."""
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    db = open_persistence(profile_scope(home=home))
    harvester = AIAgent(provider="custom", base_url=srv.base_url, api_key="sk-fake-e2e", model="fake-model",
                        session_db=db, persistence=db, session_id="harvester", quiet_mode=True, platform="cli")
    harvester._ensure_db_session()
    _, built, _ = _delegate(harvester, db, srv, monkeypatch, [{"goal": "harvest"}], reply="harvest done")
    tools = json.loads(json.dumps(built[0][2].tools))
    harvester.close()
    return tools


def _children(db):
    from persistence.conversation.sessions import SessionOrder, SessionQuery, SessionWindow
    entries = db.sessions.list_sessions(SessionQuery(order=SessionOrder.LAST_ACTIVE, include_children=True),
                                        SessionWindow(limit=20, offset=0), compact_rows=True)
    return [e.session for e in entries if str(e.session.session_id) != "parent"]


def _delegate(parent, db, srv, monkeypatch, tasks, reply="child done"):
    from agent.subagents import spawn
    captured = []
    original = spawn._build_children

    def spy(*args, **kwargs):
        out = original(*args, **kwargs)
        captured.extend(out[0])
        return out

    monkeypatch.setattr(spawn, "_build_children", spy)
    before = len(srv.main_requests())
    srv.push(Text(reply))
    result = spawn.delegate_task(tasks=tasks, parent_agent=parent)
    return result, captured, srv.main_requests()[before:]


def test_warm_child_first_request_is_the_parents_prefix_then_its_brief(tmp_path, monkeypatch):
    from tests.e2e.core.history._helpers import NO_BACKGROUND_REVIEW, OFFLINE_CONFIG
    from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home
    home = Path(os.environ["HERMES_HOME"])
    with FakeLLMServer([]) as srv:
        write_hermes_home(home, srv.base_url, extra_config=OFFLINE_CONFIG + NO_BACKGROUND_REVIEW)
        child_tools = _harvest_child_tools(home, srv, monkeypatch)       # a real child's tools, before the parent's turns
        parent, db = _e2e_parent(home, srv, tools=child_tools)
        parent_request = srv.main_requests()[-1]                        # the parent's second-turn request
        assert [m["role"] for m in parent_request["messages"]] == ["system", "user", "assistant", "user"]
        result, built, requests = _delegate(parent, db, srv, monkeypatch, [{"goal": "audit it", "fork_from_parent": {"after_turn": 1}}])
        assert built, result                                               # the call must build the child: surface a refusal otherwise
        child = built[0][2]
        assert child._warm_fork_gate == {"warm": True, "after_turn": 1, "through_row_id": None}
        (request,) = requests
        assert request["messages"][0] == parent_request["messages"][0]    # the parent's exact system bytes, on the wire
        assert request["tools"] == parent_request["tools"]                # and its exact tool definitions
        assert request["messages"][1:3] == parent_request["messages"][1:3]  # byte-equal prefix rows (after_turn=1) against the recorded parent request
        assert request["messages"][3]["role"] == "user" and "audit it" in request["messages"][3]["content"]
        assert len(request["messages"]) == 4
        child_rows = db.messages.read_transcript(SessionId(str(child.session_id)), TranscriptRead(view=TranscriptView.ALL))
        assert [r.role for r in child_rows] == ["user", "assistant"] and "prompt one" not in json.dumps([asdict(r) for r in child_rows], default=str)
        assert db.sessions.get(SessionId(str(child.session_id))).fork_after_row_id is None   # a warm child stores no shared rows
        assert '"ok": true' not in result and "error" not in result.lower()
        parent.close()


def test_tools_that_differ_leave_the_child_cold_with_the_prefix_still_sent(tmp_path, monkeypatch):
    from tests.e2e.core.history._helpers import NO_BACKGROUND_REVIEW, OFFLINE_CONFIG
    from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home
    home = Path(os.environ["HERMES_HOME"])
    with FakeLLMServer([]) as srv:
        write_hermes_home(home, srv.base_url, extra_config=OFFLINE_CONFIG + NO_BACKGROUND_REVIEW)
        child_tools = _harvest_child_tools(home, srv, monkeypatch)
        parent, db = _e2e_parent(home, srv, tools=child_tools)
        parent.tools.append({"type": "function", "function": {"name": "extra_parent_tool", "parameters": {"type": "object"}}})
        result, built, requests = _delegate(parent, db, srv, monkeypatch, [{"goal": "audit it", "fork_from_parent": {}}])
        assert built, result
        child = built[0][2]
        assert child._warm_fork_gate["warm"] is False and child._delegate_fork_seed
        (request,) = requests
        # One more resumed parent turn, recorded AFTER the rows the tail boundary includes: every prefix row is in
        # stored form on both sides of the comparison.
        parent, db = _e2e_parent(home, srv, tools=child_tools, turns=("prompt three",))
        tail_request = srv.main_requests()[-1]
        assert [m["role"] for m in tail_request["messages"]] == ["system", "user", "assistant", "user", "assistant", "user"]
        assert request["messages"][1:5] == tail_request["messages"][1:5]   # the whole tail rides as history, byte for byte
        assert request["messages"][0] != tail_request["messages"][0]       # the child's own system text
        parent.close()


def test_a_changed_tool_description_leaves_the_child_cold_with_the_prefix_still_sent(tmp_path, monkeypatch):
    from tests.e2e.core.history._helpers import NO_BACKGROUND_REVIEW, OFFLINE_CONFIG
    from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home
    home = Path(os.environ["HERMES_HOME"])
    with FakeLLMServer([]) as srv:
        write_hermes_home(home, srv.base_url, extra_config=OFFLINE_CONFIG + NO_BACKGROUND_REVIEW)
        child_tools = _harvest_child_tools(home, srv, monkeypatch)
        parent, db = _e2e_parent(home, srv, tools=child_tools)
        parent_request = srv.main_requests()[-1]
        parent.tools[0]["function"]["description"] += " "                # same names, same order, one description changed
        result, built, requests = _delegate(parent, db, srv, monkeypatch, [{"goal": "audit it", "fork_from_parent": {"after_turn": 1}}])
        assert built, result
        child = built[0][2]
        assert child._warm_fork_gate["warm"] is False and child._delegate_fork_seed
        (request,) = requests
        assert request["messages"][1:3] == parent_request["messages"][1:3]  # the prefix still rides, byte for byte
        assert request["messages"][0] != parent_request["messages"][0]      # the child's own system text
        parent.close()


def test_child_without_the_option_is_unchanged_and_a_malformed_option_refuses_the_call(tmp_path, monkeypatch):
    from tests.e2e.core.history._helpers import NO_BACKGROUND_REVIEW, OFFLINE_CONFIG
    from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home
    home = Path(os.environ["HERMES_HOME"])
    with FakeLLMServer([]) as srv:
        write_hermes_home(home, srv.base_url, extra_config=OFFLINE_CONFIG + NO_BACKGROUND_REVIEW)
        parent, db = _e2e_parent(home, srv)
        result, built, requests = _delegate(parent, db, srv, monkeypatch, [{"goal": "plain task"}])
        assert built, result                                               # the call must build the child: surface a refusal otherwise
        child = built[0][2]
        assert not hasattr(child, "_delegate_fork_seed") and not hasattr(child, "_warm_fork_gate")
        (request,) = requests
        assert [m["role"] for m in request["messages"]] == ["system", "user"]
        sessions_before = len(_children(db))
        result, built, requests = _delegate(parent, db, srv, monkeypatch, [{"goal": "x", "fork_from_parent": {"after_turn": 0}}])
        assert "fork_from_parent" in result and "tool_error" in result.lower() or "error" in result.lower()
        assert built == [] and requests == [] and len(_children(db)) == sessions_before
    from agent.delegation_provider import RESERVED_TASK_PARAMETERS
    assert "fork_from_parent" in RESERVED_TASK_PARAMETERS     # a core-owned per-task name: the router admits it for every backend
    parent.close()


def test_seed_comes_through_the_replay_loader_with_decoded_sidecars_and_no_session_meta(tmp_path):
    """F03: the seed is the parent's replay conversion: decoded sidecars, no session_meta row, the parent-row
    keys (the row id and the snapshot digest) dropped, the born-durable marker kept."""
    from agent.subagents.fork_seed import read_fork_seed
    from persistence import SessionId
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope
    home = tmp_path / "home"
    home.mkdir()
    db = open_persistence(profile_scope(home=home))
    parent = SessionId("seed-parent")
    db.sessions.create(NewSession(session_id=parent, source="cli", model="m", system_prompt="p"))
    db.messages.append_batch(parent, [
        NewMessage(role="session_meta", content="{}", timestamp=0.5),
        NewMessage(role="user", content="look", timestamp=1.0),
        NewMessage(role="assistant", content="checking", timestamp=2.0,
                   reasoning_content="thought about it", reasoning_details={"a": [1]},
                   codex_reasoning_items=[{"type": "reasoning", "text": "r"}],
                   codex_message_items=[{"type": "message", "role": "assistant", "content": "checking"}]),
    ])
    db.close()

    class _Agent:
        session_id = parent
        def __init__(self):
            self.persistence = open_persistence(profile_scope(home=home))
    agent = _Agent()
    try:
        seed = read_fork_seed(agent)
    finally:
        agent.persistence.close()
    assert [row["role"] for row in seed] == ["user", "assistant"]          # no session_meta row
    assistant = seed[1]
    assert assistant["reasoning_content"] == "thought about it"
    assert assistant["reasoning_details"] == {"a": [1]}
    assert assistant["codex_reasoning_items"] == [{"type": "reasoning", "text": "r"}]
    assert assistant["codex_message_items"][0]["content"] == "checking"   # decoded, not a JSON string
    assert "_row_id" not in assistant and not any("snapshot" in key for key in assistant)
    from session_rules.turns import _DB_PERSISTED_MARKER
    assert assistant.get(_DB_PERSISTED_MARKER) is True                   # born durable, as the parent's replay rows
