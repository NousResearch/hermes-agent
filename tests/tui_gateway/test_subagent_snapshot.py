"""Shared RPC contracts exercised against real registries and transcript I/O."""

import json
import threading
from types import SimpleNamespace

import pytest


@pytest.fixture
def runtime(monkeypatch):
    from tui_gateway import server
    from agent.subagents import background as async_delegation, registry as delegate_tool_registry

    transport = SimpleNamespace(write=lambda frame: True)
    owner = {"session_key": "parent", "history": [], "transport": transport}
    monkeypatch.setattr(server, "_sessions", {"ui-owner": owner})
    # Empty the shared registries IN PLACE rather than rebinding the module attributes:
    # agent.subagents.progress binds ``_active_subagents`` by name at import, so a rebound
    # registry dict forks the two views whenever that module was imported by an earlier test
    # (run_agent pulls it in) — the relay then writes last_tool into the orphaned original while
    # ``_register_subagent`` and ``subagent.list`` use the replacement.
    registries = (delegate_tool_registry._active_subagents, delegate_tool_registry._recent_subagents,
                  async_delegation._records)
    saved = [(reg, dict(reg)) for reg in registries]
    for reg in registries:
        reg.clear()

    def call(method, *, via=transport, **params):
        done = threading.Event()
        reply = {}
        orig_write = via.write
        had_own_write = "write" in getattr(via, "__dict__", {})

        def capture(frame):
            if isinstance(frame, dict) and frame.get("id") == 1:
                reply["frame"] = frame
                done.set()
            return orig_write(frame)

        via.write = capture
        try:
            resp = server.dispatch({"id": 1, "method": method,
                                    "params": {"session_id": "ui-owner", **params}}, transport=via)
            if resp is not None:
                return resp
            assert done.wait(10), f"{method} did not write a response"
            return reply["frame"]
        finally:
            if had_own_write:
                via.write = orig_write
            else:
                del via.write

    yield server, owner, transport, call
    for reg, snapshot in saved:
        reg.clear()
        reg.update(snapshot)


def test_snapshot_projects_only_this_sessions_runtime_records(runtime):
    from agent.subagents import background as bg
    from agent.subagents.child_run import _register_child
    from agent.subagents.registry import _unregister_subagent
    from agent.subagents.progress import _build_child_progress_callback

    server, owner, transport, call = runtime
    release = threading.Event()
    finished = threading.Event()

    def run():
        try:
            assert release.wait(10)
            return {"results": []}
        finally:
            finished.set()

    dispatch = bg.dispatch_async_delegation_batch(
        goals=["owned task"], context="private handoff", toolsets=None, role="leaf", model="test",
        session_key="parent", origin_ui_session_id="ui-owner", runner=run)
    did = dispatch["delegation_id"]
    child = SimpleNamespace(_subagent_id="child", _delegate_depth=1, _delegation_id=did, model="test")
    _register_child(child, None, "owned task", task_index=2, owner_session_id="ui-owner",
                         owner_transport=transport, owner_session_record=owner)
    foreign = SimpleNamespace(_subagent_id="foreign", _delegate_depth=1, model="test")
    _register_child(foreign, None, "foreign secret", owner_session_id="other",
                         owner_transport=transport, owner_session_record={})
    progress = _build_child_progress_callback(0, "owned task",
        SimpleNamespace(tool_progress_callback=lambda *a, **kw: None), subagent_id="child")
    progress("tool.started", "read_file")
    progress("tool.completed", "read_file")
    try:
        snapshot = call("subagent.list")["result"]
        assert [s["subagent_id"] for s in snapshot["subagents"]] == ["child"]
        assert snapshot["subagents"][0]["last_tool"] == "read_file"
        assert snapshot["subagents"][0]["task_index"] == 2
        assert snapshot["delegations"] == []
        assert snapshot["subagents"][0]["tool_count"] == 1
        wire = json.dumps(snapshot)
        assert "private handoff" not in wire and "foreign secret" not in wire
        assert "owner_transport" not in wire and "session_key" not in wire
        assert "error" in call("subagent.list", via=SimpleNamespace(write=lambda frame: True))
        assert "error" in call("subagent.list", session_id="missing")
        server._sessions["ui-owner"] = {**owner}
        assert call("subagent.list")["result"]["subagents"] == []
    finally:
        _unregister_subagent("child")
        _unregister_subagent("foreign")
        release.set()
        assert finished.wait(10)


def test_live_tail_and_steer_share_exact_owner_and_end_with_child(runtime):
    from run_agent import AIAgent
    from agent.subagents.child_run import _register_child
    from agent.subagents.registry import _close_subagent_steering, _unregister_subagent
    from agent.subagents.live_log import LiveTranscriptWriter

    server, owner, transport, call = runtime
    child = object.__new__(AIAgent)
    child._subagent_id = "child"
    child._delegate_depth = 1
    child.model = "test"
    child._pending_steer = None
    child._pending_steer_lock = threading.Lock()
    writer = LiveTranscriptWriter("deleg-rpc", 0, "owned task")
    child._live_transcript_path = str(writer.path)
    _register_child(child, None, "owned task", owner_session_id="ui-owner",
                         owner_transport=transport, owner_session_record=owner)
    try:
        writer.event("tool", "x" * 20000)
        writer.tool_result("read_file", "first result")
        tail = call("subagent.tail", subagent_id="child")["result"]
        assert tail["available"] and tail["truncated"] and len(tail["text"].encode()) <= 16384
        assert "first result" in tail["text"]
        writer.tool_result("read_file", "new live output")
        assert "new live output" in call("subagent.tail", subagent_id="child")["result"]["text"]
        queued = call("subagent.steer", subagent_id="child", text="change course")["result"]
        assert queued["status"] == "queued" and "delivered" not in queued
        assert _close_subagent_steering("child", child) == "change course"
        assert call("subagent.steer", subagent_id="child", text="too late")["result"]["status"] == "rejected"
        assert "error" in call("subagent.tail", subagent_id="child", via=SimpleNamespace(write=lambda frame: True))
        server._sessions["ui-owner"] = {**owner}
        assert not call("subagent.tail", subagent_id="child")["result"]["available"]
        server._sessions["ui-owner"] = owner
        _unregister_subagent("child")
        assert call("subagent.tail", subagent_id="child")["result"] == {
            "subagent_id": "child", "available": False, "text": "", "truncated": False}
    finally:
        _unregister_subagent("child")



def test_interrupt_rechecks_owner_after_claim_lookup(runtime, monkeypatch):
    server, owner, _, call = runtime

    def rotate(parent, sid):
        server._sessions["ui-owner"] = {**owner}
        return True

    monkeypatch.setattr("agent.subagents.auto_resume.stop_unregistered_continue", rotate)
    reply = call("subagent.interrupt", subagent_id="pending")
    assert "error" in reply


def test_interrupt_requires_exact_live_owner_but_direct_helper_stays_legacy(runtime):
    from agent.subagents.child_run import _register_child
    from agent.subagents.registry import interrupt_subagent, _unregister_subagent

    server, owner, transport, call = runtime
    stopped = []
    child = SimpleNamespace(_subagent_id="child", _delegate_depth=1, model="test",
                            hard_interrupt=lambda message: stopped.append(message))
    _register_child(child, None, "owned", owner_session_id="ui-owner",
                    owner_transport=transport, owner_session_record=owner)
    try:
        for params in ({"session_id": ""}, {"session_id": "missing"},
                       {"via": SimpleNamespace(write=lambda frame: True)}):
            reply = call("subagent.interrupt", subagent_id="child", **params)
            assert "error" in reply or not reply["result"]["found"]
            assert stopped == []
        server._sessions["foreign"] = {**owner}
        assert not call("subagent.interrupt", session_id="foreign", subagent_id="child")["result"]["found"]
        server._sessions["ui-owner"] = {**owner}
        assert not call("subagent.interrupt", subagent_id="child")["result"]["found"]
        assert stopped == []
        server._sessions["ui-owner"] = owner
        assert call("subagent.interrupt", subagent_id="child")["result"]["found"]
        assert len(stopped) == 1
        assert interrupt_subagent("child")
        assert len(stopped) == 2
        _unregister_subagent("child")
        assert not call("subagent.interrupt", subagent_id="child")["result"]["found"]
    finally:
        _unregister_subagent("child")



def test_reattach_preserves_child_controls_including_late_registration(runtime, tmp_path):
    from agent.subagents.child_run import _register_child

    server, owner, old, call = runtime
    new = type("Transport", (), {"write": lambda self, frame: True})()
    transcript = tmp_path / "child.txt"
    transcript.write_text("live child output", encoding="utf-8")
    steered, stopped = [], []

    def register(sid):
        child = SimpleNamespace(_subagent_id=sid, _delegate_depth=1, model="test",
                                _live_transcript_path=str(transcript),
                                steer=lambda text: steered.append(text) or True,
                                hard_interrupt=lambda text: stopped.append(text))
        _register_child(child, None, "owned", owner_session_id="ui-owner",
                        owner_transport=old, owner_session_record=owner)

    register("before")
    owner["transport"] = server._detached_ws_transport
    owner["history_lock"] = threading.Lock()
    with server._session_resume_lock, owner["history_lock"]:
        assert server._reattach_refusal(1, "ui-owner", owner) is None
        server._rebind_live_transport("ui-owner", owner, new)
    # A dispatch captured before reload may not construct its child until afterwards.
    register("after")
    assert {row["subagent_id"] for row in call("subagent.list", via=new)["result"]["subagents"]} == {"before", "after"}
    # Closing a second authenticated viewer hands control back to the survivor.
    popup = type(new)()
    with server._session_resume_lock, owner["history_lock"]:
        server._rebind_live_transport("ui-owner", owner, popup)
    for peer in (new, popup):
        assert {r["subagent_id"] for r in call("subagent.list", via=peer)["result"]["subagents"]} == {"before", "after"}
        assert call("subagent.tail", via=peer, subagent_id="before")["result"]["text"] == "live child output"
    assert server._close_sessions_for_transport(popup) == (0, 0)
    assert server._session_transport_contains(owner, new)
    assert not server._session_transport_contains(owner, popup)
    assert {row["subagent_id"] for row in call("subagent.list", via=new)["result"]["subagents"]} == {"before", "after"}
    for sid in ("before", "after"):
        assert call("subagent.tail", via=new, subagent_id=sid)["result"]["text"] == "live child output"
        assert call("subagent.steer", via=new, subagent_id=sid, text=sid)["result"]["status"] == "queued"
        assert call("subagent.interrupt", via=new, subagent_id=sid)["result"]["found"]
    assert steered == ["before", "after"] and len(stopped) == 2
    for method in ("list", "tail", "steer", "interrupt"):
        denied = call("subagent." + method, subagent_id="before", text="old")
        assert "error" in denied or denied["result"].get("status") == "rejected"
    assert steered == ["before", "after"] and len(stopped) == 2


def test_reattach_does_not_adopt_foreign_or_retired_generations(runtime):
    from agent.subagents.child_run import _register_child

    server, owner, old, call = runtime
    new = type("Transport", (), {"write": lambda self, frame: True})()
    effects = []
    for sid, session_id, record in (("foreign", "other", owner),
                                     ("retired", "ui-owner", {**owner})):
        child = SimpleNamespace(_subagent_id=sid, _delegate_depth=1, model="test",
                                steer=lambda text: effects.append(text) or True,
                                hard_interrupt=lambda text: effects.append(text))
        _register_child(child, None, "private", owner_session_id=session_id,
                        owner_transport=old, owner_session_record=record)
    with server._session_resume_lock:
        assert server._reattach_refusal(1, "ui-owner", {**owner})["error"]["code"] == 4007
        owner["_client_gone_interrupt_requested"] = True
        assert server._reattach_refusal(1, "ui-owner", owner)["error"]["code"] == 4009
        del owner["_client_gone_interrupt_requested"]
        server._rebind_live_transport("ui-owner", owner, new)
    assert call("subagent.list", via=new)["result"]["subagents"] == []
    for sid in ("foreign", "retired"):
        assert not call("subagent.tail", via=new, subagent_id=sid)["result"]["available"]
        assert call("subagent.steer", via=new, subagent_id=sid, text="deny")["result"]["status"] == "rejected"
        assert not call("subagent.interrupt", via=new, subagent_id=sid)["result"]["found"]
    assert effects == []


def test_any_attach_path_carries_subagent_authority_without_registry_sync(runtime):
    """Authority follows the live session slot, not a per-record transport copy. Every reattach site
    (prompt.submit, queued-prompt drain, resume, activate, future ones) goes through
    _attach_session_transport; none of them may need to remember a registry sync step."""
    from agent.subagents.child_run import _register_child

    server, owner, old, call = runtime
    new = type("Transport", (), {"write": lambda self, frame: True})()
    steered, stopped = [], []
    child = SimpleNamespace(_subagent_id="child", _delegate_depth=1, model="test",
                            steer=lambda text: steered.append(text) or True,
                            hard_interrupt=lambda text: stopped.append(text))
    _register_child(child, None, "owned", owner_session_id="ui-owner",
                    owner_transport=old, owner_session_record=owner)
    owner["transport"] = server._detached_ws_transport
    assert server._attach_session_transport(owner, new)
    assert [r["subagent_id"] for r in call("subagent.list", via=new)["result"]["subagents"]] == ["child"]
    assert call("subagent.steer", via=new, subagent_id="child", text="go")["result"]["status"] == "queued"
    assert call("subagent.interrupt", via=new, subagent_id="child")["result"]["found"]
    assert steered == ["go"] and len(stopped) == 1
    # The detached pre-reconnect transport lost membership and with it every control.
    for method in ("list", "steer", "interrupt"):
        denied = call("subagent." + method, via=old, subagent_id="child", text="stale")
        assert "error" in denied or denied["result"].get("status") == "rejected"
    assert steered == ["go"] and len(stopped) == 1


def test_list_follows_the_conversation_across_ui_sid_and_compression_rotation(runtime, tmp_path):
    """#114909: a Desktop reconnect / resume remints the UI session id (new sid, new session record) and
    compression rotates the durable key. The read-only roster must keep showing the conversation's still-
    running children; a foreign conversation on the same transport sees nothing and control stays exact."""
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from agent.subagents.child_run import _register_child
    from agent.subagents.registry import _unregister_subagent

    server, owner, transport, call = runtime
    persistence = open_persistence(profile_scope(home=tmp_path))
    seed_session(persistence, "conv", "tui", model="test")
    seed_messages(persistence, "conv", {"role": "user", "content": "hi"})
    persistence.sessions.end("conv", "compression")
    seed_session(persistence, "conv2", "tui", model="test", parent_session_id="conv")
    seed_messages(persistence, "conv2", {"role": "user", "content": "continued"})
    owner["agent"] = parent = SimpleNamespace(session_id="conv", _session_db=persistence, persistence=persistence)
    stopped = []
    child = SimpleNamespace(_subagent_id="child", _delegate_depth=1, model="test",
                            hard_interrupt=lambda message: stopped.append(message))
    _register_child(child, parent, "owned task", owner_session_id="ui-owner",
                    owner_transport=transport, owner_session_record=owner)
    try:
        def live_session(key):
            return {"session_key": key, "history": [], "transport": transport,
                    "agent": SimpleNamespace(session_id=key, _session_db=persistence, persistence=persistence)}

        # Reminted UI sid, rebuilt session record, same durable conversation.
        server._sessions = {"ui-new": live_session("conv")}
        assert [r["subagent_id"] for r in call("subagent.list", session_id="ui-new")["result"]["subagents"]] == ["child"]
        # Compression rotated the durable key as well (conv -> conv2).
        server._sessions = {"ui-new2": live_session("conv2"), "ui-other": live_session("unrelated")}
        assert [r["subagent_id"] for r in call("subagent.list", session_id="ui-new2")["result"]["subagents"]] == ["child"]
        assert call("subagent.list", session_id="ui-other")["result"]["subagents"] == []
        assert "error" in call("subagent.list", session_id="ui-new2", via=SimpleNamespace(write=lambda frame: True))
        # Visibility widened, authority not: control from the rotated sid is still refused.
        assert not call("subagent.interrupt", session_id="ui-new2", subagent_id="child")["result"]["found"]
        assert stopped == []
    finally:
        _unregister_subagent("child")
        persistence.close()


def test_list_surfaces_failed_delegations_that_outlived_the_live_roster(runtime):
    """A failed child is gone from the live roster (ended, or a renderer reload dropped it); the
    durable row still reaches ``delegations`` for its own session only (#97202)."""
    import time

    from agent.subagents import background as bg

    _server, _owner, _transport, call = runtime
    # One baseline: a clock read per write would let slow setup reorder the finishes. Owned rows finish
    # d-quick, d-fan, d-mine: neither their dispatch nor their write order, so only finish time sorts them.
    now = time.time()
    for did, ui, started, finished in (("d-mine", "ui-owner", now - 30, now - 5),
                                       ("d-foreign", "other", now - 30, now - 5),
                                       ("d-quick", "ui-owner", now - 25, now - 15)):
        bg._persist_dispatch({"delegation_id": did, "session_key": "", "origin_ui_session_id": ui,
                              "parent_session_id": None, "dispatched_at": started, "goal": f"{did} goal"})
        bg._persist_completion({"delegation_id": did, "status": "error", "completed_at": finished},
                               {"status": "error", "error": "interrupted: waiting for model response"})

    # A 25-task call that finished before the process reload: every task's outcome comes back, none cut at 20.
    bg._persist_dispatch({"delegation_id": "d-fan", "session_key": "", "origin_ui_session_id": "ui-owner",
                          "parent_session_id": None, "dispatched_at": now - 20, "is_batch": True,
                          "goals": [f"task {i}" for i in range(25)]})
    bg._persist_completion({"delegation_id": "d-fan", "status": "completed", "completed_at": now - 10},
                           {"results": [{"task_index": i, "status": "failed" if i == 24 else "completed",
                                         "summary": "x" * 500} for i in range(25)]})

    snapshot = call("subagent.list")["result"]
    assert snapshot["subagents"] == []
    assert [(d["delegation_id"], d["goal"], d["status"]) for d in snapshot["delegations"]] == [
        ("d-mine", "d-mine goal", "error"), ("d-fan", "task 24", "failed"),
        ("d-quick", "d-quick goal", "error")]
    # Failure summaries are newest first; the renderer appends outcomes oldest first and evicts from the front.
    assert snapshot["outcomes"] == [{"delegation_id": "d-quick", "task_index": 0, "status": "error"}] + [
        {"delegation_id": "d-fan", "task_index": i, "status": "failed" if i == 24 else "completed"}
        for i in range(25)] + [{"delegation_id": "d-mine", "task_index": 0, "status": "error"}]


def test_idle_reloaded_chat_reads_its_finished_fanout_by_stored_key(runtime):
    """#171421: a Desktop reload remounts an idle chat with no agent built yet. The gateway-run fan-out
    stored its row under the conversation's key (no UI sid), so the card must still settle from it;
    another conversation's row never leaks in."""
    import time

    from agent.subagents import background as bg

    _server, owner, _transport, call = runtime
    assert owner.get("agent") is None
    for did, parent in (("d-fan", "parent"), ("d-other", "someone-else")):
        bg._persist_dispatch({"delegation_id": did, "session_key": f"agent:main:local:dm:{parent}",
                              "origin_ui_session_id": "", "parent_session_id": parent,
                              "dispatched_at": time.time(), "is_batch": True, "goals": ["a", "b", "c"]})
        bg._persist_completion({"delegation_id": did, "status": "completed", "completed_at": time.time()},
                               {"results": [{"task_index": i, "status": "completed"} for i in range(3)]})

    assert call("subagent.list")["result"]["outcomes"] == [
        {"delegation_id": "d-fan", "task_index": i, "status": "completed"} for i in range(3)]


def test_idle_reloaded_chat_still_lists_its_running_children(runtime):
    """Same reload mid-run: children spawned under an earlier UI sid stay listed by the stored key alone."""
    from agent.subagents.child_run import _register_child
    from agent.subagents.registry import _unregister_subagent

    server, owner, transport, call = runtime
    parent = SimpleNamespace(session_id="parent")
    child = SimpleNamespace(_subagent_id="kid", _delegate_depth=1, model="test", hard_interrupt=lambda m: None)
    _register_child(child, parent, "task", owner_session_id="ui-before-reload", owner_transport=transport,
                    owner_session_record={"session_key": "parent"})
    try:
        assert [r["subagent_id"] for r in call("subagent.list")["result"]["subagents"]] == ["kid"]
        server._sessions = {"ui-owner": {**owner, "session_key": "unrelated"}}
        assert call("subagent.list")["result"]["subagents"] == []
    finally:
        _unregister_subagent("kid")
