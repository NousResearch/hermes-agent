"""The scheduler's stand-in parent runs on the parent conversation's own route (its /model override), not the profile
default: a child that ran on the session's route resumes, and a stand-in that cannot be built never turns automatic
resumes off."""
import contextlib
import errno
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from persistence import CorruptStoreError, StoreReplaced, StoreUnavailable, TransientStoreError
from persistence.sqlite.conversation.lineage import SQLiteLineageRepository
from persistence.sqlite.conversation.messages import SQLiteMessageRepository
from tests.tools.test_delegate_auto_resume import _settled, _AlwaysLimited, _enable, _repo
from tests.tools.test_delegate_continue import _parent
from tests.tools.test_delegate_resumable import _db_rows

KEY = "agent:main:telegram:dm:42"
SESSION_ROUTE = {"model": "parent-model", "provider": "openrouter", "base_url": "https://openrouter.ai/api/v1",
                 "api_key": "session-key", "api_mode": "chat_completions"}
DEFAULT_ROUTE = {"model": "default-model", "provider": "custom", "base_url": "https://default.invalid/v1",
                 "api_key": "test-key"}


def _limited_child_of_session(tmp_path, model=None, toolsets=None):
    from gateway.session_context import clear_session_vars, set_session_vars
    from agent.subagents.spawn import delegate_task
    from tools.terminal_tool import record_session_cwd
    _enable()
    parent = _parent()
    if toolsets is not None:
        parent.enabled_toolsets = toolsets
    parent._current_task_id = "parent-task"
    record_session_cwd("parent-task", str(_repo(tmp_path, "repo")))
    model = model or _AlwaysLimited()
    tokens = set_session_vars(platform="telegram", chat_id="42", chat_type="dm", session_key=KEY,
                              session_id=parent.session_id)
    try:
        with patch("run_agent.AIAgent", side_effect=model):
            out = json.loads(delegate_task(tasks=[{"goal": "task on the session's route"}], background=True,
                                           parent_agent=parent))
            _settled(out["delegation_id"])
    finally:
        clear_session_vars(tokens)
    return parent, model, out["subagent_ids"][0]


def _runner():
    from gateway.run import GatewayRunner
    runner = object.__new__(GatewayRunner)
    runner.session_store = None
    runner._provider_routing = {}
    runner._session_model_overrides[KEY] = dict(SESSION_ROUTE)  # the parent conversation's /model
    return runner


def _start(runner, model, built):
    from gateway.run_auto_resume import _start_continue

    def factory(**kw):
        if kw.get("platform") == "gateway":
            built.append(kw)
            standin = _parent(kw["session_id"], db=kw["session_db"])
            standin.provider, standin.base_url = kw["provider"], kw["base_url"]
            standin.enabled_toolsets = kw["enabled_toolsets"]
            return standin
        return model(**kw)
    return factory, lambda record, unit, message: _start_continue(runner, record, unit, message)


def test_the_stand_in_parent_keeps_the_sessions_model_override(tmp_path):
    from agent.subagents.auto_resume import tick
    parent, model, sid = _limited_child_of_session(tmp_path)
    built = []
    factory, start = _start(_runner(), model, built)
    with patch("gateway.run._resolve_runtime_agent_kwargs", return_value=dict(DEFAULT_ROUTE)), \
            patch("run_agent.AIAgent", side_effect=factory):
        resumed = tick(start, capacity=3)
    assert [kw["provider"] for kw in built] == ["openrouter"] and built[0]["model"] == "parent-model"
    assert resumed == [sid], _db_rows(parent)[sid][2].get("auto_note")


def test_a_child_without_toolsets_resumes_without_any(tmp_path):
    """The stand-in is what the rebuilt child inherits from: ``None`` there would give it every tool."""
    from agent.subagents.auto_resume import tick
    _, model, sid = _limited_child_of_session(tmp_path, toolsets=[])
    built = []
    factory, start = _start(_runner(), model, built)
    with patch("run_agent.AIAgent", side_effect=factory):
        assert tick(start, capacity=3) == [sid]
    assert built[0]["enabled_toolsets"] == []
    assert [child["enabled_toolsets"] for child in model.builds] == [[], []]


def test_a_run_narrowed_by_its_parents_continue_is_not_resumed_with_its_full_list(tmp_path):
    """The record keeps the child's own list, and a stand-in parent would grant all of it: the parent's own continue
    ends automatic resumes, so the run its parent narrowed stays with the parent."""
    from agent.subagents.auto_resume import tick
    from agent.subagents.spawn import delegate_task
    from gateway.session_context import clear_session_vars, set_session_vars
    parent, model, sid = _limited_child_of_session(tmp_path, toolsets=["web"])
    parent.enabled_toolsets = ["file"]
    factory, start = _start(_runner(), model, [])
    with patch("run_agent.AIAgent", side_effect=factory):
        tokens = set_session_vars(platform="telegram", chat_id="42", chat_type="dm", session_key=KEY,
                                  session_id=parent.session_id)
        try:
            out = json.loads(delegate_task(action="continue", subagent_id=sid, message="go on", background=True,
                                           parent_agent=parent))
            _settled(out["delegation_id"])
        finally:
            clear_session_vars(tokens)
        assert tick(start, capacity=3) == []
    assert [build["enabled_toolsets"] for build in model.builds] == [["web"], []]
    assert _db_rows(parent)[sid][2]["toolsets"] == ["web"]


def test_stand_in_uses_the_same_provider_routing_as_a_normal_turn(tmp_path):
    from agent.subagents.auto_resume import tick
    _, model, sid = _limited_child_of_session(tmp_path)
    runner, built = _runner(), []
    runner._provider_routing = {"only": ["a"], "ignore": ["b"], "order": ["a"], "sort": "price",
                                "require_parameters": True, "data_collection": "deny"}
    factory, start = _start(runner, model, built)
    with patch("run_agent.AIAgent", side_effect=factory):
        assert tick(start, capacity=3) == [sid]
    assert {k: v for k, v in built[0].items() if k.startswith("provider_") or k.startswith("providers_")} == {
        "providers_allowed": ["a"], "providers_ignored": ["b"], "providers_order": ["a"], "provider_sort": "price",
        "provider_require_parameters": True, "provider_data_collection": "deny"}


def test_the_stand_in_parent_runs_on_the_sessions_own_tier_not_the_runners_last_one(tmp_path):
    """Another conversation's /fast turn left ``runner._service_tier`` at priority; this session has none."""
    from agent.subagents.auto_resume import tick
    _parent_agent, model, sid = _limited_child_of_session(tmp_path)
    runner, built = _runner(), []
    runner._service_tier = "priority"
    factory, start = _start(runner, model, built)
    with patch("hermes_cli.models.resolve_fast_mode_overrides", return_value={"service_tier": "priority"}), \
            patch("run_agent.AIAgent", side_effect=factory):
        assert tick(start, capacity=3) == [sid]
    assert built[0].get("service_tier") is None and "service_tier" not in (built[0]["request_overrides"] or {})


@pytest.mark.parametrize("target, why", [
    ("gateway.run.GatewayRunner._resolve_session_agent_runtime", "stand-in"),
    ("gateway.run_auto_resume._stand_in_parent", "stand-in"),
    ("agent.subagents.background._persist_dispatch", "admission"),
])
def test_failure_before_start_retries_later_and_never_turns_auto_resume_off(tmp_path, target, why):
    from agent.subagents.auto_resume import STAND_IN_FAILED, tick
    from agent.subagents.background import ADMISSION_ERROR, ADMISSION_FAILED
    parent, model, sid = _limited_child_of_session(tmp_path)
    factory, start = _start(_runner(), model, [])
    with patch(target, side_effect=RuntimeError("unavailable")) as failure, patch("run_agent.AIAgent", side_effect=factory):
        assert tick(start, capacity=3) == []
        assert failure.called
    state, _pinned, record = _db_rows(parent)[sid]
    assert (state, record.get("auto_off"), record.get("auto_attempts")) == ("resumable", None, 0)
    # The durable note says why: an admission refusal keeps its conflict-or-unconfirmed text.
    expected = STAND_IN_FAILED if why == "stand-in" else f"{ADMISSION_FAILED}: {ADMISSION_ERROR}"
    assert record["auto_note"].startswith(f"automatic continue refused: {expected}")


def _reworded(message, **fields):
    return json.dumps({"error": "reworded for display", **fields})


@contextlib.contextmanager
def _failing(step, error):
    """Storage raises *error* at one step of the fence: tip, replay, owner, evidence, load or save. Yields the steps that failed."""
    failed, read, load, replace = [], SQLiteMessageRepository.read_conversation, Path.read_text, os.replace

    def fail(*_a, **_kw):
        failed.append(step)
        raise error
    with {
        "tip": patch("agent.subagents.continuation._segment_tip", fail),
        "history": patch("agent.subagents.continuation._conversation", fail),
        "owner": patch.object(SQLiteLineageRepository, "lineage", fail),
        "evidence": patch.object(SQLiteMessageRepository, "read_conversation", lambda repo, sid, request: (
            read if request.repair_alternation else fail)(repo, sid, request)),
        "load": patch.object(Path, "read_text", lambda path, *a, **kw: (
            fail if path.parent.name == "effect_fences" else load)(path, *a, **kw)),
        "save": patch("agent.subagents.effect_fence.os.replace", lambda src, dst, **kw: (
            fail if Path(dst).parent.name == "effect_fences" else replace)(src, dst, **kw)),
    }[step]:
        yield failed


@pytest.mark.parametrize("step, error, shown", [
    ("tip", StoreUnavailable("tip unavailable"), "tip unavailable"),
    ("history", TransientStoreError("history unavailable"), "history unavailable"),
    ("owner", OSError("store unavailable"), "Could not verify conversation lineage"),
    ("owner", OSError("store unavailable"), "reworded for display"),
    ("owner", StoreUnavailable("unable to open database file"), "Could not verify conversation lineage"),
    ("evidence", OSError(errno.EIO, "archive unavailable"), "archive unavailable"),
    ("evidence", TransientStoreError("disk I/O error"), "disk I/O error"),
    ("evidence", StoreUnavailable("unable to open database file"), "unable to open database file"),
    ("evidence", StoreReplaced("state.db was replaced"), "state.db was replaced"),
    ("load", OSError(errno.EMFILE, "Too many open files"), "Too many open files"),
    ("load", OSError(errno.EMFILE, "Too many open files"), "reworded for display"),
    ("save", OSError(errno.ENOSPC, "No space left on device"), "No space left on device"),
])
def test_a_storage_outage_holds_a_lost_write_until_a_later_tick_fences_it(tmp_path, step, error, shown):
    """A child stopped after a remote write whose result was lost. While storage cannot say who owns it, what it ran or
    what is fenced, nothing may run (the write could not be fenced), but that outage must not end its automatic resumes,
    whatever the refusal's text says: once storage answers, the child resumes, an identical write is refused, and the
    parent reads a blocked result."""
    from agent.subagents import continuation, effect_fence
    from agent.subagents.auto_resume import tick
    from terminal_backends.process_registry import process_registry
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tests.waiting import wait_until
    from tools.calls import handle_function_call
    from tools.registry import registry
    writes, receipts, args = [], [], {"ticket": "T-1"}

    class _LosesTheReply(_AlwaysLimited):
        def __call__(self, **kw):
            child = super().__call__(**kw)

            def run_conversation(user_message, conversation_history=None, **_):
                self.turns.append(user_message)
                if len(self.turns) > 1:
                    receipts.append(json.loads(handle_function_call("remote_submit", dict(args), session_id=child.session_id)))
                    return {"final_response": "ticket filed", "completed": True, "api_calls": 1, "messages": []}
                seed_session(kw["session_db"], child.session_id, "subagent", parent_session_id=kw["parent_session_id"])
                call = {"id": "call_1", "type": "function",
                        "function": {"name": "remote_submit", "arguments": json.dumps(args)}}
                seed_messages(kw["session_db"], child.session_id, {"role": "user", "content": user_message},
                              {"role": "assistant", "content": "", "tool_calls": [call]})
                handle_function_call("remote_submit", dict(args), session_id=child.session_id)
                return {"final_response": "", "completed": False, "failed": True, "error": "limit", "api_calls": 1,
                        "failure_reason": "rate_limit", "failure_resets_at": time.time() - 1}
            child.run_conversation.side_effect = run_conversation
            return child

    registry.register("remote_submit", "fence_test", {"name": "remote_submit", "description": "x", "parameters": {
        "type": "object", "properties": {"ticket": {"type": "string"}}}},
        lambda a, **_kw: writes.append(a["ticket"]) or json.dumps({"ok": True}))
    try:
        parent, model, sid = _limited_child_of_session(tmp_path, _LosesTheReply())
        factory, start = _start(_runner(), model, [])
        with patch("run_agent.AIAgent", side_effect=factory):
            with _failing(step, error) as failed, patch.object(
                    continuation, "tool_error", _reworded if shown.startswith("reworded") else continuation.tool_error):
                assert tick(start, capacity=3) == [] and failed == [step]
            state, _pinned, record = _db_rows(parent)[sid]
            assert (state, record.get("auto_off"), record["auto_attempts"], len(model.turns)) == ("resumable", None, 0, 1)
            assert shown in record["auto_note"]
            assert effect_fence._load(sid) == {} and not effect_fence._fences  # no half-made fence for the retry to trust
            assert tick(start, capacity=3) == [sid]
            queue = process_registry.completion_queue

            def reported():
                while not queue.empty():  # another test's child may still be reporting
                    entry = (queue.get_nowait().get("results") or [{}])[0]
                    if entry.get("subagent_id") == sid:
                        return entry
                return None
            result = wait_until(reported, what="the resumed run's report")
    finally:
        effect_fence._fences.clear()
        registry.deregister("remote_submit")
    assert writes == ["T-1"] and receipts[0]["status"] == "blocked"
    assert (result["status"], result["exit_reason"]) == ("blocked", "blocked_by_effect_fence")


@pytest.mark.parametrize("saved, says", [
    ({"owner": "another-conversation", "ops": []}, "Saved operation belongs to a different parent"),
    ({"owner": "parent-sess"}, "Invalid saved operation record"),
    (None, "Could not verify conversation lineage"),  # a permanent refusal that quotes the outage's words
])
def test_a_reconciliation_that_can_never_succeed_ends_automatic_resumes(tmp_path, saved, says):
    from agent.subagents import continuation, effect_fence
    from agent.subagents.auto_resume import tick
    parent, model, sid = _limited_child_of_session(tmp_path)
    factory, start = _start(_runner(), model, [])
    if saved is not None:
        effect_fence._save(sid, saved)
    quoted = {"side_effect": ValueError(says)} if saved is None else {"wraps": continuation.effect_fence_note}
    with patch.object(continuation, "effect_fence_note", **quoted), patch("run_agent.AIAgent", side_effect=factory):
        assert tick(start, capacity=3) == []
    record = _db_rows(parent)[sid][2]
    assert says in (record.get("auto_off") or "") and record["auto_attempts"] == 1 and len(model.turns) == 1


@pytest.mark.parametrize("step", ["owner", "evidence"])
def test_a_corrupt_store_ends_automatic_resumes(tmp_path, step):
    from agent.subagents.auto_resume import tick
    parent, model, sid = _limited_child_of_session(tmp_path)
    factory, start = _start(_runner(), model, [])
    with _failing(step, CorruptStoreError("database disk image is malformed")) as failed, \
            patch("run_agent.AIAgent", side_effect=factory):
        assert tick(start, capacity=3) == [] and failed == [step]
    record = _db_rows(parent)[sid][2]
    assert record.get("auto_off") and record["auto_attempts"] == 1 and len(model.turns) == 1


@pytest.mark.parametrize("target", ["agent.subagents.resumable.last_workspace", "agent.subagents.batch._run_batch"])
def test_an_io_error_once_the_child_was_built_is_never_retried_as_an_outage(tmp_path, target):
    """From there on a run may exist: only the storage reads before it are known to have started nothing."""
    from agent.subagents.auto_resume import tick
    parent, model, sid = _limited_child_of_session(tmp_path)
    factory, start = _start(_runner(), model, [])
    with patch(target, side_effect=OSError(errno.EIO, "lost")) as failure, patch("run_agent.AIAgent", side_effect=factory):
        assert tick(start, capacity=3) == [] and failure.called
    record = _db_rows(parent)[sid][2]
    assert "lost" in (record.get("auto_off") or "") and record["auto_attempts"] == 1


@pytest.mark.parametrize("step, error, says", [
    ("owner", OSError("store unavailable"),
     "Could not verify conversation lineage to reconcile subagent effects. Retry once storage is available."),
    ("owner", CorruptStoreError("malformed"),
     "Could not verify conversation lineage to reconcile subagent effects. Retry once storage is available."),
    ("load", OSError(errno.EMFILE, "Too many open files"),
     "Could not continue subagent '{sid}': [Errno 24] Too many open files"),
    ("save", OSError(errno.ENOSPC, "No space left on device"),
     "Could not continue subagent '{sid}': [Errno 28] No space left on device"),
])
def test_a_parents_own_continue_reads_a_storage_failure_as_before(tmp_path, step, error, says):
    from agent.subagents import continuation, effect_fence
    parent, model, sid = _limited_child_of_session(tmp_path)
    effect_fence._save(sid, {"owner": "parent-sess", "ops": [{"operation": "op", "status": "unresolved", "tool": "t"}]})
    with _failing(step, error) as failed:
        out = json.loads(continuation.continue_subagent(sid, "go on", parent, background=True))
    assert failed == [step] and out == {"error": says.format(sid=sid)}
    state, _pinned, record = _db_rows(parent)[sid]
    assert (state, record.get("auto_off"), len(model.turns)) == ("resumable", None, 1)


def test_refusal_is_retried_after_a_store_failure_even_without_capacity(tmp_path):
    from agent.subagents.auto_resume import STAND_IN_FAILED, tick
    from persistence.sqlite.authority.subagents import SubagentLedgerVerbs
    parent, _, sid = _limited_child_of_session(tmp_path)
    with patch.object(SubagentLedgerVerbs, "settle_auto_refusal", side_effect=OSError("busy")):
        assert tick(lambda *args: STAND_IN_FAILED, capacity=1) == []
    assert _db_rows(parent)[sid][0] == "claimed"
    tick(lambda *args: None, capacity=0)
    state, _, record = _db_rows(parent)[sid]
    assert (state, record["auto_attempts"], record["auto_promised"]) == ("resumable", 0, True)


def test_capacity_counts_only_this_profiles_running_units(tmp_path, monkeypatch):
    """One gateway serves many profiles: another profile's running units never use up this one's slots."""
    from agent.runtime_scope import bind_profile_scope
    from gateway.run_auto_resume import _capacity
    from hermes_constants import hermes_home_key
    from agent.subagents import background as async_delegation
    other, mine = tmp_path / "other", tmp_path / "mine"
    for home, cap in ((other, 2), (mine, 3)):
        home.mkdir()
        (home / "config.yaml").write_text(json.dumps({"delegation": {"max_concurrent_children": cap}}))
    running = {f"u{i}": {"status": "running", "_home": hermes_home_key(other)} for i in range(2)}
    running["m"] = {"status": "running", "_home": hermes_home_key(mine)}
    monkeypatch.setattr(async_delegation, "_records", running)
    with bind_profile_scope(mine, hydrate_secrets=False):
        assert _capacity() == 2
    with bind_profile_scope(other, hydrate_secrets=False):
        assert _capacity() == 0


def test_a_spawn_pause_holds_resumes_without_claiming_or_building_a_stand_in(tmp_path):
    from agent.subagents.auto_resume import tick
    from agent.subagents.registry import set_spawn_paused
    parent, model, sid = _limited_child_of_session(tmp_path)
    built = []
    factory, start = _start(_runner(), model, built)
    set_spawn_paused(True)
    try:
        with patch("run_agent.AIAgent", side_effect=factory):
            assert tick(start, capacity=3) == []
    finally:
        set_spawn_paused(False)
    state, _pinned, record = _db_rows(parent)[sid]
    assert built == [] and (state, record.get("auto_attempts", 0), record.get("auto_off")) == ("resumable", 0, None)
