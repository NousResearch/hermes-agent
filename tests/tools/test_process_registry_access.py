"""process_manage session actions are scoped to the caller's identity (#108413).

A session id is not a capability: another conversation that learns a live id must not poll,
kill, or write to it. The caller matches when it owns the process (owner_task_id/task_id), shares
its gateway session_key, or is that session_key's compression continuation.
"""

import json
import os
import shlex
import shutil
import sys
from unittest.mock import MagicMock

import pytest

import approval.context as ac
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tools import process_manage_tool as pm
from terminal_backends import process_owner
from terminal_backends import process_registry as pr
from terminal_backends import process_registry_results as results
from terminal_backends.process_registry import ProcessRegistry, ProcessSession


def _session(owner_task_id="task-a", session_key="key-a", task_id="container-a", exited=True):
    sess = ProcessSession(id="proc_owned1", command="echo hi", task_id=task_id, output_buffer="secret-out")
    sess.owner_task_id = owner_task_id
    sess.session_key = session_key
    sess.exited = exited
    sess.exit_code = 0 if exited else None
    return sess


@pytest.fixture()
def reg(monkeypatch):
    monkeypatch.setattr("hermes_cli.process_identity._update_supervised_pgids", lambda verb, pgids: None)
    registry = ProcessRegistry()
    monkeypatch.setattr(pr, "process_registry", registry)
    monkeypatch.setattr(pm, "process_registry", registry)
    # Compression lineage lookups never touch a real state.db here.
    monkeypatch.setattr(results, "_owns_result", lambda owner, parent: bool(parent) and owner == parent)
    return registry


def _call(monkeypatch, action, task_id, session_key, **args):
    monkeypatch.setattr(ac, "get_current_session_key", lambda default="": session_key)
    return json.loads(pm._handle_process({"action": action, "session_id": "proc_owned1", **args}, task_id=task_id))


def _finished(reg, **kw):
    sess = _session(**kw)
    reg._finished[sess.id] = sess
    return sess


def test_owner_task_id_may_poll(reg, monkeypatch):
    _finished(reg)
    assert _call(monkeypatch, "poll", "task-a", "")["status"] != "not_found"


def test_foreign_task_gets_not_found_identical_to_missing(reg, monkeypatch):
    _finished(reg)
    out = _call(monkeypatch, "poll", "task-b", "key-b")
    assert out == pr._not_found("proc_owned1")
    assert "secret-out" not in json.dumps(out)


def test_foreign_task_cannot_read_log(reg, monkeypatch):
    _finished(reg)
    assert _call(monkeypatch, "log", "task-b", "key-b") == pr._not_found("proc_owned1")


def test_same_session_key_may_poll_across_tasks(reg, monkeypatch):
    """A session-scoped process started by a sibling task is still ours (#29177)."""
    _finished(reg)
    assert _call(monkeypatch, "poll", "task-b", "key-a")["status"] != "not_found"


def test_compression_continuation_keeps_access(reg, monkeypatch):
    monkeypatch.setattr(results, "_owns_result", lambda owner, parent: (owner, parent) == ("key-a-child", "key-a"))
    _finished(reg)
    assert _call(monkeypatch, "poll", "task-b", "key-a-child")["status"] != "not_found"



def test_resumed_api_run_keeps_access_after_compression(monkeypatch):
    """/v1/runs binds task_id to the conversation's live compression tip and the session key to a
    fresh run id, so after a rotation only the task's own lineage ties the caller to its process."""
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session
    monkeypatch.setattr("hermes_cli.process_identity._update_supervised_pgids", lambda verb, pgids: None)
    registry = ProcessRegistry()
    monkeypatch.setattr(pr, "process_registry", registry)
    monkeypatch.setattr(pm, "process_registry", registry)
    with open_persistence(profile_scope()) as store:
        seed_session(store, "api-conv", "api_server", end_reason="compression")
        seed_session(store, "api-conv-tip", "api_server", parent_session_id="api-conv")
    registry._finished["proc_owned1"] = _session(owner_task_id="api-conv", session_key="run-1", task_id="api-conv")
    assert _call(monkeypatch, "poll", "api-conv-tip", "run-2")["status"] != "not_found"
    assert _call(monkeypatch, "poll", "other-conv", "run-3") == pr._not_found("proc_owned1")


def _install(monkeypatch, registry):
    monkeypatch.setattr(pr, "process_registry", registry)
    monkeypatch.setattr(pm, "process_registry", registry)


def _saved_before_compression(by_task):
    """A receipt saved by conversation ``root``, which compression continued as ``tip``."""
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    with open_persistence(profile_scope()) as store:
        seed_session(store, "root", "cli", end_reason="compression")
        seed_session(store, "tip", "cli", parent_session_id="root")
        seed_session(store, "child", "subagent", parent_session_id="root")
    saved = _session(owner_task_id="root" if by_task else "task-a", session_key="run-1" if by_task else "root")
    saved.parent_session_id = "root"
    results.save_completed_result(saved)
    return saved, (("tip", "run-2") if by_task else ("task-b", "tip"))


@pytest.mark.parametrize("by_task", [True, False])
def test_continuation_lists_its_saved_process_after_restart(monkeypatch, by_task):
    from gateway.session_context import scoped_current_session_id

    saved, (task, key) = _saved_before_compression(by_task)
    unrelated = _session()
    unrelated.id = "proc_other"
    unrelated.parent_session_id = "root"
    results.save_completed_result(unrelated)
    live = ProcessRegistry()
    live._finished[saved.id] = saved
    for registry in (live, ProcessRegistry()):
        _install(monkeypatch, registry)
        with scoped_current_session_id("tip"):
            assert _call(monkeypatch, "poll", task, key)["status"] == "exited"
            listed = _call(monkeypatch, "list", task, key)["processes"]
            assert [p["session_id"] for p in listed] == [saved.id]
            assert not _call(monkeypatch, "list", "container-a", "run-2")["processes"]
        with scoped_current_session_id("child"):
            assert not _call(monkeypatch, "list", "child", "child")["processes"]
        assert registry.completion_queue.empty()


@pytest.mark.parametrize("by_task", [True, False])
@pytest.mark.parametrize(("exited", "start_shift", "parent"), [
    (True, 1.0, "root"),
    (False, 0.0, "root"),
    (True, 0.0, "other-conv"),
], ids=["restarted", "still-running", "other-parent"])
def test_same_id_from_another_run_is_not_a_continuation(monkeypatch, by_task, exited, start_shift, parent):
    """Process ids are process-global; only the run the receipt recorded lists by continuation."""
    from gateway.session_context import scoped_current_session_id

    saved, (task, key) = _saved_before_compression(by_task)
    other = _session(owner_task_id=saved.owner_task_id, session_key=saved.session_key, exited=exited)
    other.started_at = saved.started_at + start_shift
    other.parent_session_id = parent
    fresh = ProcessRegistry()
    _install(monkeypatch, fresh)
    with scoped_current_session_id("tip"):
        assert [p["session_id"] for p in _call(monkeypatch, "list", task, key)["processes"]] == [saved.id]
        (fresh._finished if exited else fresh._running)[other.id] = other
        assert not _call(monkeypatch, "list", task, key)["processes"]


def test_shared_container_key_is_not_process_owner(reg, monkeypatch):
    """A default-profile container is shared; its key is not a conversation's raw owner."""
    _finished(reg, task_id="default")
    assert _call(monkeypatch, "poll", "default", "key-b") == pr._not_found("proc_owned1")


def test_unidentified_caller_passes(reg, monkeypatch):
    """Internal plumbing calls the handler without task_id/session_key."""
    _finished(reg)
    assert _call(monkeypatch, "poll", "", "")["status"] != "not_found"


def test_unowned_session_is_actionable(reg, monkeypatch):
    _finished(reg, owner_task_id="", session_key="", task_id="")
    assert _call(monkeypatch, "poll", "task-b", "key-b")["status"] != "not_found"


def test_foreign_task_cannot_kill_running_process(reg, monkeypatch):
    sess = _session(exited=False)
    reg._running[sess.id] = sess
    killed = []
    monkeypatch.setattr(reg, "kill_process", lambda sid, **kw: killed.append(sid) or {"status": "killed"})
    assert _call(monkeypatch, "kill", "task-b", "key-b") == pr._not_found("proc_owned1")
    assert killed == []
    assert _call(monkeypatch, "kill", "task-a", "")["status"] == "killed"
    assert killed == ["proc_owned1"]


@pytest.mark.parametrize("action", ["write", "submit", "close"])
def test_foreign_task_cannot_touch_stdin(reg, monkeypatch, action):
    sess = _session(exited=False)
    sess.process = MagicMock()
    reg._running[sess.id] = sess
    assert _call(monkeypatch, action, "task-b", "key-b", data="x") == pr._not_found("proc_owned1")
    sess.process.stdin.write.assert_not_called()
    sess.process.stdin.close.assert_not_called()


def test_allowed_short_id_acts_on_the_session_that_was_checked(reg, monkeypatch):
    """The action runs on the checked session's FULL id: a prefix that later resolves to another
    conversation's process (the first one finished and was pruned) cannot be retargeted."""
    mine = _session()
    mine.id = "proc_abcd1111aaaa"
    reg._finished[mine.id] = mine
    seen = []
    monkeypatch.setitem(pm._SESSION_ACTIONS, "poll", (lambda sid, args: seen.append(sid) or {"status": "exited"}, False))
    monkeypatch.setattr(ac, "get_current_session_key", lambda default="": "key-a")
    pm._handle_process({"action": "poll", "session_id": "abcd1111"}, task_id="task-a")
    assert seen == ["proc_abcd1111aaaa"]


def test_unresolved_prefix_is_never_dispatched(reg, monkeypatch):
    """An ambiguous prefix passed no ownership check: refuse it rather than let the action
    resolve it again after a prune has made it unique to another conversation's process."""
    for sid, owner in (("proc_abcd1111aaaa", "task-a"), ("proc_abcd1111bbbb", "task-b")):
        sess = _session(owner_task_id=owner, session_key="")
        sess.id = sid
        reg._finished[sid] = sess
    seen = []
    monkeypatch.setitem(pm._SESSION_ACTIONS, "kill", (lambda sid, args: seen.append(sid) or {"status": "killed"}, False))
    monkeypatch.setattr(ac, "get_current_session_key", lambda default="": "")
    out = json.loads(pm._handle_process({"action": "kill", "session_id": "abcd1111"}, task_id="task-a"))
    assert out == pr._not_found("abcd1111")
    assert seen == []


_WAITS = f"{shlex.quote(sys.executable)} -c 'import threading; threading.Event().wait()'"


@pytest.fixture()
def two_profiles(tmp_path):
    """``bound(name)`` runs a block as that profile of one gateway process. Under ``.hermes``, as only the
    ``profiles`` of a Hermes root hold named homes, which no late writer may recreate."""
    from contextlib import contextmanager

    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    @contextmanager
    def bound(name):
        home = tmp_path / ".hermes" / "profiles" / name
        home.mkdir(parents=True, exist_ok=True)
        token = set_hermes_home_override(str(home))
        try:
            yield home
        finally:
            reset_hermes_home_override(token)
    return bound


def test_same_session_id_in_another_profile_is_another_conversation(reg, monkeypatch, two_profiles):
    """An API client names its own session, so ``main`` can exist in two profiles of one gateway:
    each sees and controls only the processes its own profile started."""
    with two_profiles("alice"):
        sess = reg.spawn_local(_WAITS, task_id="main", session_key="main")
    try:
        with two_profiles("bob"):
            assert _call(monkeypatch, "list", "main", "main")["processes"] == []
            for action in pm._SESSION_ACTIONS:
                out = _call(monkeypatch, action, "main", "main", session_id=sess.id, data="x", timeout=1)
                assert out == pr._not_found(sess.id), action
        assert not sess.exited
        with two_profiles("alice"):
            assert [p["session_id"] for p in _call(monkeypatch, "list", "main", "main")["processes"]] == [sess.id]
            assert _call(monkeypatch, "kill", "main", "main", session_id=sess.id)["status"] == "killed"
    finally:
        reg.kill_process(sess.id)


@pytest.mark.parametrize(("recorded", "visible_to_bob"), [(True, False), (False, True)])
def test_recovered_process_keeps_the_profile_its_checkpoint_recorded(reg, monkeypatch, two_profiles, recorded,
                                                                     visible_to_bob):
    """Every profile's checkpoint carries every live process, so the record itself must say whose it is.
    One written before the profile was recorded stays reachable by its ids, as before."""
    with two_profiles("alice"):
        sess = reg.spawn_local(_WAITS, task_id="main", session_key="main")
    try:
        if not recorded:
            sess.owner_home = ""
        with two_profiles("bob") as home:
            reg._write_checkpoint()
            assert (home / "processes.json").exists()
            restarted = ProcessRegistry()
            assert restarted.recover_from_checkpoint() == 1
            _install(monkeypatch, restarted)
            found = _call(monkeypatch, "poll", "main", "main", session_id=sess.id)["status"] != "not_found"
            assert found is visible_to_bob
            assert bool(_call(monkeypatch, "list", "main", "main")["processes"]) is visible_to_bob
        with two_profiles("alice"):
            assert _call(monkeypatch, "poll", "main", "main", session_id=sess.id)["status"] == "running"
    finally:
        reg.kill_process(sess.id)


def test_job_of_a_child_routed_to_another_profile_stays_the_conversations(reg, monkeypatch, two_profiles):
    """A subagent routed to another profile shares the delegating conversation's session key: the parent
    lists and controls its job without a handoff and after one, and so does the child until then."""
    from agent.subagents.routes import delegated_profile_scope

    with two_profiles("other") as other, two_profiles("third") as third:
        pass
    with two_profiles("parent"):
        with delegated_profile_scope(other), delegated_profile_scope(third):  # nested: a child of the child
            sess = reg.spawn_local(_WAITS, task_id="child", session_key="conv")
            assert _call(monkeypatch, "poll", "child", "conv", session_id=sess.id)["status"] == "running"
        try:
            assert [p["session_id"] for p in _call(monkeypatch, "list", "conv", "conv")["processes"]] == [sess.id]
            assert reg.transfer_ownership(sess.id, from_owner="child", to_owner="conv", to_task_id="conv",
                                          to_session_key="conv") is sess
            assert _call(monkeypatch, "poll", "conv", "", session_id=sess.id)["status"] == "running"
            with two_profiles("other"):
                assert _call(monkeypatch, "poll", "conv", "conv", session_id=sess.id) == pr._not_found(sess.id)
            assert _call(monkeypatch, "kill", "conv", "conv", session_id=sess.id)["status"] == "killed"
        finally:
            reg.kill_process(sess.id)


def _status(monkeypatch, *sessions):
    return [_call(monkeypatch, "poll", "conv", "conv", session_id=s.id)["status"] for s in sessions]


@pytest.mark.parametrize("old_name_reused", [False, True])
def test_a_renamed_profile_keeps_its_jobs(reg, monkeypatch, two_profiles, old_name_reused):
    """The jobs follow the directory, also once the old name belongs to a new profile; a conversation
    with the same ids there gets none of them."""
    with two_profiles("old") as old:
        running = reg.spawn_local(_WAITS, task_id="conv", session_key="conv")
        done = reg.spawn_local("true", task_id="conv", session_key="conv")
        reg.wait(done.id, timeout=30)
    try:
        old.rename(old.with_name("new"))
        if old_name_reused:
            with two_profiles("old"):
                assert _status(monkeypatch, running, done) == ["not_found", "not_found"]
                assert _call(monkeypatch, "list", "conv", "conv")["processes"] == []
        else:  # work that outlived the rename still runs under the old path, which is gone
            with two_profiles("other"):
                assert _status(monkeypatch, running, done) == ["not_found", "not_found"]
            token = set_hermes_home_override(str(old))
            try:
                reg._write_checkpoint()  # as a job's reader does when the job ends after the rename
                assert not old.exists()
                assert _status(monkeypatch, running, done) == ["running", "exited"]
            finally:
                reset_hermes_home_override(token)
        with two_profiles("new"):
            assert _status(monkeypatch, running, done) == ["running", "exited"]
            listed = {p["session_id"] for p in _call(monkeypatch, "list", "conv", "conv")["processes"]}
            assert listed == {running.id, done.id}
            assert _call(monkeypatch, "kill", "conv", "conv", session_id=running.id)["status"] == "killed"
    finally:
        reg.kill_process(running.id)


def _directory_ids(monkeypatch, answer):
    """Profile homes report ``answer(path) -> (device, inode)``."""
    from types import SimpleNamespace

    def stat(path):
        device, inode = answer(path)
        return SimpleNamespace(st_dev=device, st_ino=inode)
    monkeypatch.setattr(process_owner, "os", SimpleNamespace(stat=stat, path=os.path))


def test_directory_id_is_the_device_and_the_inode(reg, monkeypatch, two_profiles):
    """Two homes on different filesystems can share an inode number (every btrfs subvolume root is 256),
    and a remount gives the same home another device number."""
    device = {"mine": 7, "other": 8}
    _directory_ids(monkeypatch, lambda path: (device[os.path.basename(path)], 256))
    with two_profiles("mine"):
        sess = reg.spawn_local(_WAITS, task_id="conv", session_key="conv")
    try:
        with two_profiles("other"):
            assert _status(monkeypatch, sess) == ["not_found"]
        device["mine"] = 9
        with two_profiles("mine"):
            assert _status(monkeypatch, sess) == ["running"]
    finally:
        reg.kill_process(sess.id)


def test_filesystem_without_directory_ids_goes_by_the_path(reg, monkeypatch, two_profiles):
    """No id to compare: profiles are still told apart, and a renamed one keeps its jobs."""
    _directory_ids(monkeypatch, lambda path: (1, 0))
    with two_profiles("old") as old:
        sess = reg.spawn_local(_WAITS, task_id="conv", session_key="conv")
    try:
        with two_profiles("other"):
            assert _status(monkeypatch, sess) == ["not_found"]
        old.rename(old.with_name("new"))
        with two_profiles("new"):
            assert _status(monkeypatch, sess) == ["running"]
    finally:
        reg.kill_process(sess.id)


@pytest.mark.parametrize("managed_worker", [False, True])
def test_job_read_back_from_the_checkpoint_after_a_rename(reg, monkeypatch, two_profiles, managed_worker):
    """The checkpoint moves with the home: after a gateway crash, and in the session's next managed worker,
    the job is still the renamed profile's and not the new profile's that took the old name."""
    monkeypatch.setattr("agent.runtime_session_store.is_worker_process", lambda: managed_worker)
    with two_profiles("old") as old:
        sess = reg.spawn_local(_WAITS, task_id="conv", session_key="conv")
        reg._write_checkpoint()
    try:
        old.rename(old.with_name("new"))
        with two_profiles("old"), two_profiles("new"):  # the old name is a new profile now
            restarted = ProcessRegistry()
            assert restarted.recover_from_checkpoint() == 1
        _install(monkeypatch, restarted)
        with two_profiles("old"):
            assert _status(monkeypatch, sess) == ["not_found"]
        with two_profiles("new"):
            assert _status(monkeypatch, sess) == ["running"]
    finally:
        reg.kill_process(sess.id)


@pytest.mark.parametrize("old_name_reused", [False, True])
def test_background_subagent_keeps_its_job_when_its_profile_is_renamed(reg, monkeypatch, two_profiles,
                                                                       old_name_reused):
    """A background unit outlives the rename of its profile and still runs under the old path."""
    import threading

    from agent.subagents import background

    started, renamed, ended, seen = threading.Event(), threading.Event(), threading.Event(), {}

    def unit():
        try:
            sess = reg.spawn_local(_WAITS, task_id="conv", session_key="conv")
            seen["session"] = sess
            started.set()
            assert renamed.wait(60)
            seen["poll"] = _status(monkeypatch, sess)
            seen["list"] = [p["session_id"] for p in _call(monkeypatch, "list", "conv", "conv")["processes"]]
            seen["kill"] = _call(monkeypatch, "kill", "conv", "conv", session_id=sess.id)["status"]
            return {"status": "completed", "summary": "ok"}
        finally:
            ended.set()

    with two_profiles("old") as old:
        got = background.dispatch_async_delegation(goal="g", context=None, toolsets=None, role="leaf", model=None,
                                                   session_key="conv", parent_session_id="conv", runner=unit)
    assert got["status"] == "dispatched", got
    try:
        assert started.wait(60)
        old.rename(old.with_name("new"))
        if old_name_reused:
            with two_profiles("old"):
                assert _status(monkeypatch, seen["session"]) == ["not_found"]
        with two_profiles("new"):  # the conversation that dispatched the unit
            assert _status(monkeypatch, seen["session"]) == ["running"]
    finally:
        renamed.set()
        assert ended.wait(60)
        reg.kill_process(seen["session"].id)
    assert (seen["poll"], seen["list"], seen["kill"]) == (["running"], [seen["session"].id], "killed")


def test_internal_callers_and_plain_lists_still_see_every_profile(reg, monkeypatch, two_profiles):
    """Calls without an identity and the lists behind status bars and liveness scans are not a model's."""
    with two_profiles("alice"):
        sess = reg.spawn_local(_WAITS, task_id="main", session_key="main")
    try:
        with two_profiles("bob"):
            assert _call(monkeypatch, "poll", "", "", session_id=sess.id)["status"] == "running"
            assert [p["session_id"] for p in reg.list_sessions()] == [sess.id]
            assert reg.list_sessions(session_key="main") == [] == reg.list_sessions(task_id="main")
            assert [p["session_id"] for p in reg.list_sessions(session_key="main", home=sess.owner_home)] == [sess.id]
            del sess.owner_home  # an object made before the field existed (gateway updated in place)
            monkeypatch.delattr(ProcessSession, "owner_home")
            assert _call(monkeypatch, "poll", "main", "main", session_id=sess.id)["status"] == "running"
    finally:
        reg.kill_process(sess.id)


def _reread(monkeypatch, session_id):
    """What ``main`` of the active profile gets for a finished process after a gateway restart."""
    from gateway.session_context import scoped_current_session_id

    _install(monkeypatch, ProcessRegistry())
    with scoped_current_session_id("main"):
        listed = [p["session_id"] for p in _call(monkeypatch, "list", "main", "main")["processes"]]
        return _call(monkeypatch, "poll", "main", "main", session_id=session_id)["status"], listed


@pytest.mark.parametrize("ended_by", ["shutdown_sweep", "routed_subagent"])
def test_saved_result_stays_with_the_profile_that_started_the_process(reg, monkeypatch, two_profiles, ended_by):
    """The result is saved by whoever ends the process: a sweep over all profiles, or the reader of a job
    a subagent routed to another profile started. After a restart only the owner reads it."""
    from agent.subagents.routes import delegated_profile_scope
    from gateway.session_context import scoped_current_session_id

    with two_profiles("bob") as bob:
        pass
    with two_profiles("alice"), scoped_current_session_id("main"):
        if ended_by == "shutdown_sweep":
            sess = reg.spawn_local(_WAITS, task_id="main", session_key="main")
        else:
            with delegated_profile_scope(bob):
                sess = reg.spawn_local("true", task_id="main", session_key="main")
                reg.wait(sess.id, timeout=30)
                assert _reread(monkeypatch, sess.id) == ("exited", [sess.id])  # the subagent itself
    with two_profiles("bob"):
        reg.kill_all(source="gateway_shutdown")
        assert _reread(monkeypatch, sess.id) == ("not_found", [])
    with two_profiles("alice") as alice:
        assert _reread(monkeypatch, sess.id) == ("exited", [sess.id])
        shutil.copytree(alice, alice.with_name("copy"))  # the home moves to another disk: a new directory id
        alice.rename(alice.with_name("before"))
        alice.with_name("copy").rename(alice)
        assert _reread(monkeypatch, sess.id) == ("exited", [sess.id])


@pytest.mark.parametrize("old_name_reused", [False, True])
def test_result_of_a_renamed_profile_is_saved_under_its_new_name_only(reg, monkeypatch, two_profiles,
                                                                      old_name_reused):
    from gateway.session_context import scoped_current_session_id

    with two_profiles("alice") as alice, scoped_current_session_id("main"):
        sess = reg.spawn_local(_WAITS, task_id="main", session_key="main")
    alice.rename(alice.with_name("renamed"))
    if old_name_reused:
        with two_profiles("alice"):
            pass
    with two_profiles("bob"):
        assert reg.kill_all(source="gateway_shutdown") == 1
    for name in ("bob", *(["alice"] if old_name_reused else [])):
        with two_profiles(name) as home:
            assert not list(home.glob("logs/process-results/*"))
            assert _reread(monkeypatch, sess.id) == ("not_found", [])
    with two_profiles("renamed"):
        assert _reread(monkeypatch, sess.id) == ("exited", [sess.id])


def test_result_saved_during_a_rename_does_not_recreate_the_old_home(reg, monkeypatch, two_profiles):
    with two_profiles("alice") as alice:
        sess = _finished(reg, owner_task_id="main", session_key="main")
        sess.owner_home = process_owner.profile_record()
    make_dir = results.make_user_dir

    def renamed_just_before(path, **kwargs):
        alice.rename(alice.with_name("renamed"))
        make_dir(path, **kwargs)
    monkeypatch.setattr(results, "make_user_dir", renamed_just_before)
    results.save_completed_result(sess)
    assert not alice.exists()


def test_saving_a_result_from_another_profile_prunes_where_it_wrote(reg, monkeypatch, two_profiles):
    with two_profiles("alice") as alice:
        jobs = [reg.spawn_local("true", task_id="main", session_key="main") for _ in range(2)]
        for sess in jobs:
            reg.wait(sess.id, timeout=30)
    assert len(list(alice.glob("logs/process-results/*"))) == 2
    monkeypatch.setattr(results, "MAX_RETAINED_RESULTS", 1)
    with two_profiles("bob"):
        results.save_completed_result(jobs[0])
    assert [path.stem for path in alice.glob("logs/process-results/*")] == [jobs[0].id]


def test_background_subagent_belongs_to_the_profile_that_dispatched_it(reg, monkeypatch, two_profiles):
    """Its worker can start late, when the profile's name already belongs to a new profile."""
    import threading

    from agent.subagents import background

    ended, seen, submit = threading.Event(), {}, background._submit_counted

    def unit():
        try:
            seen["session"] = reg.spawn_local(_WAITS, task_id="conv", session_key="conv")
            return {"status": "completed", "summary": "ok"}
        finally:
            ended.set()

    def renamed_first(job, pool_size):
        old.rename(old.with_name("new"))
        with two_profiles("old"):
            return submit(job, pool_size)

    monkeypatch.setattr(background, "_submit_counted", renamed_first)
    with two_profiles("old") as old:
        got = background.dispatch_async_delegation(goal="g", context=None, toolsets=None, role="leaf", model=None,
                                                   session_key="conv", parent_session_id="conv", runner=unit)
    assert got["status"] == "dispatched", got
    assert ended.wait(60)
    try:
        with two_profiles("old"):
            assert _status(monkeypatch, seen["session"]) == ["not_found"]
        with two_profiles("new"):
            assert _status(monkeypatch, seen["session"]) == ["running"]
    finally:
        reg.kill_process(seen["session"].id)


@pytest.fixture()
def both_named_main(reg, two_profiles):
    """``{profile: process}``: a conversation called ``main`` in two profiles, each with a running process."""
    started = {}
    for name in ("alice", "bob"):
        with two_profiles(name):
            started[name] = reg.spawn_local(_WAITS, task_id="main", session_key="main")
    yield started
    for sess in started.values():
        reg.kill_process(sess.id)


def _close(agent):
    from agent.client_lifecycle import ClientLifecycleMixin
    ClientLifecycleMixin._close_task_resources(agent, "main")


def _client_disconnects(agent):
    from gateway.platforms.api_server import _reap_disconnected_agent_processes
    _reap_disconnected_agent_processes(agent)


def _chat_stops_the_turn(agent):
    from types import SimpleNamespace

    from gateway.run_agent_cache import GatewayAgentCacheMixin
    runner = SimpleNamespace(
        _peek_session_state=lambda key: SimpleNamespace(turn=SimpleNamespace(agent=agent)),
        _invalidate_session_run_generation=lambda key, reason: 1, _is_session_run_current=lambda key, generation: True)
    GatewayAgentCacheMixin._interrupt_running_turn(runner, "main", interrupt_reason="stop", invalidation_reason="stop")


def _close_after_a_rebuild(agent):
    """Changing the session's tools replaces its agent; closing it then still ends the old one's jobs."""
    import threading
    from types import SimpleNamespace

    from tui_gateway import server
    session = {"session_key": "main", "agent": agent, "history": [], "history_lock": threading.Lock(),
               "history_version": 0}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(server, "_make_agent", lambda *a, **kw: SimpleNamespace(session_id="main"))
        patch.setattr(server, "_open_profile_session_db", lambda home: None)
        server._rebuild_session_agent("sid", session)
    assert session["agent"] is not agent
    _close(session["agent"])


@pytest.mark.parametrize("sweep", [_close, _close_after_a_rebuild, _client_disconnects, _chat_stops_the_turn])
def test_ending_a_conversation_leaves_the_same_named_one_in_another_profile_running(
        two_profiles, both_named_main, sweep):
    """The sweeps run on threads and handlers outside the turn's profile: they still stop the turn's own
    process, and only that one."""
    from types import SimpleNamespace

    from agent.turn_context import _bind_turn_identity

    agent = SimpleNamespace(session_id="main", _gateway_turn_process_task_id="main",
                            _gateway_turn_process_baseline=frozenset(), interrupt=lambda *a, **kw: None)
    with two_profiles("bob"):
        _bind_turn_identity(agent, "main", None, None, None, None)
    sweep(agent)
    assert both_named_main["bob"]._completion_event.wait(30)
    assert not both_named_main["alice"].exited


def _api_turn(agent, monkeypatch):
    from gateway.platforms.api_server import _publish_turn_process_ownership
    _publish_turn_process_ownership(agent, "main")
    return lambda: _client_disconnects(agent)


def _chat_turn(monkeypatch):
    """``(context, worker)`` of a chat turn the real gateway code started, up to handing it to a thread."""
    from gateway.run import GatewayRunner
    from gateway.turn_context import TurnContext

    monkeypatch.setenv("HERMES_AGENT_TIMEOUT", "0")  # the test runs the watchdog itself
    monkeypatch.setattr("gateway.session_runtime_workers.start_turn_worker",
                        lambda runner, worker, holder, run: setattr(worker, "executor_task", MagicMock()))
    ctx = TurnContext(session_id="main", session_key="main")
    return ctx, object.__new__(GatewayRunner)._run_agent_start_turn_worker(ctx, lambda: None)


def _chat_turn_stopped(agent, monkeypatch):
    from gateway.run_turn_runner import TurnRunner

    ctx, _worker = _chat_turn(monkeypatch)
    wiring = MagicMock(_ctx=MagicMock(process_task_id=ctx.process_task_id, process_baseline=ctx.process_baseline,
                                      process_home=ctx.process_home, user_config={}, _status_adapter=None),
                       _approval_owner=None)
    wiring._make_bg_review_callbacks.return_value = (None, None)
    TurnRunner._wire_turn_agent_callbacks(wiring, agent, {}, None, None, None, False)
    return lambda: _chat_stops_the_turn(agent)


def _chat_turn_timed_out(agent, monkeypatch):
    from gateway.run import GatewayRunner, _watch_gateway_turn_inactivity

    ctx, worker = _chat_turn(monkeypatch)
    return lambda: _watch_gateway_turn_inactivity(agent_holder=ctx.agent_holder, timeout=0.01, poll_interval=0.01,
                                                  **GatewayRunner._reaper_kwargs(worker))


@pytest.mark.parametrize("begin", [_api_turn, _chat_turn_stopped, _chat_turn_timed_out])
def test_turn_abandoned_before_its_agent_ran_stops_only_its_profiles_jobs(reg, monkeypatch, two_profiles, begin):
    from types import SimpleNamespace

    agent, jobs = SimpleNamespace(session_id="main", interrupt=lambda *a, **kw: None), {}
    with two_profiles("bob"):
        abandon = begin(agent, monkeypatch)
    try:
        for name in ("alice", "bob"):
            with two_profiles(name):
                jobs[name] = reg.spawn_local(_WAITS, task_id="main", session_key="main")
        abandon()
        assert jobs["bob"]._completion_event.wait(30)
        assert not jobs["alice"].exited
    finally:
        for sess in jobs.values():
            reg.kill_process(sess.id)


def test_a_pending_notice_counts_for_its_own_profiles_session_only(reg, two_profiles):
    """Running, queued and taken off the queue: ``main`` of another profile has nothing to wait for."""
    from agent.completion_notices.awaiting import awaits_notification, release, take_ready
    from terminal_backends.process_owner import conversation_home

    def awaited():
        found = []
        for name in ("alice", "bob"):
            with two_profiles(name):
                found.append(awaits_notification(reg, ["main"], conversation_home()))
        return found

    with two_profiles("alice"):
        sess = reg.spawn_local(_WAITS, task_id="main", session_key="main")
        reg.arm_completion_notice(sess)
    try:
        assert awaited() == [True, False]
    finally:
        reg.kill_process(sess.id)
    assert sess._completion_event.wait(30)
    if reg.completion_queue.empty():
        reg._queue_completion(sess)
    assert awaited() == [True, False]
    taken = take_ready(reg.completion_queue, 0)
    assert len(taken) == 1 and awaited() == [True, False]
    release(taken)
    assert awaited() == [False, False]


def test_finite_turn_takes_only_its_own_profiles_completions(reg, two_profiles):
    """A one-shot or API turn waits for and reads its own jobs, not those of ``main`` in another profile."""
    from agent import turn_finite_completions as finite

    held = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("gateway.session_finite.hold_for_finite_turn", lambda s: held.append(s.id))
        with two_profiles("alice"):
            sess = reg.spawn_local(_WAITS, task_id="main", session_key="main")
            reg.arm_completion_notice(sess)
        try:
            with two_profiles("bob"):
                finite._hold_owned_processes(reg, "main")
                assert reg.wait_for_pending_completions("main", timeout=0.1)["waited"] == []
            assert held == []
            with two_profiles("alice"):
                finite._hold_owned_processes(reg, "main")
                assert reg.wait_for_pending_completions("main", timeout=0.1)["waited"] == [sess.id]
            assert held == [sess.id]
        finally:
            reg.kill_process(sess.id)
        with two_profiles("alice"):
            done = reg.spawn_local("true", task_id="main", session_key="main")
            assert done._completion_event.wait(30)
            reg.arm_completion_notice(done)
        del reg._finished[done.id]  # a long job's record can be dropped before its notice is read
        with two_profiles("bob"):
            assert finite._owned_completion_texts(reg, "main") == []
        with two_profiles("alice"):
            assert len(finite._owned_completion_texts(reg, "main")) == 1


def test_process_viewer_shows_and_stops_only_its_profiles_processes(reg, monkeypatch, two_profiles, both_named_main):
    from tui_gateway import server

    with two_profiles("bob") as bob:
        pass
    session = {"session_key": "main", "profile_home": str(bob)}
    monkeypatch.setattr(server, "_sess", lambda params, rid: (session, None))

    def rpc(name, **params):
        return server._methods[name]("1", {"session_id": "sid", **params})
    alice, bobs = both_named_main["alice"], both_named_main["bob"]
    assert [p["session_id"] for p in rpc("process.list")["result"]["processes"]] == [bobs.id]
    assert rpc("process.kill", process_id=alice.id)["error"]["code"] == 4044
    assert rpc("process.kill", process_id=bobs.id)["result"]["status"] == "killed"
    assert not alice.exited
