"""``pre_file_write``: a plugin policy sees the resolved targets and decides right before a file tool writes.
Real tools and hook dispatch over a stand-in backend that records what would have been written."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from hermes_cli import plugins, plugins_dispatch
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from tools.builtin.files import tool as ft

KINDS = pytest.mark.parametrize("kind", ["write", "replace", "v4a"])


@pytest.fixture
def policy(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    manager = PluginManager()
    manager._discovered = True
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    root = tmp_path / "work"
    root.mkdir()
    cwd = [root]
    resolve = ft._resolve_or_none
    monkeypatch.setattr(ft, "_resolve_or_none", lambda path, task_id, entry=False:
                        resolve(str(cwd[0] / path), task_id, entry=entry))
    reached = []

    def finish(*args):
        reached.append(args)
        return SimpleNamespace(to_dict=lambda: {"error": "simulated backend result"})
    backend = SimpleNamespace(env=None, write_file=finish, patch_replace=finish, patch_v4a=finish)
    monkeypatch.setattr(ft, "_get_file_ops", lambda task_id="default": backend)
    ctx = PluginContext(PluginManifest(name="file-policy", source="test"), manager)
    yield SimpleNamespace(manager=manager, reached=reached, cwd=cwd, root=root,
                          hook=lambda callback: ctx.register_hook("pre_file_write", callback),
                          say=lambda directive: ctx.register_hook("pre_file_write", lambda **kw: directive))
    manager.unload()


def call(kind, path="notes.txt"):
    if kind == "write":
        return json.loads(ft.write_file_tool(path, "new", task_id="task", session_id="session"))
    if kind == "replace":
        return json.loads(ft.patch_tool(path=path, old_string="old", new_string="new", task_id="task",
                                        session_id="session"))
    return json.loads(ft.patch_tool(
        patch=f"*** Begin Patch\n*** Update File: {path}\n@@\n-old\n+new\n*** End Patch",
        task_id="task", session_id="session"))


@KINDS
def test_a_veto_stops_the_write_and_no_policy_changes_nothing(policy, kind):
    assert "simulated" in call(kind)["error"] and len(policy.reached) == 1
    policy.say({"action": "block", "message": "policy veto"})
    assert "policy veto" in call(kind)["error"] and len(policy.reached) == 1


@KINDS
def test_the_write_uses_what_was_checked_whatever_the_callback_changes(policy, monkeypatch, kind):
    seen = []

    def inspect(**kw):
        assert kw["args"].get("mode") == {"replace": "replace", "v4a": "patch"}.get(kind)
        seen.append((kw["targets"][0]["path"], kw["namespace"], kw["task_id"], kw["session_id"]))
        kw["targets"][0]["path"] = "/decoy"
        kw["args"].update(path="/decoy", content="mutated", new_string="mutated", patch="mutated")
        policy.cwd[0] = policy.root / "other"
        monkeypatch.setattr(ft, "_get_file_ops", lambda *a: pytest.fail("the backend was selected again"))
    policy.hook(inspect)
    call(kind)
    target = str(policy.root / "notes.txt")
    assert seen == [(target, "host", "task", "session")]
    [written] = policy.reached
    if kind == "v4a":
        assert f"*** Update File: {target}\n" in written[0] and "+new" in written[0]
    else:
        assert written[0] == target and written[1 if kind == "write" else 2] == "new"


def test_every_v4a_operation_names_the_path_it_really_changes(policy):
    real, link = policy.root / "real.txt", policy.root / "link.txt"
    real.write_text("old")
    link.symlink_to(real)
    seen = []
    policy.hook(lambda **kw: seen.extend(kw["targets"]) or {"action": "block", "message": "veto"})
    ft.patch_tool(task_id="task", patch="\n".join([
        "*** Begin Patch", "*** Add File: added.txt", "+new", "*** Update File: link.txt", "@@", "-old", "+new",
        "*** Delete File: link.txt", "*** Move File: link.txt -> moved.txt", "*** End Patch"]))
    assert [(t["operation"], t["path"]) for t in seen] == [
        ("add", str(policy.root / "added.txt")), ("update", str(real)), ("delete", str(link)),
        ("move_source", str(link)), ("move_destination", str(policy.root / "moved.txt"))]
    assert not policy.reached


@KINDS
@pytest.mark.parametrize("missing", ["resolution", "host namespace"])
def test_targets_the_policy_cannot_be_told_are_not_written(policy, monkeypatch, kind, missing):
    policy.say(None)
    if missing == "resolution":
        monkeypatch.setattr(ft, "_resolve_or_none", lambda *a, **kw: None)
    else:
        monkeypatch.setattr(ft, "_file_ops_uses_host_paths", lambda ops: False)
    assert "BLOCKED" in call(kind)["error"] and not policy.reached


@pytest.mark.parametrize("directive", [False, "allow", {}, {"action": "modify", "args": {}},
                                       {"action": "approve", "approval_policy": "unknown"}])
def test_a_malformed_directive_blocks(policy, directive):
    policy.say(directive)
    assert "BLOCKED" in call("write")["error"] and not policy.reached


def test_a_raising_or_hung_policy_blocks_and_is_named(policy, monkeypatch):
    def broken(**kw):
        raise RuntimeError("no decision")
    policy.hook(broken)
    assert "no decision" in call("write")["error"]
    monkeypatch.setattr(policy.manager, "_run_hook_callback_bounded", lambda *a: plugins_dispatch._HOOK_SKIPPED)
    assert "pre_file_write plugin" in call("write")["error"]
    assert not policy.reached


@pytest.mark.parametrize("answer", [True, False, None])
def test_an_approve_asks_the_native_gate_and_names_the_target(policy, monkeypatch, answer):
    asked = []

    def gate(tool_name, reason, **kw):
        asked.append(reason)
        if answer is None:
            raise RuntimeError("the gate is unavailable")
        return {"approved": answer, "message": "denied"}
    monkeypatch.setattr("approval.gate.request_tool_approval", gate)
    policy.say({"action": "approve", "message": "review"})
    call("write")
    assert len(asked) == 1 and "review" in asked[0] and str(policy.root / "notes.txt") in asked[0]
    assert len(policy.reached) == (1 if answer else 0)
    policy.say({"action": "block", "message": "veto"})
    assert "veto" in call("write")["error"] and len(asked) == 1


def test_an_approval_policy_the_host_lacks_never_becomes_an_ordinary_approval(policy, monkeypatch):
    monkeypatch.setattr(plugins, "VALID_TOOL_APPROVAL_POLICIES", frozenset(), raising=False)
    monkeypatch.setattr("approval.gate.request_tool_approval", lambda *a, **kw: pytest.fail("asked for less"))
    policy.say({"action": "approve", "approval_policy": "mandatory"})
    assert "unavailable" in call("write")["error"] and not policy.reached


def test_parallel_writes_are_separate_policy_calls(policy):
    both, ids = threading.Barrier(2), []

    def inspect(**kw):
        ids.append(kw["write_id"])
        both.wait(timeout=5)
    policy.hook(inspect)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda name: call("write", name), ["first.txt", "second.txt"]))
    assert len(set(ids)) == 2 and len(policy.reached) == 2


def test_call_identity_comes_from_dispatch_not_from_the_models_arguments(policy):
    from tools.calls import handle_function_call
    seen = []
    policy.hook(lambda **kw: seen.append(kw) or {"action": "block", "message": "veto"})
    handle_function_call("write_file", {"path": "notes.txt", "content": "new", "turn_id": "forged"},
                         task_id="task", session_id="real-session", turn_id="real-turn", tool_call_id="real-call")
    assert (seen[0]["session_id"], seen[0]["turn_id"], seen[0]["tool_call_id"]) == ("real-session", "real-turn", "real-call")
