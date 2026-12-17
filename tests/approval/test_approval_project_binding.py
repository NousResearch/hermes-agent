"""A project-scoped approval (a ``project`` answer or a saved project grant) holds only where it was
given: the terminal rechecks the cwd, project and profile at execution, after the approval wait, for
foreground, background and pty runs, and refuses when it cannot confirm them (EDGE-022).

Synthetic only: the guarded command is never run. Gate cases classify a string; terminal cases stub
the guard verdict and the backend's execute/spawn, so nothing reaches a shell."""
import json
import os
import threading

import pytest

import hermes_constants
from approval import context as approval_context
from approval import gate as mod
from approval.project_grants import active_project, command_workspace, revoke_project_grants

SESSION_KEY = "test-project-binding"
COMMAND = "rm -rf .git"  # classified only, never executed


def _repo(path):
    (path / ".git").mkdir(parents=True)
    return path


@pytest.fixture
def gateway(monkeypatch, native_viewer):
    mod._gateway_queues.clear()
    mod._gateway_notify_cbs.clear()
    mod._session_approved.clear()
    for k in ("HERMES_CRON_SESSION", "HERMES_YOLO_MODE", "HERMES_INTERACTIVE", "HERMES_EXEC_ASK"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "tui")  # project scope: native viewers only
    monkeypatch.setenv("HERMES_SESSION_KEY", SESSION_KEY)
    monkeypatch.setattr(mod, "_YOLO_MODE_FROZEN", False)
    config = {"mode": "manual", "timeout": 60, "project_scope": True}
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: config)
    answers = []

    def notify(data):
        threading.Thread(target=mod.resolve_gateway_approval, args=(SESSION_KEY, answers.pop(0))).start()

    mod.register_gateway_notify(SESSION_KEY, notify)
    yield config, answers
    revoke_project_grants()
    mod._gateway_queues.clear()
    mod._gateway_notify_cbs.clear()
    mod._session_approved.clear()


def test_parent_after_symlink_cannot_borrow_another_worktrees_grant(tmp_path):
    from terminal_backends.approval_verdict import guard_workspace

    left = _repo(tmp_path / "left")
    right = _repo(tmp_path / "right")
    (right / "sub").mkdir()
    link = left / "link"
    link.symlink_to(right / "sub", target_is_directory=True)
    ambiguous = link / ".."
    assert ambiguous.resolve() == right.resolve()
    assert os.path.normpath(ambiguous) == str(left)
    assert guard_workspace("local", lambda: str(ambiguous)) == ""
    assert guard_workspace("local", lambda: str(link)) == str(link)


def _holds(binding, where):
    with command_workspace(str(where)):
        return mod.project_binding_holds(binding, SESSION_KEY)


def test_project_approvals_carry_a_binding_that_rechecks_project_profile_and_grant(gateway, tmp_path, monkeypatch):
    config, answers = gateway
    project = _repo(tmp_path / "proj")
    (project / "src").mkdir()
    sibling = _repo(tmp_path / "sibling")

    # A ``project`` answer binds the offered project; it holds in that project only.
    answers.append("project")
    with command_workspace(str(project)):
        offered = mod.check_all_command_guards(COMMAND, "local")
    binding = offered["project_binding"]
    assert offered["approved"] and binding["root"] == os.path.realpath(project) and binding["keys"] == []
    assert _holds(binding, project) and _holds(binding, project / "src")
    assert not _holds(binding, sibling) and not _holds(binding, tmp_path)

    # A reused grant binds too, naming the keys it covered; revoking the grant ends it.
    with command_workspace(str(project)):
        reused = mod.check_all_command_guards(COMMAND, "local")
    assert reused["pre_approved"][0]["scope"] == "project" and reused["project_binding"]["keys"]
    assert _holds(reused["project_binding"], project)

    # Another profile reading the same directory is another identity.
    real_key = hermes_constants.hermes_home_key
    monkeypatch.setattr(hermes_constants, "hermes_home_key", lambda *a: real_key(*a) + "-other")
    assert not _holds(reused["project_binding"], project)
    monkeypatch.setattr(hermes_constants, "hermes_home_key", real_key)

    revoke_project_grants()
    assert not _holds(reused["project_binding"], project)
    assert not mod.project_binding_holds({"root": None, "keys": []}, SESSION_KEY)  # unnamed: fails closed

    # Defaults: session/once answers and an opted-out profile carry no binding.
    for answer, scope in (("once", True), ("session", False)):
        config["project_scope"] = scope
        answers.append(answer)
        with command_workspace(str(project)):
            plain = mod.check_all_command_guards(COMMAND, "local")
        assert plain["approved"] and "project_binding" not in plain


# --- terminal execution: the binding is rechecked where the command actually starts -----------------


@pytest.fixture
def terminal(monkeypatch, tmp_path, native_viewer):
    """A local terminal whose guard verdict is stubbed and whose backend never runs anything."""
    import tools.terminal_tool as tt
    from terminal_backends.local import LocalEnvironment

    project = _repo(tmp_path / "proj")
    elsewhere = _repo(tmp_path / "elsewhere")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(project))
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"project_scope": True})
    monkeypatch.setattr(LocalEnvironment, "init_session", lambda self, *a, **k: None)
    runs = []

    def fake_execute(self, command, **kwargs):
        runs.append(("foreground", kwargs.get("cwd"), kwargs.get("allow_cwd_fallback")))
        return {"output": "", "returncode": 0}

    def fake_spawn(**kwargs):
        runs.append(("background", kwargs["workdir"], kwargs["effective_pty"]))
        return json.dumps({"output": "Background process started", "exit_code": 0, "error": None})

    monkeypatch.setattr(LocalEnvironment, "execute", fake_execute)
    monkeypatch.setattr(tt, "spawn_background_process", fake_spawn)
    state = {"bind": True, "during_wait": None}

    def fake_guard(command, env_type, has_host_access=False):
        # Runs inside command_workspace(<guarded cwd>), as the real gate does.
        binding = mod._project_binding(active_project(), []) if state["bind"] else None
        if state["during_wait"]:
            state["during_wait"]()  # what changes while the human is deciding
        result = {"approved": True, "user_approved": True, "description": "synthetic"}
        return dict(result, project_binding=binding) if binding else result

    monkeypatch.setattr(tt, "_check_all_guards", fake_guard)
    task = f"binding-{tmp_path.name}"
    yield tt, task, project, elsewhere, runs, state
    from terminal_backends.lifecycle import cleanup_vm
    cleanup_vm(task)


@pytest.mark.parametrize("mode", [{}, {"background": True}, {"background": True, "pty": True}])
def test_terminal_refuses_a_project_approval_whose_cwd_or_profile_changed_during_the_wait(terminal, mode, monkeypatch):
    tt, task, project, elsewhere, runs, state = terminal

    def run():
        return json.loads(tt.terminal_tool(command="echo synthetic", task_id=task, **mode))

    # The session's cwd moves to another repository while the approval is pending: refused, unrun.
    state["during_wait"] = lambda: tt.record_session_cwd(tt.session_cwd_key(task), str(elsewhere))
    tt.record_session_cwd(tt.session_cwd_key(task), str(project))
    refused = run()
    assert refused["status"] == "blocked" and refused["executed"] is False and "project" in refused["error"]
    assert runs == []

    # The profile changes during the wait: refused, unrun.
    real_key = hermes_constants.hermes_home_key
    state["during_wait"] = lambda: monkeypatch.setattr(hermes_constants, "hermes_home_key", lambda *a: "other")
    tt.record_session_cwd(tt.session_cwd_key(task), str(project))
    assert run()["status"] == "blocked" and runs == []
    monkeypatch.setattr(hermes_constants, "hermes_home_key", real_key)

    # Same project after the wait: runs pinned to the checked directory, with no parent fallback.
    state["during_wait"] = None
    assert run().get("status") != "blocked"
    assert runs[-1][1] == str(project) and (runs[-1][0] == "background" or runs[-1][2] is False)

    # Defaults: no project approval, no binding; the foreground keeps its usual fallback and the
    # background spawn keeps resolving its own cwd.
    state["bind"] = False
    run()
    kind, cwd, flag = runs[-1]
    assert cwd is None if kind == "background" else flag is True
