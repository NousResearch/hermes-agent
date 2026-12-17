"""Project scope belongs to the native submitting viewer's own turn only (#171879): a saved project grant
is reused, a fresh one written, and a binding honoured at execution only there; never on a Telegram
turn, a turn with only a browser/relayed (remote web) viewer, a producer turn or an unattended turn.
The binding also carries the work tree's generation. Synthetic: commands are classified, never run."""
import os
import shutil
import threading

import pytest

from approval import context as approval_context
from approval import gate as mod
from approval.project_grants import command_workspace, list_project_grants, revoke_project_grants

SESSION_KEY = "test-project-viewer"
COMMAND = "rm -rf .git"  # classified only, never executed


@pytest.fixture
def gate(monkeypatch, native_viewer, tmp_path):
    mod._gateway_queues.clear()
    mod._gateway_notify_cbs.clear()
    mod._session_approved.clear()
    for k in ("HERMES_CRON_SESSION", "HERMES_YOLO_MODE", "HERMES_INTERACTIVE", "HERMES_EXEC_ASK"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", SESSION_KEY)
    monkeypatch.setattr(mod, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_config",
                        lambda: {"mode": "manual", "timeout": 60, "project_scope": True})
    answers = []
    mod.register_gateway_notify(SESSION_KEY, lambda data: threading.Thread(
        target=mod.resolve_gateway_approval, args=(SESSION_KEY, answers.pop(0))).start())
    project = tmp_path / "proj"
    (project / ".git").mkdir(parents=True)
    yield native_viewer, answers, project
    revoke_project_grants()
    mod._gateway_queues.clear()
    mod._gateway_notify_cbs.clear()
    mod._session_approved.clear()


def _guard(project):
    with command_workspace(str(project)):
        return mod.check_all_command_guards(COMMAND, "local")


def _holds(binding, project):
    with command_workspace(str(project)):
        return mod.project_binding_holds(binding, SESSION_KEY)


def _remote_web(identity, monkeypatch):
    identity["relayed_login"] = True


def _telegram(identity, monkeypatch):
    from gateway.session_policy import _ACTIVE_POLICY
    _ACTIVE_POLICY.set(type("P", (), {"platform": "telegram", "source": "telegram"})())


def _producer_turn(identity, monkeypatch):
    from gateway.session_ingress import viewer_turn
    viewer_turn.set(None)


def _unattended_turn(identity, monkeypatch):
    monkeypatch.setattr(approval_context, "_unattended_turn_starter", lambda: "a process notice")


@pytest.mark.parametrize("ineligible", [_remote_web, _telegram, _producer_turn, _unattended_turn])
def test_only_the_native_submitting_viewer_reuses_writes_and_executes_project_grants(gate, monkeypatch, ineligible):
    identity, answers, project = gate
    answers.append("project")
    granted = _guard(project)
    binding = granted["project_binding"]
    assert granted["approved"] and len(list_project_grants()) == 1 and _holds(binding, project)
    reused = _guard(project)["project_binding"]
    assert reused["keys"] and _holds(reused, project)

    ineligible(identity, monkeypatch)
    # Execution recheck: neither the answered binding nor the reused one holds off the native turn.
    assert not _holds(binding, project) and not _holds(reused, project)
    if ineligible is _unattended_turn:
        return  # an unattended turn never prompts; the gate resolves it from unattended_mode
    # Reuse: the saved grant no longer pre-approves; the command goes back to a prompt.
    revoke_project_grants()
    answers.append("project")
    fresh = _guard(project)
    # Fresh write: a "project" answer here counts as once, with no grant and no binding.
    assert fresh["approved"] and "project_binding" not in fresh and list_project_grants() == []


def test_project_binding_rechecks_the_work_tree_generation(gate):
    _, answers, project = gate
    answers.append("project")
    binding = _guard(project)["project_binding"]
    assert binding["generation"] and _holds(binding, project)
    # Same path (and root inode), recreated repository: a new generation is a new project.
    shutil.rmtree(project / ".git")
    (project / ".git").mkdir()
    assert os.path.isdir(project) and not _holds(binding, project)
