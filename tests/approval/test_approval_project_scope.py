"""``approvals.project_scope``: a ``project`` answer approves a finding for one git work tree on one
profile, rechecked against the directory each command starts in (EDGE-022)."""
import os
import threading

import pytest

from approval import context as approval_context
from approval import gate as mod
from approval import project_grants
from approval.project_grants import command_workspace, list_project_grants, revoke_project_grants

SESSION_KEY = "test-project-scope"
COMMAND = "rm -rf .git"


@pytest.fixture
def gateway(monkeypatch, tmp_path, native_viewer):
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
    prompts = []
    answers = []

    def notify(data):
        prompts.append(dict(data))
        threading.Thread(target=mod.resolve_gateway_approval, args=(SESSION_KEY, answers.pop(0))).start()

    mod.register_gateway_notify(SESSION_KEY, notify)
    yield config, prompts, answers
    revoke_project_grants()
    mod._gateway_queues.clear()
    mod._gateway_notify_cbs.clear()
    mod._session_approved.clear()


def _repo(path):
    (path / ".git").mkdir(parents=True)
    return path


def _guard(workspace):
    with command_workspace(str(workspace)):
        return mod.check_all_command_guards(COMMAND, "local")


def test_project_grant_covers_only_the_same_work_tree(gateway, tmp_path):
    config, prompts, answers = gateway
    project = _repo(tmp_path / "proj")
    sub = project / "src"
    sub.mkdir()
    sibling = _repo(tmp_path / "proj-sibling")
    nested = _repo(project / "vendor" / "other")
    outside = tmp_path / "unrelated"
    outside.mkdir()
    linked = project / "linked"
    linked.symlink_to(outside, target_is_directory=True)

    answers.append("project")
    assert _guard(project)["approved"] is True
    assert prompts[-1]["allow_project"] is True
    assert prompts[-1]["project_root"] == os.path.realpath(project)
    [grant] = list_project_grants()
    assert grant["root"] == os.path.realpath(project) and grant["source"] == "gateway"

    # Same project (root or a subfolder): covered, no prompt, and labelled as a project grant.
    before = len(prompts)
    for where in (project, sub):
        result = _guard(where)
        assert result["approved"] is True and result["pre_approved"][0]["scope"] == "project"
    assert len(prompts) == before
    # No session grant was left behind, so leaving the project re-asks.
    assert mod._session_approved.get(SESSION_KEY, set()) == set()

    # Sibling repo, nested repo, a folder linked in from elsewhere: each asks again.
    for where in (sibling, nested, linked):
        answers.append("deny")
        assert _guard(where)["approved"] is False
    assert len(prompts) == before + 3

    # Reinitializing Git in the same folder keeps its path and root inode but replaces the project.
    (project / ".git").rename(project / "old-git")
    (project / ".git").mkdir()
    answers.append("deny")
    assert _guard(project)["approved"] is False
    (project / ".git").rmdir()
    (project / "old-git").rename(project / ".git")

    # Recreating the work tree at the same path cannot recover the grant, even on filesystems
    # that immediately recycle the directory inode. These are empty disposable directories.
    replaceable = _repo(tmp_path / "replaceable")
    answers.append("project")
    assert _guard(replaceable)["approved"] is True
    (replaceable / ".git").rmdir()
    replaceable.rmdir()
    _repo(replaceable)
    answers.append("deny")
    assert _guard(replaceable)["approved"] is False

    # Turning the option off and revoking both end coverage.
    config["project_scope"] = False
    answers.append("deny")
    assert _guard(project)["approved"] is False
    config["project_scope"] = True
    assert revoke_project_grants(root=str(project)) == 1
    answers.append("deny")
    assert _guard(project)["approved"] is False


def test_project_is_not_offered_without_opt_in_or_a_project_and_never_widens(gateway, tmp_path):
    config, prompts, answers = gateway
    project = _repo(tmp_path / "proj")
    loose = tmp_path / "loose"
    loose.mkdir()

    # Opt-in off, no work tree, or no workspace named (non-terminal / remote callers): not offered,
    # and a ``project`` answer the card never offered runs once and saves nothing.
    def opted_out():
        config["project_scope"] = False
        try:
            return _guard(project)
        finally:
            config["project_scope"] = True

    for run in (opted_out, lambda: _guard(loose), lambda: mod.check_all_command_guards(COMMAND, "local")):
        answers.append("project")
        assert run()["approved"] is True
        assert "allow_project" not in prompts[-1]
    assert list_project_grants() == []
    assert mod._session_approved.get(SESSION_KEY, set()) == set()

    # Stricter policy still wins inside a granted project: the operator's deny rules and the
    # unattended modes never read project grants.
    answers.append("project")
    assert _guard(project)["approved"] is True
    config["deny"] = [COMMAND]
    blocked = _guard(project)
    assert blocked["approved"] is False and "deny" in blocked["message"].lower()
    config.pop("deny")
    assert project_grants.project_grant_covers([mod._command_findings(COMMAND)[0][0]]) is False  # no workspace
    with command_workspace(str(project)):
        assert mod._unattended_deny(COMMAND, mod._CRON_CTX) is not None
