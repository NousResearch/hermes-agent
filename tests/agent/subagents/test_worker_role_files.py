"""Worker role files (agent/subagents/roles.py): a broken file refuses only its own route, and approval
writes never lose a concurrent change."""

import threading

import pytest

from agent.delegation_provider import DelegationRouteError


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    roles = tmp_path / "repo" / ".hermes" / "roles"
    roles.mkdir(parents=True)
    return roles


@pytest.mark.parametrize("text", [
    "---\n- toolsets: [web]\n---\nCheck claims.\n",  # a list, not a mapping: the cap would silently vanish
    "---\n1: one\nextra: two\n---\nCheck claims.\n",  # non-string keys next to an unknown key
    "---\ntoolsets: [web\n---\nCheck claims.\n",  # unparseable YAML
])
def test_malformed_role_frontmatter_is_a_route_refusal(project, text):
    from agent.subagents.roles import compile_role
    path = project / "checker.md"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(DelegationRouteError):
        compile_role(path, "project")
    path.unlink()
    path.mkdir()  # unreadable as a file
    with pytest.raises(DelegationRouteError, match="cannot be read"):
        compile_role(path, "project")


def test_concurrent_approve_and_revoke_never_restore_a_revoked_role(project, monkeypatch):
    from agent.subagents import roles
    for name in ("alpha", "beta"):
        (project / f"{name}.md").write_text(f"---\ndescription: {name}\n---\nDo {name}.\n", encoding="utf-8")
    workspace = str(project.parent.parent)
    roles.approve("alpha", workspace)
    real_load = roles._load_approvals
    reading, revoked = threading.Event(), threading.Event()

    def slow_load():
        data = real_load()
        if threading.current_thread().name == "approver":
            reading.set()
            # Hold the stale copy until the revoke finished; with the lock it cannot finish first, so this times out.
            revoked.wait(2)
        return data

    monkeypatch.setattr(roles, "_load_approvals", slow_load)
    approver = threading.Thread(target=roles.approve, args=("beta", workspace), name="approver")
    approver.start()
    assert reading.wait(5)
    roles.revoke("alpha", workspace)
    revoked.set()
    approver.join(10)
    monkeypatch.setattr(roles, "_load_approvals", real_load)
    recorded = real_load()[roles._project_key(workspace)]
    assert "beta" in recorded and "alpha" not in recorded


def test_roles_command_skips_plugin_discovery(monkeypatch):
    import sys
    from hermes_cli.main import _plugin_cli_discovery_needed
    monkeypatch.setattr(sys, "argv", ["hermes", "roles", "list"])
    assert _plugin_cli_discovery_needed() is False
