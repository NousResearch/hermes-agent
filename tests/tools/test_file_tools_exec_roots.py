"""Scheduler files follow the calling session's execution tools."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from run_agent import AIAgent
from terminal_backends import workspace_paths
from tools import schemas
from tools.builtin.files import guards, tool
from tools.calls import handle_function_call


FILES = ["write_file", "patch", "read_file"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    (root / "scripts").mkdir(parents=True)
    (root / "cron").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    return root


def call(name, tools=FILES, **args):
    return json.loads(handle_function_call(name, args, enabled_tools=tools))


def refused(result, path):
    error = result.get("error", "")
    assert str(path) in error and "scheduler" in error and "hermes cron" in error, result


@pytest.mark.parametrize("name", [
    "scripts/a.sh", "cron/jobs.json", "profiles/fresh/scripts/a.sh", "profiles/fresh/cron/jobs.json", "scripts",
])
def test_file_only_write(home, name):
    path = home / name
    refused(call("write_file", path=str(path), content="{}"), path)
    assert not (home / "profiles/fresh").exists()
    assert path.is_dir() if name == "scripts" else not path.exists()


@pytest.mark.platforms("posix")
def test_link_to_scripts(home):
    alias = home.parent / "alias"
    alias.symlink_to(home / "scripts", target_is_directory=True)
    path = alias / "a.sh"
    refused(call("write_file", path=str(path), content="new"), path)
    assert not path.exists()


@pytest.mark.platforms("posix")
def test_delete_link_in_scripts_through_alias(home):
    alias = home.parent / "alias"
    alias.symlink_to(home / "scripts", target_is_directory=True)
    path = alias / "a.sh"
    project = home.parent / "project.txt"
    project.write_text("original", encoding="utf-8")
    path.symlink_to(project)
    refused(call("patch", patch=f"*** Begin Patch\n*** Delete File: {path}\n*** End Patch"), path)
    assert path.is_symlink()


@pytest.mark.platforms("posix")
def test_linked_scheduler_directory(home):
    real = home.parent / "storage"
    (home / "scripts").rename(real)
    (home / "scripts").symlink_to(real, target_is_directory=True)
    path = real / "a.sh"
    refused(call("write_file", path=str(path), content="new"), path)
    assert not path.exists()


@pytest.mark.platforms("posix")
def test_linked_folder_inside_scripts(home):
    storage = home.parent / "storage"
    storage.mkdir()
    (home / "scripts/shared").symlink_to(storage, target_is_directory=True)
    path = home / "scripts/shared/a.sh"
    refused(call("write_file", path=str(path), content="new"), path)
    assert not path.exists()


@pytest.mark.parametrize("operation", ["replace", "add", "update", "delete", "move_from", "move_to"])
def test_file_only_patch(home, operation):
    path = home / "scripts/a.sh"
    other = home.parent / "project.txt"
    source = other if operation == "move_to" else path
    target = path if operation == "move_to" else other
    if operation != "add":
        source.write_text("old\n", encoding="utf-8")
    if operation == "replace":
        result = call("patch", path=str(path), old_string="old", new_string="new")
    else:
        body = {
            "add": f"*** Add File: {path}\n+new",
            "update": f"*** Update File: {path}\n@@\n-old\n+new",
            "delete": f"*** Delete File: {path}",
        }.get(operation, f"*** Move File: {source} -> {target}")
        result = call("patch", patch=f"*** Begin Patch\n{body}\n*** End Patch")
    refused(result, path)
    assert not target.exists()
    if operation == "add":
        assert not source.exists()
    else:
        assert source.read_text(encoding="utf-8") == "old\n"


@pytest.mark.parametrize("tools", [[*FILES, "terminal"], [*FILES, "execute_code"], None])
def test_permitted_write(home, tools, monkeypatch):
    definitions = MagicMock(wraps=schemas.get_tool_definitions)
    monkeypatch.setattr(schemas, "get_tool_definitions", definitions)
    if tools:
        tools = [*tools, "tool_call"]
    homes = MagicMock(side_effect=AssertionError("path work for a session that may write"))
    monkeypatch.setattr(guards, "hermes_credential_homes", homes)
    path = home / "scripts/a.sh"
    result = call("write_file", tools, path=str(path), content="new")
    definitions.assert_not_called()
    assert "error" not in result, result
    assert path.read_text(encoding="utf-8") == "new"


def test_project_write(home, monkeypatch):
    definitions = MagicMock(wraps=schemas.get_tool_definitions)
    monkeypatch.setattr(schemas, "get_tool_definitions", definitions)
    path = home.parent / "scripts/a.sh"
    result = call("write_file", [*FILES, "tool_call"], path=str(path), content="new")
    definitions.assert_not_called()
    assert "error" not in result, result
    assert path.read_text(encoding="utf-8") == "new"


def test_read_script(home):
    path = home / "scripts/a.sh"
    path.write_text("original", encoding="utf-8")
    result = call("read_file", path=str(path))
    assert "original" in result.get("content", ""), result


@pytest.mark.platforms("posix")
def test_new_profile_in_linked_root(home):
    storage = home.parent / "storage"
    storage.mkdir()
    (home / "profiles").symlink_to(storage, target_is_directory=True)
    path = storage / "fresh/scripts/a.sh"
    refused(call("write_file", path=str(path), content="{}"), path)
    assert not (storage / "fresh").exists()


def test_existing_sibling(home):
    sibling = home / "profiles/other"
    sibling.mkdir(parents=True)
    path = sibling / "scripts/a.sh"
    refused(call("write_file", path=str(path), content="{}"), path)
    assert not path.exists()


def test_new_profile_patch_is_atomic(home):
    profile = home / "profiles/fresh"
    paths = [profile / name for name in ("config.yaml", "cron/jobs.json", "scripts/a.sh")]
    body = "\n".join(f"*** Add File: {path}\n+{{}}" for path in paths)
    result = call("patch", patch=f"*** Begin Patch\n{body}\n*** End Patch")
    refused(result, paths[1])
    assert not profile.exists()


@pytest.mark.parametrize("name", [
    "fresh/notes.md", "fresh/skills/x/SKILL.md", "fresh/skills/scripts/a.sh", "cron/notes.md",
])
def test_new_profile_document(home, name):
    path = home / "profiles" / name
    result = call("write_file", path=str(path), content="notes")
    assert "error" not in result, result
    assert path.read_text(encoding="utf-8") == "notes"


@pytest.mark.parametrize("deferred, count", [([], 1), ([], 2), (["terminal"], 1), (["terminal", "execute_code"], 1)])
def test_agent_grant(home, monkeypatch, deferred, count):
    monkeypatch.chdir(home.parent)
    toolsets = ["file"]
    if deferred:
        toolsets.append("terminal")
        if "execute_code" in deferred:
            toolsets.append("code_execution")
    config = {"tools": {"tool_search": {"defer": deferred}}}
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    agent = AIAgent(api_key="placeholder", base_url="http://127.0.0.1:9/v1", model="test-model",
                    enabled_toolsets=toolsets, quiet_mode=True, skip_context_files=True, skip_memory=True)
    assert "write_file" in agent.valid_tool_names
    assert not {"execute_code", "terminal"}.intersection(agent.valid_tool_names)
    if deferred:
        assert "tool_call" in agent.valid_tool_names
    paths = [home / "scripts/one.txt", home / "cron/two.json"][:count]
    calls = []
    for path in paths:
        args = json.dumps({"path": str(path), "content": "{}"})
        function = SimpleNamespace(name="write_file", arguments=args)
        calls.append(SimpleNamespace(id=path.stem, type="function", function=function))
    messages = []
    agent._execute_tool_calls(SimpleNamespace(content="", tool_calls=calls), messages, "grant-test")
    assert len(messages) == count
    for path, message in zip(paths, messages):
        if deferred:
            assert path.exists(), message
            assert path.read_text(encoding="utf-8") == "{}"
        else:
            assert "scheduler" in message["content"], message
            assert not path.exists()


@pytest.mark.parametrize("tools, cached", [(FILES, [*FILES, "terminal"]), (None, FILES)])
def test_grant_ignores_last_schema(home, monkeypatch, tools, cached):
    monkeypatch.setattr(schemas, "_last_resolved_tool_names", cached)
    path = home / "scripts/a.sh"
    result = call("write_file", tools, path=str(path), content="new")
    if tools is None:
        assert path.read_text(encoding="utf-8") == "new", result
    else:
        refused(result, path)
        assert not path.exists()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("tilde", [True, False])
def test_ssh_uses_remote_paths(home, monkeypatch, tilde):
    monkeypatch.setattr(workspace_paths, "_bound_env_type", lambda task_id: "ssh")
    monkeypatch.setattr(workspace_paths, "_ssh_remote_home", lambda task_id: str(home.parent / "remote"))
    monkeypatch.setattr("hermes_constants.get_subprocess_home", lambda: str(home.parent))
    ops = MagicMock()
    ops.write_file.side_effect = OSError("remote writer reached")
    monkeypatch.setattr(tool, "_get_file_ops", lambda task_id: ops)
    if tilde:
        path = f"~/{home.name}/scripts/a.sh"
    else:
        storage = home.parent / "storage"
        (home / "scripts").rename(storage)
        (home / "scripts").symlink_to(storage, target_is_directory=True)
        path = str(storage / "a.sh")
    result = call("write_file", path=path, content="new")
    assert "remote writer reached" in result.get("error", ""), result
    assert not (home / "scripts/a.sh").exists()
