"""Scheduler files follow the calling session's execution tools."""

import json

import pytest

from tools.calls import handle_function_call


FILES = ["write_file", "patch", "read_file"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / "home"
    (root / "scripts").mkdir(parents=True)
    (root / "cron").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    return root


def call(name, tools=FILES, **args):
    return json.loads(handle_function_call(name, args, enabled_tools=tools))


def refused(result, path):
    error = result.get("error", "")
    assert str(path) in error and "scheduler" in error and "hermes cron" in error, result


@pytest.mark.parametrize("name", ["scripts/a.sh", "cron/jobs.json", "profiles/other/scripts/a.sh", "scripts"])
def test_file_only_write(home, name):
    path = home / name
    path.parent.mkdir(parents=True, exist_ok=True)
    refused(call("write_file", path=str(path), content="{}"), path)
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
def test_permitted_write(home, tools):
    path = home / "scripts/a.sh"
    result = call("write_file", tools, path=str(path), content="new")
    assert "error" not in result, result
    assert path.read_text(encoding="utf-8") == "new"


def test_project_write(home):
    path = home.parent / "scripts/a.sh"
    result = call("write_file", path=str(path), content="new")
    assert "error" not in result, result
    assert path.read_text(encoding="utf-8") == "new"


def test_read_script(home):
    path = home / "scripts/a.sh"
    path.write_text("original", encoding="utf-8")
    result = call("read_file", path=str(path))
    assert "original" in result.get("content", ""), result
