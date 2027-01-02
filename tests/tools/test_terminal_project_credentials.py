"""Project credentials are discovered at the model-facing terminal boundary."""

import json
import shlex
from pathlib import Path

import pytest

from terminal_backends.process_registry import process_registry
from tools.terminal_tool import terminal_tool

pytestmark = pytest.mark.platforms("linux")
OLD = "demo_project_R91_old"
NEW = "demo_project_R91_new"


@pytest.fixture
def project(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(home))
    work = tmp_path / "repo with spaces"
    (work / ".git").mkdir(parents=True)
    (work / "backend").mkdir()
    (work / ".env").write_text(f"MY_SECRET={OLD}\n")
    return home, work


def execute(command, cwd, task="project-test", **kw):
    return json.loads(terminal_tool(command, workdir=str(cwd), task_id=task, **kw))


def test_first_command_sees_root_dotenv_without_a_startup_scan(project):
    _, root = project
    result = execute("cut -d= -f2 ../.env", root / "backend")
    assert result["exit_code"] == 0
    assert OLD not in result["output"] and "redacted" in result["output"]


def test_project_discovery_covers_commands_that_change_directory(project, tmp_path):
    _, root = project
    result = execute(f"cd {shlex.quote(str(root))} && cut -d= -f2 .env", tmp_path)
    assert result["exit_code"] == 0
    assert OLD not in result["output"] and "redacted" in result["output"]


def test_explicit_filepath_outside_the_workdir(project, tmp_path):
    _, root = project
    result = execute(f"cut -d= -f2 {shlex.quote(str(root / '.env'))}", tmp_path)
    assert result["exit_code"] == 0
    assert OLD not in result["output"] and "redacted" in result["output"]


def test_rotation_and_navigation_do_not_forget_a_session_secret(project, tmp_path):
    _, root = project
    assert OLD not in execute("cut -d= -f2 .env", root)["output"]
    (root / ".env").write_text(f"MY_SECRET={NEW}\n")
    assert NEW not in execute("cut -d= -f2 .env", root)["output"]
    (tmp_path / "result.txt").write_text(f"{OLD}\n{NEW}\n")
    own = execute("cat result.txt", tmp_path)
    other = execute("cat result.txt", tmp_path, task="other-project-session")
    assert OLD not in own["output"] and NEW not in own["output"]
    assert OLD in other["output"] and NEW in other["output"]


def test_workspace_relative_patterns_need_no_new_setting(project):
    home, root = project
    (home / "config.yaml").write_text("security:\n  secret_file_patterns: ['./secrets/*.json']\n")
    (root / "secrets").mkdir()
    (root / "secrets" / "creds.json").write_text(json.dumps({"api_key": NEW}))
    (root / "value.txt").write_text(NEW)
    result = execute("cat ../value.txt", root / "backend")
    assert result["exit_code"] == 0
    assert NEW not in result["output"] and "redacted" in result["output"]


@pytest.mark.parametrize("managed_worker", [False, True])
def test_background_spawns_scrub_with_the_producer_scope(project, monkeypatch, managed_worker):
    home, root = project
    monkeypatch.setattr("agent.runtime_session_store.is_worker_process", lambda: managed_worker)
    result = execute("cut -d= -f2 .env", root, background=True)
    assert result["exit_code"] == 0
    session = process_registry.get(result["session_id"])
    assert session is not None and session._completion_event.wait(10)
    assert OLD not in session.output_buffer and "redacted" in session.output_buffer
    assert not list((home / "logs" / "process-output").glob("*.log"))


def test_project_secrets_are_redacted_before_a_foreground_spill(project, monkeypatch):
    from hermes_constants import hermes_home_key
    from tools import results

    _, root = project
    monkeypatch.setattr(results, "_cached_limits", {hermes_home_key(): {
        "max_bytes": 2000, "max_lines": 2000, "max_line_length": 2000,
    }})
    result = execute("cut -d= -f2 .env; printf '%4096s' pad", root)
    assert result["exit_code"] == 0
    saved = Path(result["full_output_path"]).read_text()
    assert OLD not in saved and "redacted" in saved



def test_a_shell_pipeline_still_receives_the_original_value(project):
    _, root = project
    (root / "expected.txt").write_text(OLD + "\n")
    result = execute("grep MY_SECRET .env | sed 's/^MY_SECRET=//' | cmp -s - expected.txt && echo matched", root)
    assert result["exit_code"] == 0 and result["output"].strip() == "matched"


def test_does_not_scan_templates_nested_repos_or_siblings(project):
    _, root = project
    nested = root / "backend"
    (nested / ".git").write_text("gitdir: ../.git\n")
    (nested / ".env.example").write_text(f"MY_SECRET={NEW}\n")
    (nested / "fixture.txt").write_text(f"{OLD}\n{NEW}\n")
    result = execute("cat fixture.txt", nested)
    assert OLD in result["output"] and NEW in result["output"]


def test_master_switch_can_disable_discovery(project):
    home, root = project
    (home / "config.yaml").write_text("security:\n  redact_secrets: false\n")
    assert OLD in execute("cut -d= -f2 .env", root)["output"]


def test_remote_backend_never_reads_host_cwd(project, monkeypatch):
    from types import SimpleNamespace

    from agent.redact_secret_sources import active_project_values
    from hermes_constants import hermes_home_key
    from terminal_backends import project_credentials as discovery

    _, root = project
    monkeypatch.setattr(discovery, "_collect", lambda *a: pytest.fail("attempted host scan"))
    env = SimpleNamespace(uses_host_filesystem=True, cwd=str(root))
    with discovery.project_credentials(env, "ssh", str(root), "cut -d= -f2 .env", "session", "task"):
        assert active_project_values(hermes_home_key()) == ()


def test_does_not_collect_a_different_profiles_env(project, tmp_path, monkeypatch):
    _, root = project
    default = tmp_path / ".hermes"
    sibling = default / "profiles" / "other"
    sibling.mkdir(parents=True)
    (sibling / ".env").write_text(f"MY_SECRET={NEW}\n")
    (root / "result.txt").write_text(NEW)
    monkeypatch.setenv("HERMES_HOME", str(default))
    # The explicit operand is recognized, but it does not confer authority to register another profile's value.
    result = execute(f"cut -d= -f2 {shlex.quote(str(sibling / '.env'))} >/dev/null; cat result.txt", root)
    assert NEW in result["output"]


def test_session_teardown_releases_old_values(project, tmp_path):
    from tools.terminal_tool import clear_session_cwd, session_cwd_key

    _, root = project
    assert OLD not in execute("cut -d= -f2 .env", root)["output"]
    clear_session_cwd(session_cwd_key("project-test"))
    (tmp_path / "result.txt").write_text(OLD)
    assert OLD in execute("cat result.txt", tmp_path)["output"]


def test_a_remote_shell_heredoc_is_not_a_local_file_operand(project, tmp_path):
    from terminal_backends.project_credentials import _command_paths

    _, root = project
    remote = f"ssh remote <<'EOF'\ncd {shlex.quote(str(root))} && cat .env\nEOF\n"
    assert list(_command_paths(remote, tmp_path)) == []


def test_a_later_command_uses_the_terminal_sessions_inherited_cwd(project):
    _, root = project
    changed = json.loads(terminal_tool(f"cd {shlex.quote(str(root))}", task_id="project-test"))
    assert changed["exit_code"] == 0 and changed["cwd"] == str(root)
    (root / ".env").write_text(f"MY_SECRET={NEW}\n")
    result = json.loads(terminal_tool("cut -d= -f2 .env", task_id="project-test"))
    assert result["exit_code"] == 0
    assert NEW not in result["output"] and "redacted" in result["output"]
