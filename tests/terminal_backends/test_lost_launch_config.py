"""A process with no terminal scope whose config.yaml cannot be parsed and never loaded (#61882): the
file may have selected a sandbox, so terminal, file and code tools refuse instead of using this host."""

import json
import os

import pytest

from hermes_cli.config import apply_terminal_config_to_env, load_config
from hermes_constants import get_hermes_home
from terminal_backends.terminal_scope import TerminalPolicyUnavailable, enforce_no_refusal
from tools import terminal_tool
from tools.builtin.files.tool import read_file_tool, search_tool, write_file_tool
from tools.code_execution_tool import execute_code

BROKEN = "terminal:\n  backend: docker\n  docker_image: [unclosed\n"


@pytest.fixture(autouse=True)
def _fresh_process(monkeypatch):
    monkeypatch.setattr(terminal_tool, "_terminal_config_bridge_attempted", False)
    for name in [n for n in os.environ if n.startswith("TERMINAL_")]:
        monkeypatch.delenv(name)
    before = dict(os.environ)
    yield
    for name in [n for n in os.environ if n.startswith("TERMINAL_") and n not in before]:
        del os.environ[name]


def _write_config(text: str) -> None:
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(text, encoding="utf-8")


def _launch_cli():
    from hermes_cli.cli_config_load import load_cli_config
    load_cli_config()


LAUNCHES = [lambda: None, apply_terminal_config_to_env, _launch_cli]
LAUNCH_IDS = ["none", "bridge", "cli"]


@pytest.mark.parametrize("launch", LAUNCHES, ids=LAUNCH_IDS)
def test_every_host_reaching_tool_refuses(tmp_path, launch):
    _write_config(BROKEN)
    launch()
    marker, secret = tmp_path / "marker", tmp_path / "note.txt"
    secret.write_text("host-file-text")

    results = {
        "write_file": write_file_tool(str(marker), "x"),
        "read_file": read_file_tool(str(secret)),
        "list": read_file_tool(str(tmp_path)),
        "search_files": search_tool("host-file", path=str(tmp_path)),
        "execute_code": execute_code(f"open({str(marker)!r}, 'w').close()"),
        "terminal": terminal_tool.terminal_tool(command=f"touch {marker}"),
    }

    for name, result in results.items():
        assert "terminal policy unavailable" in result, (name, result)
        assert "config.yaml" in result and "line 4" in result and "host-file-text" not in result, (name, result)
    assert not marker.exists()
    assert "TERMINAL_ENV" not in os.environ


def _first_env_after_repair(monkeypatch, call, repaired: str) -> tuple[str, dict]:
    """``(backend, config)`` the first *call* after the repair builds; nothing is started."""
    created = []

    def create(config, env_type, **kwargs):
        created.append((env_type, config))
        raise RuntimeError("not started in this test")

    monkeypatch.setattr(terminal_tool, "_create_configured_env", create)
    terminal_tool.check_terminal_requirements()  # as at startup: uses up the one-time config bridge
    assert terminal_tool._terminal_config_bridge_attempted
    assert "terminal policy unavailable" in terminal_tool.terminal_tool(command="true")
    assert not created
    _write_config(repaired)
    call()
    return created[0]


@pytest.mark.parametrize("launch", LAUNCHES, ids=LAUNCH_IDS)
@pytest.mark.parametrize("call", [
    lambda: terminal_tool.terminal_tool(command="true"), lambda: read_file_tool("note.txt"),
], ids=["terminal", "read_file"])
def test_the_first_call_after_a_repair_uses_the_named_backend(launch, call, monkeypatch):
    _write_config(BROKEN)
    launch()

    backend, config = _first_env_after_repair(
        monkeypatch, call, "terminal:\n  backend: docker\n  docker_image: fixed/image:1\n")

    assert (backend, config["docker_image"]) == ("docker", "fixed/image:1")


def test_a_repair_to_ssh_does_not_keep_the_launch_folder(monkeypatch):
    _write_config(BROKEN)
    _launch_cli()

    backend, config = _first_env_after_repair(
        monkeypatch, lambda: terminal_tool.terminal_tool(command="true"),
        "terminal:\n  backend: ssh\n  ssh_host: example.test\n  ssh_user: me\n")

    assert (backend, config["cwd"]) == ("ssh", "~")


def test_another_profiles_backend_never_enters_the_process_environment(tmp_path):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    _write_config(BROKEN)
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "config.yaml").write_text("terminal:\n  backend: docker\n", encoding="utf-8")
    token = set_hermes_home_override(str(tmp_path / "other"))
    try:
        enforce_no_refusal()
    finally:
        reset_hermes_home_override(token)

    assert "TERMINAL_ENV" not in os.environ
    with pytest.raises(TerminalPolicyUnavailable):
        enforce_no_refusal()


def _good_copy(tmp_path, monkeypatch):
    _write_config("terminal:\n  backend: docker\n")
    load_config()
    _write_config(BROKEN)


def _managed_backend(tmp_path, monkeypatch):
    (tmp_path / "managed").mkdir()
    (tmp_path / "managed" / "config.yaml").write_text("terminal:\n  backend: docker\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path / "managed"))


@pytest.mark.parametrize("arrange, backend", [
    pytest.param(lambda tmp, mp: mp.setenv("TERMINAL_ENV", "local"), "local", id="environment"),
    pytest.param(_managed_backend, "docker", id="managed"),
    pytest.param(_good_copy, "docker", id="good-copy"),
    pytest.param(lambda tmp, mp: (get_hermes_home() / "config.yaml").unlink(), "local", id="no-file"),
    pytest.param(lambda tmp, mp: _write_config(""), "local", id="empty-file"),
    pytest.param(lambda tmp, mp: _write_config("agent:\n  max_turns: 9\n"), "local", id="no-terminal-section"),
])
def test_a_known_backend_is_used(arrange, backend, tmp_path, monkeypatch):
    _write_config(BROKEN)
    arrange(tmp_path, monkeypatch)

    enforce_no_refusal()

    assert terminal_tool._get_env_config()["env_type"] == backend


def test_a_local_terminal_still_runs_when_the_environment_names_it(monkeypatch):
    _write_config(BROKEN)
    monkeypatch.setenv("TERMINAL_ENV", "local")
    assert json.loads(terminal_tool.terminal_tool(command="echo ran"))["output"].strip() == "ran"
