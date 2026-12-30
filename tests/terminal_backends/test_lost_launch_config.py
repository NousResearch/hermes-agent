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


@pytest.mark.parametrize("launch", [lambda: None, apply_terminal_config_to_env, _launch_cli], ids=["none", "bridge", "cli"])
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


def test_the_repaired_file_counts_without_a_restart():
    _write_config(BROKEN)
    apply_terminal_config_to_env()
    with pytest.raises(TerminalPolicyUnavailable):
        enforce_no_refusal()

    _write_config("terminal:\n  backend: docker\n  docker_image: fixed/image:1\n")
    enforce_no_refusal()

    config = terminal_tool._get_env_config()
    assert (config["env_type"], config["docker_image"]) == ("docker", "fixed/image:1")


@pytest.mark.parametrize("case, backend", [
    ("environment", "local"), ("managed", "docker"), ("good copy", "docker"),
    ("no file", "local"), ("empty file", "local"), ("no terminal section", "local"),
])
def test_a_known_backend_is_used(case, backend, tmp_path, monkeypatch):
    _write_config(BROKEN)
    if case == "environment":
        monkeypatch.setenv("TERMINAL_ENV", "local")
    elif case == "managed":
        (tmp_path / "managed").mkdir()
        (tmp_path / "managed" / "config.yaml").write_text("terminal:\n  backend: docker\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path / "managed"))
    elif case == "good copy":
        _write_config("terminal:\n  backend: docker\n")
        load_config()
        _write_config(BROKEN)
    elif case == "no file":
        (get_hermes_home() / "config.yaml").unlink()
    else:
        _write_config("" if case == "empty file" else "agent:\n  max_turns: 9\n")

    enforce_no_refusal()

    assert terminal_tool._get_env_config()["env_type"] == backend


def test_a_local_terminal_still_runs_when_the_environment_names_it(monkeypatch):
    _write_config(BROKEN)
    monkeypatch.setenv("TERMINAL_ENV", "local")
    assert json.loads(terminal_tool.terminal_tool(command="echo ran"))["output"].strip() == "ran"
