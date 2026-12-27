"""A token in the checkout's remote URL never reaches the terminal, ``logs/update.log`` or a printed report."""

import io
import subprocess

import pytest

from hermes_cli import update_cmd
from hermes_cli.bundle_migration.git_safety import inspect_git_state
from hermes_cli.main_dashboard import _UpdateOutputStream

TOKEN = "ghp_" + "FAKE" * 9


@pytest.mark.parametrize("userinfo", [f"me:{TOKEN}", TOKEN, f"me:it's{TOKEN}"])
def test_remote_url_token_is_never_printed(tmp_path, monkeypatch, capsys, userinfo):
    url = f"https://{userinfo}@github.com/me/hermes-agent.git"
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "remote", "add", "origin", url], check=True)
    monkeypatch.setattr("hermes_cli.main.PROJECT_ROOT", tmp_path)

    update_cmd._prepare_git_command()
    update_cmd._print_fetch_failure(f"fatal: could not read Password for '{url}': terminal prompts disabled")
    printed = capsys.readouterr().out
    assert printed.count("https://github.com/me/hermes-agent.git") == 2 and TOKEN not in printed
    assert inspect_git_state(tmp_path, hermes_home=tmp_path / "home").origin_url == "https://github.com/me/hermes-agent.git"

    terminal, log = io.StringIO(), io.StringIO()
    line = f"  ⚠ Could not fetch history (could not read Password for '{url}'); git@github.com:me/x.git\n"
    _UpdateOutputStream(terminal, log).write(line)
    assert terminal.getvalue() == log.getvalue() == line.replace(f"{userinfo}@", "")
