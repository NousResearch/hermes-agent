"""The home directory by its absolute path is the same delete target as ``~``."""

import pytest

from approval.gate import detect_dangerous_command, detect_hardline_command


@pytest.fixture
def home(tmp_path, monkeypatch):
    path = tmp_path / "john"
    path.mkdir()
    monkeypatch.setenv("HOME", str(path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "data"))
    return str(path)


@pytest.mark.parametrize("command", [
    "rm -rf {home}", 'rm -rf "{home}"', "rm -rf '{home}'", "rm -rf {home}/", "rm -rf {home}/*",
    "sudo rm -rf {home}", "cd /tmp && rm -rf {home}; ls",
])
def test_deleting_the_absolute_home_is_refused(home, command):
    assert detect_hardline_command(command.format(home=home)) == (True, "recursive delete of home directory")


@pytest.mark.parametrize("command", [
    "rm -rf {home}/project/build", "rm -rf {home}2", "rm -rf {home}-old", "rm -rf /srv{home}", "rm -rf {home}.bak",
])
def test_other_folders_are_not_refused(home, command):
    assert detect_hardline_command(command.format(home=home))[0] is False


@pytest.mark.parametrize("command", ["ls -la {home}", "cd {home}", "du -sh {home}", "git -C {home} status"])
def test_naming_the_home_needs_no_approval(home, command):
    assert detect_dangerous_command(command.format(home=home))[0] is False
