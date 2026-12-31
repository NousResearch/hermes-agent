"""The home directory by its absolute path is the same delete target as ``~``."""

import pytest

from approval.detection.patterns import _hardline_fallback
from approval.floors import _match_user_deny_rule
from approval.gate import detect_dangerous_command, detect_hardline_command

REFUSED = (True, "recursive delete of home directory")
HOME_DELETES = [
    "rm -rf {home}", 'rm -rf "{home}"', "rm -rf '{home}'", "rm -rf {home}/", "rm -rf {home}/*", 'rm -rf "{home}"/*',
    "sudo rm -rf {home}", "cd /tmp && rm -rf {home}; ls", 'bash -c "rm -rf {home}"', "xargs su -c 'rm -rf {home}'",
    'rm -rf "{home}"/./*', 'rm -rf "{home}"/.*', 'rm -rf "{home}"//', 'rm -rf {home}"/"*', "bash -c 'rm -rf \"{home}\"/*'",
]


@pytest.fixture
def home(tmp_path, monkeypatch):
    path = tmp_path / "john"
    path.mkdir()
    monkeypatch.setenv("HOME", str(path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "data"))
    return str(path)


@pytest.mark.parametrize("command", HOME_DELETES)
def test_deleting_the_absolute_home_is_refused(home, command):
    assert detect_hardline_command(command.format(home=home)) == REFUSED
    assert _hardline_fallback(command.format(home=home)) == REFUSED[1]


@pytest.mark.parametrize("hermes_home", ["{home}", "{parent}"])
@pytest.mark.parametrize("command", HOME_DELETES)
def test_a_home_at_or_below_the_hermes_home_is_refused(home, tmp_path, monkeypatch, command, hermes_home):
    """The Docker image runs with HOME and HERMES_HOME both /opt/data."""
    monkeypatch.setenv("HERMES_HOME", hermes_home.format(home=home, parent=tmp_path))
    assert detect_hardline_command(command.format(home=home)) == REFUSED
    assert _hardline_fallback(command.format(home=home)) == REFUSED[1]


@pytest.mark.parametrize("mode, container, user_home", [("profile", False, "john"), ("auto", True, "link")])
def test_the_home_local_commands_run_with_is_refused(home, tmp_path, monkeypatch, mode, container, user_home):
    """Local commands can get HOME={HERMES_HOME}/home, so that directory is their ``~``."""
    data = tmp_path / "data"
    (data / "home").mkdir(parents=True)
    (tmp_path / "link").symlink_to(data)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "link"))
    monkeypatch.setenv("HOME", str(tmp_path / user_home))
    monkeypatch.setenv("TERMINAL_HOME_MODE", mode)
    monkeypatch.setattr("hermes_constants.is_container", lambda: container)
    for child in (tmp_path / "link/home", data / "home", tmp_path / user_home):
        for command in (f"rm -rf {child}", f'rm -rf "{child}"', f"rm -rf {child}/", f"rm -rf {child}/*"):
            assert detect_hardline_command(command) == REFUSED
            assert _hardline_fallback(command) == REFUSED[1]
        for command in (f"rm -rf {child}/project/build", f"rm -rf {child}_other"):
            assert detect_hardline_command(command)[0] is False
            assert detect_dangerous_command(command)[0] is True


@pytest.mark.parametrize("spelling", ["/c/Hermes/home", "/C/Hermes/home", "C:/Hermes/home", r"C:\Hermes\home"])
def test_the_windows_home_of_local_commands_is_refused_in_every_spelling(home, monkeypatch, spelling):
    """Git Bash writes the drive as /c."""
    monkeypatch.setenv("HERMES_HOME", r"C:\Hermes")
    monkeypatch.setattr("approval.detection.home_fold.get_subprocess_home", lambda: r"C:\Hermes\home")
    for command in (f"rm -rf {spelling}", f'rm -rf "{spelling}"', f"rm -rf {spelling}/", f"rm -rf {spelling}/*"):
        assert detect_hardline_command(command) == REFUSED
        assert _hardline_fallback(command) == REFUSED[1]
    for command in (f"rm -rf {spelling}/project/build", f"rm -rf {spelling}_other"):
        assert detect_hardline_command(command)[0] is False


def test_an_unused_folder_named_home_is_not_refused(home, tmp_path, monkeypatch):
    (tmp_path / "data/home").mkdir(parents=True)
    monkeypatch.setenv("TERMINAL_HOME_MODE", "real")
    assert detect_hardline_command(f"rm -rf {tmp_path}/data/home")[0] is False


def test_the_hermes_home_rules_still_apply_when_it_is_the_home(home, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", home)
    assert detect_hardline_command("rm -rf ~/.hermes")[0] is False
    for command in (f"mv {home} /tmp/x", f"echo x > {home}/config.yaml"):
        assert detect_dangerous_command(command)[0] is True


@pytest.mark.parametrize("tail", ["//", "/./", "/./*", "/../*"])
@pytest.mark.parametrize("user_home", ["{home}", "/root"])
def test_extra_slashes_and_dots_still_name_the_home(home, monkeypatch, user_home, tail):
    """/root is a system directory too: reading it as ``~`` must not lose that refusal."""
    path = user_home.format(home=home)
    monkeypatch.setenv("HOME", path)
    for command in (f"rm -rf {path}{tail}", f"rm -rf ~{tail}", f'rm -rf {path}""{tail}', f'bash -c "rm -rf "{path}"{tail}"'):
        assert detect_hardline_command(command) == REFUSED


def test_a_single_component_home_is_refused(home, monkeypatch):
    monkeypatch.setenv("HOME", "/alice")
    for command in ("rm -rf /alice", 'rm -rf "/alice"', "rm -rf /alice/"):
        assert detect_hardline_command(command) == REFUSED
    for command in ("rm -rf alice", "rm -rf /srv/alice", "rm -rf /alice2"):
        assert detect_hardline_command(command)[0] is False


@pytest.mark.parametrize("command", [
    "rm -rf {home}/project/build", "rm -rf {home}2", "rm -rf {home}-old", "rm -rf /srv{home}", "rm -rf {home}.bak",
    'rm -rf "{home} backup"', "rm -rf '{home} (old)'", "rm -rf {home}\\ backup", 'rm -rf "{home}"-old',
    'rm -rf "{home}"/build', 'rm -rf {home}" backup"', 'rm -rf {home}" (old)"',
    'rm -rf "{home}"/.cache', 'rm -rf "{home}"/./build', 'rm -rf "{home}"/" x"', 'rm -rf "{home}"../', 'rm -rf "{home}"/*.log',
])
def test_other_folders_are_not_refused(home, command):
    assert detect_hardline_command(command.format(home=home))[0] is False
    assert _hardline_fallback(command.format(home=home)) is None


def test_a_relative_folder_spelled_like_the_home_is_not_refused(home, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", home)
    for tail in ("", "/", "/*"):
        assert detect_hardline_command(f"rm -rf {home.lstrip('/')}{tail}")[0] is False


@pytest.mark.parametrize("command", [
    "rm -f {home}*", 'rm "{home}"*', 'rm -f "{home}".bak', 'rm "{home}"-old', "rm -f {home}",
])
def test_deletes_next_to_the_home_still_ask(home, command):
    assert detect_dangerous_command(command.format(home=home))[2] == "delete in root path"


def test_a_deny_rule_with_the_absolute_home_still_matches(home, monkeypatch):
    rule = f"chmod -R 700 {home}"
    monkeypatch.setattr("approval.context._get_approval_config", lambda: {"deny": [rule]})
    assert _match_user_deny_rule(rule) == rule


@pytest.mark.parametrize("command", ["ls -la {home}", "cd {home}", "du -sh {home}", "git -C {home} status"])
def test_naming_the_home_needs_no_approval(home, command):
    assert detect_dangerous_command(command.format(home=home))[0] is False
