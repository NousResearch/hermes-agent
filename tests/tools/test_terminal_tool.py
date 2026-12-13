"""Regression tests for sudo detection and sudo password handling."""

from tools import terminal_tool
from terminal_backends import sudo as terminal_tool_sudo


def setup_function():
    terminal_tool_sudo._reset_cached_sudo_passwords()


def teardown_function():
    terminal_tool_sudo._reset_cached_sudo_passwords()


def test_searching_for_sudo_does_not_trigger_rewrite(monkeypatch):
    monkeypatch.delenv("SUDO_PASSWORD", raising=False)
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)

    command = "rg --line-number --no-heading --with-filename 'sudo' . | head -n 20"
    transformed, sudo_stdin = terminal_tool_sudo._transform_sudo_command(command)

    assert transformed == command
    assert sudo_stdin is None








def test_actual_sudo_command_uses_configured_password(monkeypatch):
    monkeypatch.setenv("SUDO_PASSWORD", "testpass")
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)

    transformed, sudo_stdin = terminal_tool_sudo._transform_sudo_command("sudo apt install -y ripgrep")

    assert transformed == "sudo -S -p '' apt install -y ripgrep"
    assert sudo_stdin == "testpass\n"


def test_explicit_empty_sudo_password_tries_empty_without_prompt(monkeypatch):
    monkeypatch.setenv("SUDO_PASSWORD", "")
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")

    def _fail_prompt(*_args, **_kwargs):
        raise AssertionError("interactive sudo prompt should not run for explicit empty password")

    monkeypatch.setattr(terminal_tool_sudo, "_prompt_for_sudo_password", _fail_prompt)

    transformed, sudo_stdin = terminal_tool_sudo._transform_sudo_command("sudo true")

    assert transformed == "sudo -S -p '' true"
    assert sudo_stdin == "\n"


def test_headless_sudo_never_runs_backend_nopasswd_probe(monkeypatch):
    """No prompt can fire without a UI, so the backend round trip must not be paid."""
    monkeypatch.delenv("SUDO_PASSWORD", raising=False)
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
    terminal_tool.set_sudo_password_callback(None)

    def _fail_probe():
        raise AssertionError("headless sudo must not probe the backend")

    assert terminal_tool_sudo._transform_sudo_command("sudo true", sudo_nopasswd_check=_fail_probe) == (
        "sudo true", None)


def test_validate_workdir_blocks_shell_metacharacters_in_windows_paths():
    assert terminal_tool._validate_workdir(r"C:\Users\Alice\project; rm -rf /")
    assert terminal_tool._validate_workdir(r"C:\Users\Alice\project$(whoami)")
    assert terminal_tool._validate_workdir("C:\\Users\\Alice\\project\nwhoami")


def test_validate_workdir_allows_unicode_filesystem_paths():
    assert terminal_tool._validate_workdir(
        "/Users/alice/Documents/Obs_Hermes_Data/项目-projects/客户拜访"
    ) is None
    assert terminal_tool._validate_workdir("/tmp/テスト") is None
    assert terminal_tool._validate_workdir("/home/jürgen/über projekt") is None


def test_validate_workdir_still_blocks_metachars_in_unicode_paths():
    # Widening to Unicode letters must not open the injection boundary:
    # shell metacharacters and control chars stay rejected even when mixed
    # with non-ASCII path segments.
    assert terminal_tool._validate_workdir("/tmp/テスト; rm -rf /")
    assert terminal_tool._validate_workdir("/tmp/项目$(whoami)")
    assert terminal_tool._validate_workdir("/tmp/über`id`")
    assert terminal_tool._validate_workdir("/tmp/テスト\nwhoami")
    assert terminal_tool._validate_workdir("/tmp/项目|cat /etc/passwd")
    assert terminal_tool._validate_workdir("/tmp/ü\x00ber")


def test_literal_sudo_executables_receive_password_stdin(monkeypatch):
    monkeypatch.setenv("SUDO_PASSWORD", "testpass")
    for prefix in ("", "VAR='a b' ", "env ", "'/usr/bin/env' -i -u UNUSED X=1 ",
                   "env --unset=UNUSED --chdir /tmp -- X=1 ", "env -uUNUSED -C/tmp "):
        for executable in ("sudo", "/usr/bin/sudo", "'/opt/my tools/sudo'", '"/usr/bin/sudo"'):
            command = prefix + executable + " -u root true"
            rewritten, stdin = terminal_tool_sudo._transform_sudo_command(command)
            assert rewritten == prefix + executable + " -S -p '' -u root true"
            assert stdin == "testpass\n"


def test_sudo_rewrite_preserves_env_operands_and_prose(monkeypatch):
    monkeypatch.setenv("SUDO_PASSWORD", "testpass")
    commands = (
        "echo '/usr/bin/sudo true'", "env echo sudo true", "env -u sudo echo ok",
        "env --chdir sudo echo ok", "env --unset=sudo echo ok", "env -- sudo=1 echo ok",
        ">/tmp/sudo echo ok", "env 2>/tmp/sudo echo ok", "env > /tmp/sudo echo ok",
        "/tmp/{a,b}/sudo true", "env X=1 -u UNUSED sudo", "env - -u UNUSED sudo", "env echo /usr/bin/sudo", "/tmp/*/sudo true",
        "env -S 'sudo true'", "env --unknown sudo true", "env --help sudo",
        "bash -c 'sudo true'", "echo ok # prose; /usr/bin/sudo true",
        '"/usr/bin/sudo', "env -u sudo", "env X=sudo", '"X=1" /usr/bin/sudo true',
    )
    for command in commands:
        assert terminal_tool_sudo._transform_sudo_command(command) == (command, None)


def test_count_real_sudo_invocations_ignores_mentions(monkeypatch):
    assert terminal_tool_sudo._count_real_sudo_invocations("grep sudo README.md") == 0
    assert terminal_tool_sudo._count_real_sudo_invocations("sudo a; sudo b") == 2


def test_sudo_1_9_counted_wrong_password_clears_cached_password(monkeypatch):
    """sudo >= 1.9 counts the attempts ("sudo: 1 incorrect password attempt"); the bare-form
    substring only matched after three tries, so a rejected password stayed cached and the
    user was never re-prompted (with `sudo -S` the retry reads EOF, so the count is 1)."""
    monkeypatch.delenv("SUDO_PASSWORD", raising=False)
    output = "Sorry, try again.\n\nsudo: no password was provided\nsudo: 1 incorrect password attempt\n"
    assert terminal_tool_sudo._sudo_wrong_password_failure(output)
    terminal_tool_sudo._set_cached_sudo_password("stale")
    assert terminal_tool_sudo._invalidate_cached_sudo_on_auth_failure("sudo true", output)
    assert terminal_tool_sudo._get_cached_sudo_password() == ""


def test_sudo_wrong_password_failure_matches_all_rejection_forms():
    for output in (
        "sudo: authentication failed",
        "sudo: incorrect password attempt",
        "sudo: 1 incorrect password attempt",
        "sudo: 3 incorrect password attempts",
        "sudo: maximum 3 incorrect authentication attempts",
        "Sorry, try again.",
        "sudo-rs: Authentication failed, try again.",
        "sudo-rs: Incorrect authentication attempt",
        "sudo-rs: Maximum 3 incorrect authentication attempts",
        "[sudo] password for alice: Sorry, try again.",  # sudo's own prompt, no newline after it
        "[sudo: authenticate] Password: sudo-rs: Authentication failed, try again.",
    ):
        assert terminal_tool_sudo._sudo_wrong_password_failure(output), output
    for output in (
        "sudo: no password was provided",
        "sudo: a password is required",
        "sudo: no tty present",
        "apt-get install -y ripgrep",
        "Oct 26 10:00:01 host sudo: alice : 1 incorrect password attempt ; TTY=pts/0",
    ):
        assert not terminal_tool_sudo._sudo_wrong_password_failure(output), output


def test_atexit_cleanup_guards_lifecycle_import_but_drains_loaded_teardown_modules(monkeypatch):
    import sys

    from tools import terminal_tool

    monkeypatch.setattr(terminal_tool, "_active_environments", {})
    monkeypatch.delitem(terminal_tool.__dict__, "drain_teardown_workers", raising=False)
    for mod in ("terminal_backends.lifecycle", "terminal_backends.teardown_scope", "terminal_backends.docker"):
        monkeypatch.delitem(sys.modules, mod, raising=False)

    called = []
    monkeypatch.setattr(terminal_tool, "_lazy", lambda name: (lambda: called.append(name)))

    # Cold exit with no teardown module loaded must skip importing/calling drain_teardown_workers.
    terminal_tool._atexit_cleanup()
    assert called == []

    # Loading teardown_scope or docker without lifecycle must still trigger drain_teardown_workers.
    for mod in ("terminal_backends.teardown_scope", "terminal_backends.docker"):
        called.clear()
        monkeypatch.setitem(sys.modules, mod, object())
        terminal_tool._atexit_cleanup()
        assert called == ["drain_teardown_workers"], mod
        monkeypatch.delitem(sys.modules, mod)
