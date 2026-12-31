r"""The home-prefix fold follows the Windows filesystem's case-insensitive comparison.

Regression: the prefix regex was compiled without ``re.IGNORECASE``, so a command that
spelled the resolved home in another case (``c:\users\admin\.bashrc``) stayed unfolded.
The home-relative shell-rc and credential rules require the folded ``~/`` form, so those
writes never prompted on Windows.
"""

import pytest

from approval import floors
from approval.detection import home_fold as approval_home_fold
from approval.detection.patterns import detect_dangerous_command

_PROFILE = r"C:\Users\CaseFoldProbe"


@pytest.mark.platforms("windows")
class TestHomePrefixCaseFold:
    def test_prefix_regex_matches_the_same_path_in_another_case(self):
        pattern = approval_home_fold._home_prefix_fold_regex(_PROFILE, approval_home_fold._path_case_flags())
        assert pattern is not None
        assert pattern.search(r"c:\users\casefoldprobe\.bashrc") is not None

    def test_a_lowercase_absolute_home_folds_to_the_home_rule(self):
        folded = approval_home_fold._fold_home_prefixes(
            r"cp evil c:\users\casefoldprobe\.bashrc", [_PROFILE], "~"
        )
        assert folded == "cp evil ~/.bashrc"

    def test_a_sibling_with_a_longer_name_does_not_fold(self):
        command = r"cp evil c:\users\casefoldprobe-old\.bashrc"
        assert approval_home_fold._fold_home_prefixes(command, [_PROFILE], "~") == command

    @pytest.mark.parametrize("command", [
        r"cp evil c:\users\casefoldprobe\.bashrc",
        "cp evil /C/USERS/casefoldprobe/.netrc",
        "sed -i s/a/b/ c:/users/casefoldprobe/appdata/local/HERMES/config.yaml",
        # The Hermes folder itself, with nothing after it.
        "mv c:/users/casefoldprobe/appdata/local/HERMES c:/old",
    ])
    def test_a_write_to_a_protected_path_in_another_case_asks(self, monkeypatch, command):
        monkeypatch.setenv("HOME", _PROFILE)
        monkeypatch.setenv("USERPROFILE", _PROFILE)
        monkeypatch.setenv("HERMES_HOME", _PROFILE + r"\AppData\Local\hermes")
        assert detect_dangerous_command(command)[0] is True

    @pytest.mark.parametrize(("command", "rule"), [
        (r"rm c:\users\casefoldprobe\x", "delete in root path"),
        (r"cp c:\users\casefoldprobe\.ssh\id_rsa c:\tmp\out", "access to SSH keys (Windows path)"),
        (r"mv c:\users\casefoldprobe\appdata\local\hermes\.env c:\old", "access to Hermes secrets (Windows path)"),
        (r"echo x > c:\users\casefoldprobe\.ssh\config", "access to SSH keys (Windows path)"),
        (r"git checkout -f main && cp x c:\users\casefoldprobe\.bashrc",
         "git checkout --force (discards uncommitted changes)"),
    ])
    def test_a_rule_that_needs_the_path_as_written_keeps_its_name(self, monkeypatch, command, rule):
        """A saved approval holds the rule name, so the ``~/`` spelling must not replace it either."""
        monkeypatch.setenv("HOME", _PROFILE)
        monkeypatch.setenv("USERPROFILE", _PROFILE)
        monkeypatch.setenv("HERMES_HOME", _PROFILE + r"\AppData\Local\hermes")
        assert detect_dangerous_command(command) == (True, rule, rule)

    def test_a_long_harmless_script_is_read_in_full_with_each_fold(self, monkeypatch):
        """Each reading has its own work limit; with a shared one the second reading ran out and asked."""
        monkeypatch.setenv("HOME", _PROFILE)
        monkeypatch.setenv("USERPROFILE", _PROFILE)
        script = "\n".join([r"""v=$(grep -o \"[^\"]*\" c:/users/casefoldprobe/f)"""] * 210)
        assert detect_dangerous_command(script) == (False, None, None)

    def test_a_longer_sibling_of_the_hermes_folder_does_not_ask(self, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", _PROFILE + r"\AppData\Local\hermes")
        assert detect_dangerous_command("mv c:/users/casefoldprobe/appdata/local/HERMES2 c:/old")[0] is False

    @pytest.mark.parametrize("command", [
        r"type 'c:\users\casefoldprobe\secrets\a.txt'",
        r"type 'C:\Users\CaseFoldProbe\secrets\a.txt'",
        r"& 'c:\users\casefoldprobe\secrets\run.exe' --now",
        r"type 'c:\users\casefoldprobe\sec''rets\a.txt'",
        "> 'c:/users/casefoldprobe/secrets/a.txt' echo x",
        "FOO='c:/users/casefoldprobe/secrets' type a",
        r'''bash -c "type $'c:\\\\users\\\\casefoldprobe\\\\secrets\\\\a.txt'"''',
    ])
    def test_a_deny_rule_naming_a_folder_under_the_home_matches_any_case(self, monkeypatch, command):
        """The rule spells the folder out, so the home folded to ``~`` must not be the only text it sees."""
        monkeypatch.setenv("HOME", _PROFILE)
        monkeypatch.setenv("USERPROFILE", _PROFILE)
        rule = "*c:/users/casefoldprobe/secrets*"
        monkeypatch.setattr(floors._ctx, "_get_approval_config", lambda: {"deny": [rule]})
        assert floors._match_user_deny_rule(command) == rule
        assert floors._match_user_deny_rule(command.replace("casefoldprobe", "x").replace("CaseFoldProbe", "x")) is None

    def test_a_deny_rule_with_an_inner_command_matches_any_case(self, monkeypatch):
        monkeypatch.setenv("HOME", _PROFILE)
        monkeypatch.setenv("USERPROFILE", _PROFILE)
        rule = "type *c:/users/casefoldprobe/secrets*"
        monkeypatch.setattr(floors._ctx, "_get_approval_config", lambda: {"deny": [rule]})
        command = "bash -c \"type 'c:\\users\\casefoldprobe\\secrets\\a.txt'\""
        assert floors._match_user_deny_rule(command) == rule

    @pytest.mark.parametrize(("rule", "command"), [
        ("*/c/users/casefoldprobe/my secrets*", r"FOO=/c/users/casefoldprobe/my\ secrets type a"),
        ("*/c/users/casefoldprobe/my secrets*", r"> /c/users/casefoldprobe/my\ secrets/a echo x"),
        ("*> c:/users/casefoldprobe/secrets*", "echo x >| c:/users/casefoldprobe/secrets/a"),
        ("cd * && type *c:/users/casefoldprobe/secrets*", "cd /tmp && type${IFS}c:/users/casefoldprobe/secrets/a"),
        ("*~/appdata/*", r"type C:\Users\CaseFoldProbe\AppData\Local\HERMES\config.yaml"),
        ("*~/.bashrc*", r"cp x c:\users\casefoldprobe\.bashrc"),
        ("*~/.ssh/*", r"cp x c:\users\casefoldprobe\.ssh\id_rsa"),
        ("*~/.hermes/config.yaml*", r"type c:\users\casefoldprobe\appdata\local\HERMES\config.yaml"),
        ("cp ~/* c:/users/casefoldprobe/secrets*",
         r"cp C:\Users\CaseFoldProbe\a c:\users\casefoldprobe\secrets\b"),
    ])
    def test_a_deny_rule_reads_every_spelling_with_the_home_as_written(self, monkeypatch, rule, command):
        monkeypatch.setenv("HOME", _PROFILE)
        monkeypatch.setenv("USERPROFILE", _PROFILE)
        monkeypatch.setenv("HERMES_HOME", _PROFILE + r"\AppData\Local\hermes")
        monkeypatch.setattr(floors._ctx, "_get_approval_config", lambda: {"deny": [rule]})
        assert floors._match_user_deny_rule(command) == rule


@pytest.mark.platforms("linux")
def test_a_path_in_another_case_is_another_path_on_linux(monkeypatch):
    monkeypatch.setenv("HOME", "/home/casefoldprobe")
    assert detect_dangerous_command("cp x /home/casefoldprobe/.bashrc")[0] is True
    assert detect_dangerous_command("cp x /home/CaseFoldProbe/.bashrc")[0] is False
