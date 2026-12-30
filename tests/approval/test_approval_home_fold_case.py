r"""The home-prefix fold follows the Windows filesystem's case-insensitive comparison.

Regression: the prefix regex was compiled without ``re.IGNORECASE``, so a command that
spelled the resolved home in another case (``c:\users\admin\.bashrc``) stayed unfolded.
The home-relative shell-rc and credential rules require the folded ``~/`` form, so those
writes never prompted on Windows.
"""

import pytest

from approval.detection import home_fold as approval_home_fold
from approval.detection.patterns import detect_dangerous_command

_PROFILE = r"C:\Users\CaseFoldProbe"


@pytest.mark.platforms("windows")
class TestHomePrefixCaseFold:
    def test_prefix_regex_matches_the_same_path_in_another_case(self):
        pattern = approval_home_fold._home_prefix_fold_regex(_PROFILE)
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
