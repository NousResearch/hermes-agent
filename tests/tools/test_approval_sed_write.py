"""The sed `w` script command is a file-write primitive outside the sed -i rules."""

import pytest

from approval.gate import detect_dangerous_command

SENSITIVE = (
    'sed -n "w $HOME/.ssh/config" payload',
    'sed -n "w $HOME/.ssh/authorized_keys" key.pub',
    'sed -n "w $HOME/.hermes/config.yaml" policy.yaml',
    'sed -n "s/x/y/w $HOME/.bashrc" input',
    'sed -n "1w $HOME/.ssh/config" input',
    'sed -n "1,2w $HOME/.ssh/config" input',
    'sed -n "$w $HOME/.ssh/config" input',
    'sed -n "w$HOME/.ssh/config" payload',
    'sed -n "w$HOME/.ssh/authorized_keys" key.pub',
    'sed -n "w$HOME/.hermes/config.yaml" policy.yaml',
    'sed -n "s/x/y/w/etc/passwd" payload',
    'sed -n "w $HOME/.netrc" input',
    'sed -n "w /etc/hosts" input',
)

SAFE = (
    'sed -n "w /tmp/out" input',
    'sed -n "w $HOME/notes.txt" input',
    'sed -n "w$HOME/notes.txt" input',
    'sed -n "w $HOME/.sshx" input',
)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("command", SENSITIVE)
def test_sed_w_to_sensitive_target_is_flagged(command):
    assert detect_dangerous_command(command)[0] is True


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("command", SAFE)
def test_sed_w_to_non_sensitive_target_is_not_flagged(command):
    assert detect_dangerous_command(command) == (False, None, None)
