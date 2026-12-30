"""Printing vault secrets with the Bitwarden CLIs asks first: the values would land in the conversation."""

import pytest

from approval.detection.patterns import detect_dangerous_command

_DESCRIPTION = "read secrets with the Bitwarden CLI (bw/bws)"


@pytest.mark.parametrize("command", [
    "bws secret get 0000-id",
    "bws --output json secret get 0000-id",
    "bws secret list 0000-project",
    "bw get password example.com",
    "bw --session token get item example.com",
    "bw list items --search example",
    "bw export --format json",
    "ssh host 'bw get item example.com'",
])
def test_printing_vault_secrets_asks(command):
    assert detect_dangerous_command(command) == (True, _DESCRIPTION, _DESCRIPTION)


@pytest.mark.parametrize("command", [
    "bws run -- ./deploy.sh",
    "bws project list",
    "bw status",
    "bw sync",
    "bw --version",
    "cat bw-list.txt",
])
def test_commands_that_print_no_secret_stay_quiet(command):
    assert detect_dangerous_command(command) == (False, None, None)
