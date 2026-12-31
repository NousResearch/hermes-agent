"""Printing vault secrets with the Bitwarden CLIs asks first: the values would land in the conversation."""

import pytest

from approval.detection.bitwarden import BitwardenReadMatcher
from approval.detection.parser_budget import ParserBudgetExceeded, parser_budget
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
    "ssh host 'bw export'; echo done",
    # An option value is one shell word, whatever it holds.
    'bw --session "$(cat ~/.bw_session)" get password x',
    'bw --session "$(bw unlock --passwordenv BW_PASSWORD --raw)" list items',
    'bw --session "$(cat "$HOME/my files/session")" get password x',
    'bws --access-token "$(cat token.txt)" secret list',
    "bws --access-token `cat token.txt` secret list",
    "bws --config-file 'my config' secret --output json get 0000-id",
    r"bw --session it\'s get item x",
    "bws --profile secret secret get 0000-id",
    "bw 2>/dev/null get password x",
    # Escaped text inside another quote: here the quote mark opens nothing.
    r"ssh host 'bw --session a\"b get item x'",
    # Windows names, npm's launchers included.
    "bw.exe get password x",
    "bws.exe secret list",
    "./bw.exe export",
    "bw.cmd get password x",
    "bw.ps1 get password x",
    r"& 'C:\tools\bw.exe' get item x",
    r"& 'C:\my tools\bws.exe' secret list",
    # These answer with stored values too.
    "bws secret edit 0000-id --note x",
    "bws secret edit 0000-id --note 'a --value b'",
    "bws secret edit 0000-id --note x\nother --value y",
    "bw move 0000-item 0000-org",
    "bw share 0000-item 0000-org",
    "bw serve --port 8087",
    "bw edit item-collections 0000-item --organizationid 0000-org",
    "bw create attachment --file ./a --itemid 0000-item",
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
    "grep bw list.txt",
    'grep "bw" list',
    "bw.exe status",
    "bws.exe run -- ./deploy.sh",
    "bws secret edit 0000-id --value new",
    "bws secret edit 0000-id --value=new",
    'bws secret edit "$(jq -r .id f.json | head -1)" --value "$(cat new.txt)"',
    "bws secret edit 0000-id --note 'rotated; see OPS-12' --value new",
    "bws secret create KEY value 0000-project",
    "bw create folder e30=",
    'bw --session "$(cat ~/.bw_session)" sync',
    'bw --session "$(cat ~/.bw_session)" status; git stash list',
    'bws --access-token "$(cat token.txt)" project list',
    # The next command is not an argument of this one.
    "which bw\nexport A=1",
    "command -v bw >/dev/null\nexport A=1",
    "bw --version & list",
])
def test_commands_that_print_no_secret_stay_quiet(command):
    assert detect_dangerous_command(command) == (False, None, None)


def test_the_plain_reading_spends_the_scan_budget():
    """Every name reads the options after it again: unpaid, a long run of them takes quadratic time."""
    text = 'bw -a "c -d" ' * 2_000  # as whole words each call ends at the next `bw`, split at blanks it does not
    with parser_budget(text), pytest.raises(ParserBudgetExceeded):
        BitwardenReadMatcher().search(text)
