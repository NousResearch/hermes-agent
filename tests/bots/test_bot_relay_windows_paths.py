"""Windows-path viability of the bot relay waiter (#93590).

``waiter_command`` used to embed the reply path into generated ``python -c`` source, where the
Windows execution layer's backslash folding turned ``C:\\Users`` into a unicode escape and
SyntaxErrored the script. The waiter now takes the path as argv, rewritten to forward slashes:
the tracked local backend runs commands through Git Bash there.
"""

import shlex

import pytest

from bots import relay as bot_relay


ENV = {"id": "d" * 32, "target_handle": "researcher", "target_connection": "ssh-vps"}


@pytest.mark.platforms("windows")
def test_waiter_argv_uses_forward_slashes_on_windows():
    """On native Windows the reply path rides as a forward-slash argv element, like the delivery
    runner's paths: Git Bash runs those, and parses a backslash path as a command name."""
    parts = shlex.split(bot_relay.waiter_command("C:\\Users\\joshu\\.hermes", ENV))

    assert "-c" not in parts and "--wait-reply" in parts
    assert parts[parts.index("--wait-reply") + 1] == f"C:/Users/joshu/.hermes/bot_relay/replies/{ENV['id']}.json"
    assert not any("\\" in part for part in parts)
