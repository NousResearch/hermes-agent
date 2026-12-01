"""A gated command named only inside quoted data is not that command (#87973).

`git clean -f` / `hermes update` in a commit message, an `echo` or a search string asked for
approval although nothing runs it; quoted text a command DOES run keeps the prompt.
"""

import pytest

from tools.approval import detect_dangerous_command


@pytest.mark.parametrize("command", [
    'git add -A && git commit -m "rollback: use git clean -fdx to restore the tree"',
    "git commit -m 'docs: mention git clean -f in the README section'",
    'echo "run git clean -fd before rebuilding"',
    'git log --format="%s" | grep "git clean -fdx"',
    "echo 'quote test hermes update quote test'",
    "gh search issues 'hermes update fails'",
])
def test_quoted_mention_is_data(command):
    assert detect_dangerous_command(command) == (False, None, None), command


@pytest.mark.parametrize("command, rule", [
    ("git clean -fdx", "git clean"),
    ("git add -A && git clean -fd", "git clean"),
    ("ssh host 'git clean -fdx'", "git clean"),
    ("git submodule foreach 'git clean -fdx'", "git clean"),
    ("echo 'git clean -fdx' | sh", "git clean"),
    ('git commit -m "$(git clean -fdx)"', "git clean"),
    ("x='git clean -fdx'; $x", "git clean"),
    ("printf -v 'a[$(hermes update)]' '%s' x", "hermes update"),
    ("sh -c 'hermes update'", "hermes update"),
    ("tmux new -d 'hermes update'", "hermes update"),
    ("echo 'hermes update' | xargs env", "hermes update"),
    ("git commit -m 'x' && hermes update", "hermes update"),
])
def test_quoted_text_a_command_runs_stays_gated(command, rule):
    dangerous, _key, description = detect_dangerous_command(command)
    assert dangerous is True, command
    assert description.startswith(rule), (command, description)
