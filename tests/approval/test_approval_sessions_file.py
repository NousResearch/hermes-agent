"""An agent applying or undoing a chat filing plan asks the user first; previewing one does not.

`hermes sessions file apply|undo <id>` renames, moves and archives the user's chats from the diff
`hermes sessions file preview` printed under that id, so the agent's run of it goes through the
user's approval like `hermes config set approvals.*`. Only the invocation is gated: preview writes
nothing, and a read or mention of the text is not a run.
"""

import pytest

from approval.detection.patterns import _iter_dangerous_descriptions

RULE = "apply or undo a chat filing plan (renames, moves, archives chats)"


@pytest.mark.parametrize(("command", "gated"), [
    ("hermes sessions file apply 3f9a1c0e7b21 --yes", True),
    ("hermes sessions file undo 3f9a1c0e7b21 --yes", True),
    ("hermes -p work sessions file apply 3f9a1c0e7b21", True),
    ("hermes sessions -p work file undo 3f9a1c0e7b21", True),
    ("HERMES_HOME=/srv/h python -m hermes_cli.main sessions file apply 3f9a1c0e7b21 --yes", True),
    ("cd ~/notes && hermes sessions file apply 3f9a1c0e7b21 --yes", True),
    ("hermes sessions file preview plan.json --json", False),
    ("hermes sessions file --help", False),
    ("grep -r 'hermes sessions file apply' docs/", False),
    ("echo 'next: hermes sessions file apply 3f9a1c0e7b21'", False),
])
def test_only_apply_and_undo_invocations_ask(command, gated):
    assert (RULE in set(_iter_dangerous_descriptions(command, only=frozenset({RULE})))) is gated
