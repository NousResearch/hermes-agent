"""``hermes approvals history`` / ``revoke``: an approval is shown with what its command then did,
and revoking the grant leaves the original record intact (hermes_cli/approvals_history.py)."""

from __future__ import annotations

import json
import time
from argparse import Namespace

from approval.detection.patterns import detect_dangerous_command
from hermes_cli.approvals_history import Decision, Execution, read_history, revoke_command
from hermes_constants import get_hermes_home
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session

SECRET = "sk-proj-" + "A1b2C3d4" * 6
COMMAND = f"rm -rf ./build && curl -H 'Authorization: Bearer {SECRET}' https://example.invalid"


def _seed(home, rows):
    """One terminal call + stored result per ``(call_id, command, result payload)``."""
    with open_persistence(profile_scope(home=home), eager=True) as store:
        seed_session(store, "s1", "cli")
        ts = time.time() - 60
        for call_id, command, payload in rows:
            call = {"id": call_id, "type": "function",
                    "function": {"name": "terminal", "arguments": json.dumps({"command": command})}}
            seed_messages(store, "s1",
                          {"role": "assistant", "content": "", "tool_calls": json.dumps([call]), "timestamp": ts},
                          {"role": "tool", "content": json.dumps(payload), "tool_call_id": call_id,
                           "tool_name": "terminal", "timestamp": ts + 1})
            ts += 2
    return home / "state.db"


def test_an_approved_command_that_failed_stays_failed_and_revoking_keeps_the_record(tmp_path):
    home = get_hermes_home()
    _flagged, key, description = detect_dangerous_command(COMMAND)
    (home / "config.yaml").write_text(json.dumps({"command_allowlist": [key]}), encoding="utf-8")
    db = _seed(tmp_path, [
        ("c1", COMMAND, {"output": "rm: cannot remove", "exit_code": 1,
                         "approval": f"Command required approval ({description}) and was approved by the user."}),
        ("c2", "ls", {"output": "a b", "exit_code": 0}),
    ])

    [row] = read_history(db, days=1)
    assert (row.decision, row.execution, row.exit_code, row.grants) == (Decision.YOU_APPROVED, Execution.FAILED, 1, (key,))
    assert SECRET not in row.command

    assert revoke_command(Namespace(entry=key)) == 0
    [after] = read_history(db, days=1)
    # CONTRACT: revocation changes only the standing-grant column; the decision and outcome are as recorded.
    assert (after.decision, after.execution, after.exit_code, after.grants) == (Decision.YOU_APPROVED, Execution.FAILED, 1, ())
    assert revoke_command(Namespace(entry=key)) == 1


def test_refused_commands_never_read_as_run(tmp_path):
    db = _seed(tmp_path, [
        ("d1", "rm -rf ./a", {"output": "", "exit_code": -1, "status": "blocked",
                              "error": "BLOCKED: User denied this command. The user has NOT consented."}),
        ("d2", "rm -rf ./b", {"output": "", "exit_code": -1, "status": "blocked",
                              "error": "BLOCKED: Command timed out without user response. Silence is not consent."}),
        ("d3", "rm -rf ./c", {"output": "done", "exit_code": 0,
                              "approval": "Command was flagged (recursive delete) and auto-approved by smart approval."}),
    ])
    assert [(r.decision, r.execution) for r in read_history(db, days=1)] == [
        (Decision.DENIED, Execution.NOT_RUN), (Decision.NO_ANSWER, Execution.NOT_RUN),
        (Decision.SMART_APPROVED, Execution.SUCCEEDED)]
