"""Parent-facing text for a steer accepted after a child's last delivery boundary.

The child runner decides where the note goes (composed onto an unvalidated summary, or beside an exact
schema-valid one); completion rendering shows the beside case. Both format it here, so rendering does not
depend on the runner."""

# Set on a result entry whose schema-valid summary was kept exact: its ``missed_steer`` is not in the summary
# text, so every notice must render the note beside it, whatever the later schema verdict or status.
MISSED_STEER_BESIDE = "missed_steer_beside"


def missed_steer_note(steer: str) -> str:
    """The parent-facing line for a steer accepted after the child's last delivery boundary."""
    return f"[steer did not land — the subagent finished before it could be delivered: {steer}]"
