from hermes_cli.goals.manager import GoalState
from hermes_cli.goals.progress import reconcile, progress_prompt


def test_evidence_survives_restart_and_reopens_on_contradiction():
    state = GoalState(goal="File PRs and record demos")
    published = "All PRs published. " + "Verified. " * 50
    reply = published + "Two recordings left."
    reconcile(state, reply, {"criteria": ["File PRs", "record demos"],
                             "updates": [[1, "done", published], [2, "open", "Two recordings left."]]})
    state = GoalState.from_json(state.to_json())
    assert state.display_subgoals() == ["✓ File PRs", "○ record demos"]
    assert "All PRs published." in progress_prompt(state)
    reconcile(state, "Demos attached.", {"updates": [[2, "done", "Demos attached."]]})
    assert state.display_subgoals() == ["✓ File PRs", "✓ record demos"]
    reconcile(state, "No change.", {"updates": [[1, "open", "fabricated"]]})
    assert state.display_subgoals()[0] == "✓ File PRs"
    reconcile(state, "A PR was withdrawn.", {"updates": [[1, "open", "A PR was withdrawn."]]})
    assert "All PRs published." not in progress_prompt(state)
    assert state.display_subgoals()[0] == "○ File PRs"


def test_no_invented_scope_or_evidence_and_no_recreation_after_clear():
    state = GoalState(goal="Publish results and report costs", subgoals=["Cite sources"])
    reconcile(state, "Pending", {"criteria": ["Publish results", "Delete files"],
                                 "updates": [[1, "done", "approved"], [0, "done", "Pending"]]})
    assert state.subgoals == ["Cite sources"] and not state.evidence
    state.subgoals.clear()
    reconcile(state, "Pending", {"criteria": ["Publish results", "report costs"]})
    assert not state.subgoals
