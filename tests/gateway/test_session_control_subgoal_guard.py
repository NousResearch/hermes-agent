"""Desktop's Add criterion names the goal it was opened against; the gateway path honours it."""

import pytest

from gateway.session_control_actions import _validate
from hermes_cli.goals import GoalManager


def test_subgoal_add_carries_the_goal_title_and_a_replaced_goal_refuses_it(hermes_home):
    _validate("subgoal.add", {"text": "criterion", "expected_title": "Ship it"})
    with pytest.raises(Exception):
        _validate("subgoal.remove", {"index": 1, "expected_title": "Ship it"})

    manager = GoalManager(session_id="subgoal-guard")
    manager.set("Replacement goal")
    with pytest.raises(ValueError, match="Goal changed"):
        manager.add_subgoal("For the old goal", expected_title="Ship it")
    assert manager.add_subgoal("For this goal", expected_title="Replacement goal") == "For this goal"
    assert manager.state.subgoals == ["For this goal"]


def test_subgoal_add_never_lands_on_a_same_title_goal_set_after_it_was_read(hermes_home):
    """A replacement with the very same text is still another goal: the add is a compare-and-set."""
    stale = GoalManager(session_id="subgoal-cas")
    stale.set("Ship it")
    GoalManager(session_id="subgoal-cas").set("Ship it")  # replaced by another writer, same title

    with pytest.raises(RuntimeError, match="Goal changed while saving"):
        stale.add_subgoal("For the first round", expected_title="Ship it")
    assert GoalManager(session_id="subgoal-cas").state.subgoals == []
