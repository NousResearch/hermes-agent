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


@pytest.mark.parametrize("guard", ["expected_title", "expected_created_at"])
def test_subgoal_add_never_lands_on_a_same_title_goal_set_after_it_was_read(hermes_home, guard):
    """A replacement with the very same text is still another goal: the add is a compare-and-set."""
    stale = GoalManager(session_id="subgoal-cas")
    stale.set("Ship it")
    GoalManager(session_id="subgoal-cas").set("Ship it")  # replaced by another writer, same title

    with pytest.raises(RuntimeError, match="Goal changed while saving"):
        value = stale.state.created_at if guard == "expected_created_at" else "Ship it"
        stale.add_subgoal("For the first round", **{guard: value})
    assert GoalManager(session_id="subgoal-cas").state.subgoals == []


def test_a_same_title_goal_set_again_is_another_round(hermes_home):
    """``expected_created_at`` names the round: the same text set again later refuses edit and add."""
    _validate("goal.edit", {"text": "x", "expected_title": "Ship it", "expected_created_at": 1.5})
    _validate("subgoal.add", {"text": "x", "expected_title": "Ship it", "expected_created_at": 1.5})
    for bad in ({"text": "x", "expected_title": "Ship it", "expected_created_at": True},
                {"index": 1, "expected_created_at": 1.5}):
        with pytest.raises(Exception):
            _validate("goal.edit" if "text" in bad else "subgoal.remove", bad)

    manager = GoalManager(session_id="subgoal-round")
    manager.set("Ship it")
    opened = manager.state.created_at
    manager.state.created_at = opened + 1  # what a replacement with the same text looks like
    manager._save()
    with pytest.raises(ValueError, match="Goal changed"):
        manager.add_subgoal("late", expected_title="Ship it", expected_created_at=opened)
    with pytest.raises(ValueError, match="Goal changed"):
        manager.edit("Ship it twice", expected_title="Ship it", expected_created_at=opened)
    assert manager.add_subgoal("now", expected_title="Ship it", expected_created_at=opened + 1) == "now"


def test_the_session_control_contract_admits_the_goal_round_and_still_names_unknown_keys():
    """Both gateways admit ``session.control`` params through this contract (TUI ``validate_params``
    at dispatch, canonical ``check_params_accepted`` after the handler)."""
    from tui_gateway.contracts.registry import METHODS, check_params_accepted, validate_params

    contract = METHODS["session.control"]
    for action in ("goal.edit", "subgoal.add"):
        params = {"session_id": "s", "action": action,
                  "args": {"text": "x", "expected_title": "Ship it", "expected_created_at": 1.5}}
        assert validate_params(contract, params) == (params, None)
        check_params_accepted(contract, params)  # strict in tests: raises on a contract narrower than the wire
    bogus = {"session_id": "s", "action": "subgoal.add", "args": {"text": "x", "expected_created_by": 1}}
    assert "args.expected_created_by" in validate_params(contract, bogus)[1]
