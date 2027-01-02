"""The shared trigger policy is opt-in. Adapters still establish authorship and authorize the actor."""

import pytest

from gateway.platforms.reaction_triggers import parse_reaction_triggers, reaction_target


@pytest.mark.parametrize("value", [None, False, [], ["", " "], [False], "true", {"👍": "yes"}])
def test_invalid_or_empty_config_never_widens_to_all(value):
    assert reaction_target(parse_reaction_triggers(value), "👍") is None


def test_target_scope_is_independent_of_emoji_filtering():
    selected = parse_reaction_triggers(["👍"])
    assert reaction_target(selected, "😘") is None
    assert reaction_target(selected, "👍") == "own"
    assert reaction_target(selected, "👍", allowlist_on_any=True) == "any"
    assert reaction_target(parse_reaction_triggers(True), "😘", allowlist_on_any=True) == "own"


def test_slack_legacy_forms():
    assert parse_reaction_triggers([], slack_compat=True) == set()
    assert parse_reaction_triggers(":wave:, :eyes:", slack_compat=True) == {"wave", "eyes"}
