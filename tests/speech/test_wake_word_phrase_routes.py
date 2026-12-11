"""Multi-agent wake phrases: which agent each phrase wakes, wherever the listener was armed."""

from pathlib import Path

import pytest

from hermes_cli.profiles import get_profile_dir
from speech.wake_word.phrases import enrolled_profile_phrases, wake_display_key, wake_phrase_key, wake_phrase_routes


def _config(profile: str, text: str) -> None:
    home = Path(get_profile_dir(profile))
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(text, encoding="utf-8")


def _enable_wake(profile: str, **wake) -> None:
    lines = ["wake_word:", "  enabled: true", *(f"  {k}: {v}" for k, v in wake.items())]
    _config(profile, "\n".join(lines) + "\n")


@pytest.fixture
def armed_by(monkeypatch):
    """Arm the listener under *profile*: this process runs as that agent, as the gateway does."""
    def arm(profile: str) -> None:
        home = Path(get_profile_dir(profile))
        home.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("HERMES_HOME", str(home))
    return arm


def test_hey_hermes_wakes_the_default_agent_from_another_agents_listener(armed_by):
    # The desktop arms ONE listener under whichever agent is on screen. Armed under "work",
    # "hey hermes" must still wake Hermes (the default agent), not the agent that armed it.
    _enable_wake("default")
    _enable_wake("work")
    armed_by("work")

    assert wake_phrase_routes({"profile_routing": True}) == {"hey hermes": "default", "hey work": "work"}


def test_hey_hermes_reaches_hermes_even_when_only_another_agent_turned_wake_on(armed_by):
    _enable_wake("work")
    armed_by("work")

    assert wake_phrase_routes({"profile_routing": True}) == {"hey hermes": "default", "hey work": "work"}


@pytest.mark.parametrize("off", ["false", "no", "0", "'false'", "${WAKE_ON}"])
def test_hermes_switched_off_in_its_own_config_leaves_other_listeners(armed_by, monkeypatch, off):
    # An explicit opt-out is respected like any other agent's, however it is spelled: a YAML
    # false, 0, a quoted string or a ${VAR} that expands to false. Work keeps its own phrase.
    monkeypatch.setenv("WAKE_ON", "false")
    _config("default", f"wake_word:\n  enabled: {off}\n")
    _enable_wake("work")
    armed_by("work")

    assert wake_phrase_routes({"profile_routing": True}) == {"hey work": "work"}


def test_hermes_with_enabled_unset_still_answers_from_other_listeners(armed_by):
    # Its file has a wake_word section but never set enabled: that is not an opt-out.
    _config("default", "wake_word:\n  phrase: hey boss\n")
    _enable_wake("work")
    armed_by("work")

    assert wake_phrase_routes({"profile_routing": True}) == {"hey boss": "default", "hey work": "work"}


def test_a_var_phrase_is_routed_expanded_and_once(armed_by, monkeypatch):
    # The listener's own phrase AND the same agent's enrolled phrase come from one reader: the
    # raw "${WP}" used to ride along beside "hey worker" and break the engine's keyword list.
    monkeypatch.setenv("WP", "hey worker")
    _enable_wake("work", phrase="${WP}")
    armed_by("work")

    assert wake_phrase_routes({"profile_routing": True}) == {"hey hermes": "default", "hey worker": "work"}
    assert enrolled_profile_phrases() == {"work": "hey worker"}


def test_a_phrase_differing_only_in_case_or_spacing_is_one_route(armed_by):
    # The sherpa engine uppercases every phrase: "Hey Hermes" and "hey hermes" are one keyword.
    _enable_wake("default", phrase='"Hey  Hermes"')
    _enable_wake("work", phrase='"HEY WORK"')
    armed_by("work")

    assert wake_phrase_routes({"profile_routing": True}) == {"hey hermes": "default", "hey work": "work"}


@pytest.mark.parametrize("variant", ["hey \uff28ermes", "hey\u200bhermes", "hey\u00a0hermes", "hey\u3000HERMES"])
def test_compatibility_and_invisible_variants_are_the_same_phrase(variant):
    assert wake_phrase_key(variant) == "hey hermes"


def test_two_phrases_sharing_one_engine_keyword_keep_the_first_claim(armed_by):
    # "ılkay" and "ilkay" are different keys but uppercase to the same engine keyword (ILKAY):
    # the earlier claim in precedence order keeps it, the later one gets no route.
    assert wake_display_key("hey \u0131lkay") == wake_display_key("hey ilkay")
    _enable_wake("alpha", phrase='"hey \u0131lkay"')
    _enable_wake("beta", phrase="hey ilkay")
    _enable_wake("work")
    armed_by("work")

    owners = list(wake_phrase_routes({"profile_routing": True}).values())

    assert owners.count("alpha") + owners.count("beta") == 1


def test_routing_off_answers_to_the_armed_agents_own_phrase(armed_by):
    # Merged config defaults give every agent "hey hermes"; armed for "work" with routing off,
    # the listener must answer to "hey work", not to Hermes's phrase.
    _enable_wake("default")
    _enable_wake("work", profile_routing="false")
    armed_by("work")

    assert wake_phrase_routes({"profile_routing": False}) == {"hey work": "work"}


def test_the_loaded_phrase_wins_over_the_raw_file(armed_by, monkeypatch):
    # A ${VAR} resolves in load_config(); the detector must listen for the resolved phrase.
    monkeypatch.setenv("WORK_PHRASE", "Computer Wake")
    _enable_wake("work", phrase="${WORK_PHRASE}")
    armed_by("work")

    assert wake_phrase_routes({"profile_routing": False}) == {"computer wake": "work"}


def test_configured_phrase_wins_and_routing_off_listens_for_one_phrase(armed_by):
    _enable_wake("default", phrase='"hey jarvis"')
    _enable_wake("work")
    armed_by("default")

    assert enrolled_profile_phrases() == {"default": "hey jarvis", "work": "hey work"}
    assert wake_phrase_routes({"profile_routing": False}) == {"hey jarvis": "default"}
