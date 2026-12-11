"""Multi-agent wake phrases: which agent each phrase wakes, wherever the listener was armed."""

from pathlib import Path

import speech.wake_word.listener as ww
from hermes_cli.profiles import get_profile_dir


def _enable_wake(profile: str, **wake) -> None:
    home = Path(get_profile_dir(profile))
    home.mkdir(parents=True, exist_ok=True)
    lines = ["wake_word:", "  enabled: true", *(f"  {k}: {v}" for k, v in wake.items())]
    (home / "config.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_hey_hermes_wakes_the_default_agent_from_another_agents_listener(monkeypatch):
    # The desktop arms ONE listener under whichever agent is on screen. Armed under "work",
    # "hey hermes" must still wake Hermes (the default agent), not the agent that armed it.
    _enable_wake("default")
    _enable_wake("work")
    monkeypatch.setattr(ww, "_active_profile_name", lambda: "work")

    routes = ww.wake_phrase_routes({"profile_routing": True})

    assert routes["hey hermes"] == "default"
    assert routes["hey work"] == "work"


def test_hey_hermes_reaches_hermes_even_when_only_another_agent_turned_wake_on(monkeypatch):
    # The wake word was only ever enabled with "work" on screen: Hermes's config never got
    # enabled: true, yet "hey hermes" must still wake Hermes, and "work" answers to its own.
    _enable_wake("work")
    monkeypatch.setattr(ww, "_active_profile_name", lambda: "work")

    assert ww.wake_phrase_routes({"profile_routing": True}) == {"hey work": "work", "hey hermes": "default"}


def test_hermes_switched_off_in_its_own_config_leaves_other_listeners(monkeypatch):
    # An explicit opt-out is respected like any other agent's: "hey hermes" stops reaching Hermes
    # from work's listener, while work keeps its own phrase and routing for every other agent.
    home = Path(get_profile_dir("default"))
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("wake_word:\n  enabled: false\n", encoding="utf-8")
    _enable_wake("work")
    monkeypatch.setattr(ww, "_active_profile_name", lambda: "work")

    assert ww.wake_phrase_routes({"profile_routing": True}) == {"hey work": "work"}


def test_hermes_with_enabled_unset_still_answers_from_other_listeners(monkeypatch):
    # Its file has a wake_word section but never set enabled: that is not an opt-out.
    home = Path(get_profile_dir("default"))
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("wake_word:\n  phrase: hey boss\n", encoding="utf-8")
    _enable_wake("work")
    monkeypatch.setattr(ww, "_active_profile_name", lambda: "work")

    assert ww.wake_phrase_routes({"profile_routing": True}) == {"hey work": "work", "hey boss": "default"}


def test_a_phrase_differing_only_in_case_or_spacing_is_one_route(monkeypatch):
    # The sherpa engine uppercases every phrase: "Hey Hermes" and "hey hermes" are one keyword.
    # Keyed verbatim, both survived and the listener's own agent overwrote Hermes in the engine.
    _enable_wake("default", phrase='"Hey  Hermes"')
    _enable_wake("work", phrase='"HEY WORK"')
    monkeypatch.setattr(ww, "_active_profile_name", lambda: "work")

    assert ww.wake_phrase_routes({"profile_routing": True}) == {"hey hermes": "default", "hey work": "work"}


def test_routing_off_answers_to_the_armed_agents_own_phrase(monkeypatch):
    # Merged config defaults give every agent "hey hermes"; armed for "work" with routing off,
    # the listener must answer to "hey work", not to Hermes's phrase.
    _enable_wake("default")
    _enable_wake("work", profile_routing="false")
    monkeypatch.setattr(ww, "_active_profile_name", lambda: "work")

    assert ww.wake_phrase_routes({"profile_routing": False, "phrase": "hey hermes"}) == {"hey work": "work"}


def test_the_loaded_phrase_wins_over_the_raw_file(monkeypatch):
    # A managed overlay or ${VAR} resolves the phrase in load_config(); the raw file does not
    # carry it. The detector must listen for the resolved phrase the status advertises.
    _enable_wake("work")
    monkeypatch.setattr(ww, "_active_profile_name", lambda: "work")

    assert ww.wake_phrase_routes({"profile_routing": False, "phrase": "Computer Wake"}) == {"computer wake": "work"}


def test_configured_phrase_wins_and_routing_off_listens_for_one_phrase(monkeypatch):
    _enable_wake("default", phrase='"hey jarvis"')
    _enable_wake("work")
    monkeypatch.setattr(ww, "_active_profile_name", lambda: "default")

    assert ww.enrolled_profile_phrases() == {"default": "hey jarvis", "work": "hey work"}
    assert ww.wake_phrase_routes({"profile_routing": False, "phrase": "hey jarvis"}) == {"hey jarvis": "default"}
