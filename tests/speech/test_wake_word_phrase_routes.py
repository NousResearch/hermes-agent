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


def test_listener_phrase_stays_its_own_when_no_enrolled_agent_claims_it(monkeypatch):
    # Default agent not wake-enabled: nobody else answers to "hey hermes", so the agent
    # that armed the listener keeps it, as before routing existed.
    _enable_wake("work")
    monkeypatch.setattr(ww, "_active_profile_name", lambda: "work")

    routes = ww.wake_phrase_routes({"profile_routing": True})

    assert routes == {"hey work": "work", "hey hermes": "work"}


def test_configured_phrase_wins_and_routing_off_listens_for_one_phrase(monkeypatch):
    _enable_wake("default", phrase='"hey jarvis"')
    _enable_wake("work")
    monkeypatch.setattr(ww, "_active_profile_name", lambda: "default")

    assert ww.enrolled_profile_phrases() == {"default": "hey jarvis", "work": "hey work"}
    assert ww.wake_phrase_routes({"profile_routing": False, "phrase": "hey jarvis"}) == {"hey jarvis": "default"}
