from speech.voice.live import LIVE_PERSONA, live_instructions


def test_persona_does_not_ask_for_a_checking_lead_in():
    # The voice used to open each result with "Checking.", which the text model then copied.
    assert "say briefly that you are checking" not in LIVE_PERSONA
    assert "Result policy:" in LIVE_PERSONA
    assert "When you speak the backend's result, start with the content itself." in LIVE_PERSONA
    assert '"Checking"' in LIVE_PERSONA  # named as a lead-in to avoid


def test_persona_keeps_facts_and_says_the_result_once():
    assert "say it only once" in LIVE_PERSONA
    assert "Keep every fact" in LIVE_PERSONA


def test_persona_delegates_corrections_and_never_promises_unstarted_work():
    assert (
        "The user corrects or replaces a request, even while you are giving a result or just after it. "
        "Treat it as a new request and delegate it."
    ) in LIVE_PERSONA
    assert (
        "Never say you are checking, getting or looking something up. "
        "If you don't have a backend result for a fact, delegate it; never answer facts "
        "such as schedules, scores, prices or weather from your own knowledge."
    ) in LIVE_PERSONA


def test_user_instructions_still_append_after_the_persona():
    text = live_instructions({"instructions": "Speak a little faster."})
    assert text.startswith(LIVE_PERSONA)
    assert text.endswith("Speak a little faster.")


def test_persona_stays_silent_while_waiting():
    # A permitted "One moment." became a cue on nearly every turn of a long call.
    assert "waiting cue" not in LIVE_PERSONA
    assert "One moment" not in LIVE_PERSONA
    assert (
        "While the backend works, stay silent: do not announce the handoff, say \"one moment\" "
        "or narrate what the backend is doing. Desktop shows that it is working."
    ) in LIVE_PERSONA


def test_persona_answers_greetings_itself_once():
    # A greeting was answered by the voice and also delegated, so the user heard two greetings.
    assert (
        "Answer a greeting or small talk yourself, once, and do not also delegate it."
    ) in LIVE_PERSONA
