"""The classic CLI's next-prompt suggestion rule: the same cases as the TypeScript composers' rule."""
from functools import reduce

from hermes_cli.prompt_suggestion import (
    EMPTY_PROMPT_SUGGESTION,
    dismiss_prompt_suggestion,
    offered_prompt_suggestion,
    track_prompt_suggestion,
)


def start(turn_id=None):
    return ("message.start", {} if turn_id is None else {"turn_id": turn_id})


COMPLETE = ("message.complete", {"text": "done"})


def suggestion(text, turn_id):
    return ("prompt.suggestion", {"text": text, "turn_id": turn_id})


def feed(*frames, track=EMPTY_PROMPT_SUGGESTION):
    return reduce(lambda t, frame: track_prompt_suggestion(t, *frame), frames, track)


def offered(track, **composer):
    return offered_prompt_suggestion(track, **{"has_draft": False, **composer})


def test_offers_the_suggestion_for_the_newest_finished_turn():
    assert offered(feed(start("t1"), COMPLETE, suggestion("run the tests", "t1"))) == "run the tests"


def test_drops_a_suggestion_for_an_older_turn_even_one_arriving_late():
    assert offered(feed(start("t1"), COMPLETE, start("t2"), COMPLETE, suggestion("stale", "t1"))) is None


def test_drops_a_suggestion_that_arrives_before_its_turn_finished():
    assert offered(feed(start("t1"), suggestion("early", "t1"), COMPLETE)) is None


def test_clears_on_the_next_turn_start():
    assert offered(feed(start("t1"), COMPLETE, suggestion("run it", "t1"), start("t2"))) is None


def test_never_accepts_a_suggestion_when_the_turn_carried_no_id():
    assert offered(feed(start(), COMPLETE, suggestion("x", ""))) is None
    assert offered(feed(start(""), COMPLETE, suggestion("x", ""))) is None


def test_hides_with_a_draft_while_busy_or_blocked_and_comes_back_after():
    track = feed(start("t1"), COMPLETE, suggestion("ship it", "t1"))
    assert offered(track, has_draft=True) is None
    assert offered(track, busy=True) is None
    assert offered(track, blocked=True) is None
    assert offered(track) == "ship it"


def test_stays_dismissed_until_the_next_turn_brings_a_new_one():
    dismissed = dismiss_prompt_suggestion(feed(start("t1"), COMPLETE, suggestion("a", "t1")))
    assert offered(dismissed) is None
    assert offered(feed(start("t2"), COMPLETE, suggestion("b", "t2"), track=dismissed)) == "b"


def test_ignores_other_frames_and_malformed_payloads():
    track = feed(start("t1"), COMPLETE, ("session.info", {}), ("prompt.suggestion", {"text": 3, "turn_id": "t1"}),
                 ("prompt.suggestion", None), ("prompt.suggestion", {"text": "   ", "turn_id": "t1"}))
    assert offered(track) is None


def test_trims_the_text():
    assert offered(feed(start("t1"), COMPLETE, suggestion("  next step \n", "t1"))) == "next step"


def test_match_as_you_type_returns_remaining_suffix_case_insensitively():
    track = feed(start("t1"), COMPLETE, suggestion("Run the tests", "t1"))
    assert offered(track, draft="") == "Run the tests"
    assert offered(track, draft="run ") == "the tests"
    assert offered(track, draft="RUN THE T") == "ests"
    assert offered(track, draft="run the tests") is None
    assert offered(track, draft="fix it") is None
    assert offered(track, draft="run\n") is None
    assert offered(track, draft="run ", has_draft=True) is None
