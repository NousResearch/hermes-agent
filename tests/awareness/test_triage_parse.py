"""The triage reply parser keeps every verdict the model clearly gave and nothing else.

A malformed reply used to lose the whole batch (every item a digest item). Now each well-formed entry
counts on its own; an entry that is not clearly one item and one verdict is skipped, and a skipped or
missing item stays undecided (a digest item, never a guess). Replays the replies the live probe found."""

import json

from awareness.queue import Verdict
from awareness.triage import TriageResult, _parse

N, D, I = Verdict.needs_now, Verdict.digest, Verdict.ignore
GOOD = {"needs_now": {"0": "prod down"}, "digest": {"1": "fyi"}, "ignore": [2]}
G = json.dumps(GOOD)
ALL = {0: (N, "prod down"), 1: (D, "fyi"), 2: (I, "")}


def test_a_normal_reply_is_read_exactly_as_before():
    assert _parse(G, 3) == ALL
    assert _parse(f"```json\n{G}\n```", 3) == ALL
    assert _parse(f"Here you go:\n{G}", 3) == ALL
    # An id listed twice in one reply keeps the most urgent, as before.
    assert _parse(json.dumps({"needs_now": {"0": "x"}, "ignore": [0]}), 1) == {0: (N, "x")}
    assert _parse("no json here", 3) is None


def test_text_around_the_reply_never_loses_it():
    assert _parse(f"{G}\nNote: item {{3}} was unclear.", 3) == ALL
    assert _parse("thinking: the set {0,1} first\n" + G, 3) == ALL
    assert _parse(G[:-1] + ",}", 3) == ALL  # a trailing comma


def test_unknown_keys_and_key_spelling_carry_no_decision_and_lose_nothing():
    assert _parse(json.dumps({**GOOD, "notes": {"1": "needs_now"}}), 3) == ALL
    assert _parse(json.dumps({"Needs_Now": {"0": "prod down"}, "digest": {"1": "fyi"}, "ignore": [2]}), 3) == ALL


def test_a_bad_entry_is_skipped_alone_and_its_item_stays_undecided():
    assert _parse(json.dumps({"needs_now": {"0": "prod down"}, "digest": {"1": "fyi", "#2": "x"}}), 3) == \
        {0: (N, "prod down"), 1: (D, "fyi")}
    assert _parse(json.dumps({"needs_now": {"item_0": "p"}, "digest": {"1": "fyi"}, "ignore": [2]}), 3) == \
        {1: (D, "fyi"), 2: (I, "")}
    # A JSON true is not item 1; a fraction is no item; a negative index is none either.
    assert _parse(json.dumps({"ignore": [True, 2.5, -1, 2]}), 3) == {2: (I, "")}
    assert _parse(json.dumps({"needs_now": {"-1": "last?"}, "digest": {"1": "fyi"}}), 3) == {1: (D, "fyi")}
    result = TriageResult(verdicts=_parse(json.dumps({"needs_now": {"0": "p"}}), 2), ok=True)
    assert result.verdict(1) == (D, "Triage gave no answer for this item.")


def test_a_bucket_in_the_other_shape_still_says_which_items_and_which_verdict():
    assert _parse(json.dumps({"needs_now": [0], "digest": {"1": "fyi"}, "ignore": {"2": ""}}), 3) == \
        {0: (N, ""), 1: (D, "fyi"), 2: (I, "")}
    # Anything else in a bucket names no item.
    assert _parse(json.dumps({"needs_now": "0", "digest": {"1": "fyi"}}), 3) == {1: (D, "fyi")}


def test_a_cut_off_reply_keeps_only_its_complete_entries():
    cut = '{"needs_now": {"0": "prod down", "3": "pay'
    assert _parse(cut, 4) == {0: (N, "prod down")}
    assert _parse('{"needs_now": {"0": "prod down"}, "digest": {"1": "fyi"}, "ignore": [2, 1', 4) == \
        {0: (N, "prod down"), 1: (D, "fyi"), 2: (I, "")}


def test_cut_after_a_closed_bucket_or_escaped_quote_keeps_only_definite_answers():
    assert _parse(G[:-1], 3) == ALL
    reason = 'prod "down, now" \\ alerts'
    bucket = json.dumps({"needs_now": {"0": reason}})[:-1]
    assert _parse(bucket, 3) == {0: (N, reason)}
    assert _parse(bucket[:-1] + ', "1": "unfinished', 3) == {0: (N, reason)}
    assert not _parse('{"needs_now":[1', 30)  # could be 10, not necessarily 1


def test_two_replies_that_disagree_leave_that_item_undecided():
    other = json.dumps({"needs_now": {"0": "prod down"}, "digest": {"2": "maybe"}, "ignore": [1]})
    assert _parse(f"{G}\n{other}", 3) == {0: (N, "prod down")}
    assert _parse(f"{G}\n{G}", 3) == ALL


def test_a_reply_with_no_verdict_at_all_is_still_unusable():
    assert _parse("{}", 3) is None
    assert _parse('{"answer": "all fine"}', 3) is None
    assert _parse('Use {"needs_now": {"<id>": "<why>"}} ...', 3) == {}
