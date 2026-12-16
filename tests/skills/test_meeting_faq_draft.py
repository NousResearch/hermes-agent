"""meeting-action-items FAQ draft: recurring questions across calls, answers kept as linked spans.

Contract: a question counts once it recurs across distinct calls; conflicting answers are both
shown with their timestamps and a review flag; hedged replies are labelled tentative; a meeting
without timestamps (or a call without a recording) never gains a recording reference.
"""

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "skills/productivity/meeting-action-items/scripts/faq_draft.py"


def _load():
    spec = importlib.util.spec_from_file_location("faq_draft", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CALLS = [
    {"id": "c1", "title": "Onboarding A", "date": "2026-11-03",
     "recording_url": "https://rec.example.test/c1", "segments": [
        {"speaker": "Dana", "start": "00:04:10", "text": "How long is the free trial?"},
        {"speaker": "Lee", "start": "00:04:15", "text": "The trial is 14 days."},
        {"speaker": "Dana", "start": "00:09:00", "text": "Can we export our data as CSV?"},
        {"speaker": "Lee", "start": "00:09:05", "text": "I think so, probably, but I'm not sure."},
     ]},
    {"id": "c2", "title": "Onboarding B", "date": "2026-11-20",
     "recording_url": "https://rec.example.test/c2", "segments": [
        {"speaker": "Ravi", "start": "00:02:30", "text": "How long is your free trial?"},
        {"speaker": "Lee", "start": "00:02:41", "text": "It's 30 days now."},
     ]},
    {"id": "c3", "title": "Notes only", "date": "2026-11-25", "segments": [
        {"speaker": "Mo", "text": "Can we export our data as a CSV file?"},
        {"speaker": "Lee", "text": "Yes, from Settings > Export."},
        {"speaker": "Mo", "text": "What if we just skipped onboarding"},
     ]},
]


def test_conflicting_answers_keep_both_timestamps_and_a_review_flag():
    draft = _load().build_draft(CALLS)
    trial = next(e for e in draft["entries"] if "trial" in e["question"].lower())
    assert trial["calls"] == 2
    assert trial["review"] == "conflict"
    spans = [(a["call"], a["start"], a["status"]) for a in trial["answers"]]
    assert spans == [("c1", "00:04:15", "superseded?"), ("c2", "00:02:41", "latest")]
    assert [a["recording"] for a in trial["answers"]] == [
        "https://rec.example.test/c1 at 00:04:15", "https://rec.example.test/c2 at 00:02:41",
    ]
    assert draft["status"] == "draft: review before publishing"


def test_tentative_and_untimed_answers_never_gain_a_recording_reference():
    module = _load()
    draft = module.build_draft(CALLS)
    export = next(e for e in draft["entries"] if "export" in e["question"].lower())
    statuses = {a["call"]: a for a in export["answers"]}
    assert statuses["c1"]["status"] == "tentative"
    assert statuses["c3"]["start"] is None and statuses["c3"]["recording"] is None
    assert export["review"] == "tentative answer"
    # A statement without a question mark is never mined as a question.
    assert not any("skipped onboarding" in e["question"] for e in draft["entries"])
    rendered = module.render_markdown(draft)
    assert "rec.example.test/c3" not in rendered
    assert "no timestamp" in rendered
    segments = [{"speaker": "A", "text": "Can we export CSV?"},
                {"speaker": "A", "text": "How long is the trial?"},
                {"speaker": "B", "text": "14 days."}]
    assert module._answer_for(segments, 0) is None
    assert module._answer_for(segments, 1) == segments[2]
    for negative in ("can't", "can’t"):
        assert module._conflicts([{"text": "Yes, you can export CSV."},
                                  {"text": f"You {negative} export CSV."}])
