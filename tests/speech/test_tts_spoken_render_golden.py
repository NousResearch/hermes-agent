"""Golden spoken renderings of real reply shapes (synthetic content).

Each case is the full ``prepare_spoken_text`` output, so any change to how a
table, path, date, link or code block is spoken shows up as a reviewed diff.
"""

import pytest

from speech.synthesis.text_normalize import prepare_spoken_text

GOLDEN = [
    # A short numeric date is spoken, not deleted as an identifier.
    ("Approve by 3pm on 5/12.", "Approve by 3pm on 5/12."),
    ("Dated 05/12/2026 and 2026-12-05.", "Dated 05/12/2026 and 2026-12-05."),
    # A home path keeps its plain-word name; the tilde is not read as "about".
    ("See ~/notes/plan.md for details.", "See plan for details."),
    ("About ~5 minutes.", "About about 5 minutes."),
    # A removed path no longer leaves a dangling preposition.
    ("Fixed the bug in /opt/voice-sidecar.", "Fixed the bug in voice sidecar."),
    # Dense identifiers stay silence (#119207); prose and punctuation survive.
    ("Saved demo-sample-20260922.wav and notes.md.", "Saved and notes."),
    ("Commit 73688014f78 landed.", "Commit landed."),
    # Two-column table: one sentence per row, no pipes or dashes.
    (
        "| Item | Status |\n|---|---|\n| Streaming | running |\n| Cleanup | **done** |",
        "Streaming: running. Cleanup: done.",
    ),
    # Wider table: header labels lead each value; empty cells are skipped.
    (
        "Results:\n\n| Agent | Model | Cost |\n|:--|:--:|--:|\n| Alpha | Opus | $3 |\n"
        "| Beta | | $1 |\n\nThat is all.",
        "Results. Alpha: Model Opus, Cost 3 dollars. Beta: Cost 1 dollars. That is all.",
    ),
    # A header-only table still says what it compares.
    ("| Model | Price |\n|---|---|", "Model, Price."),
    # Stray pipes outside a table stay a pause.
    ("x | y", "x; y"),
    # A code block is a sentence break, never read and never a placeholder word.
    ("Run this:\n```bash\nls -la\n```\nThen restart.", "Run this. Then restart."),
    # A bare URL is spoken as its host; the sentence break after it survives.
    (
        "Docs at https://www.example.com/team/repo/pull/12. Next step.",
        "Docs at example.com. Next step.",
    ),
    ("See http://localhost:8080/health now.", "See localhost now."),
    # Markdown links keep their text, never the target.
    ("Read [the guide](https://example.com/guide) first.", "Read the guide first."),
    # Ordinary slashes and rates are untouched.
    ("and/or N/A TCP/IP 5/month", "and/or N/A TCP/IP 5 per month"),
]


@pytest.mark.parametrize(("raw", "spoken"), GOLDEN)
def test_spoken_rendering_golden(raw, spoken):
    assert prepare_spoken_text(raw) == spoken


def test_table_inside_reply_keeps_surrounding_prose():
    raw = (
        "## Status\n\nHere is where things are:\n\n| Task | State | Owner |\n|---|---|---|\n"
        "| Deploy | done | Sam |\n| Docs | open | |\n\nAsk if you need more."
    )
    spoken = prepare_spoken_text(raw)
    assert "|" not in spoken and "---" not in spoken
    assert "Deploy: State done, Owner Sam." in spoken
    assert "Docs: State open." in spoken
    assert spoken.endswith("Ask if you need more.")


def test_paths_with_digits_or_many_parts_stay_silent():
    spoken = prepare_spoken_text("Wrote ./a-b-c-d-e-f.txt today.")
    assert "a b c" not in spoken
    assert spoken.startswith("Wrote") and spoken.endswith("today.")


def test_path_without_a_speakable_file_name_speaks_its_folder():
    # A removed path must not leave the sentence hanging ("Fixed the bug in.").
    assert prepare_spoken_text("Fixed the bug in /opt/build-tools/scripts/x.py.") == (
        "Fixed the bug in scripts.")
    spoken = prepare_spoken_text("Wrote /var/lib/app/v2/cache-2026-12.db today.")
    assert spoken == "Wrote app today."
    assert "cache" not in spoken and "2026" not in spoken


def test_model_id_does_not_walk_back_to_a_folder():
    assert prepare_spoken_text("Model meta-llama/Llama-3.3-70B-Instruct is large.") == (
        "Model is large.")


def test_url_credentials_are_not_spoken():
    spoken = prepare_spoken_text("Link https://user:secret@host.example.com/a/b.")
    assert spoken == "Link host.example.com."
    assert "user" not in spoken and "secret" not in spoken


def test_inline_fence_mid_sentence_is_a_word_gap():
    assert prepare_spoken_text("Run ```ls -la``` then done.") == "Run then done."
