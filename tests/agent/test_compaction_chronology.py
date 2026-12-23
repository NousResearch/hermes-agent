"""A row kept verbatim ahead of the first summary must not be folded as newer than that summary."""
import json

import pytest

from agent.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY, SUMMARY_PREFIX, ContextCompressor

OLD, NOW = "Keep the endpoint for two releases", "Drop the endpoint today"


def _messages(first_tail="next step", summary_ts=30.0, early_ts=10.0):
    return [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": OLD, "timestamp": early_ts},
        {"role": "assistant", "content": "noted", "timestamp": early_ts},
        {"role": "user", "content": "start", "timestamp": early_ts},
        {"role": "assistant", "content": f"{SUMMARY_PREFIX}\n## Constraints\nCorrected by the user: {NOW}",
         COMPRESSED_SUMMARY_METADATA_KEY: True, "timestamp": summary_ts},
        {"role": "user", "content": first_tail, "timestamp": 40.0},
        {"role": "assistant", "content": "did it", "timestamp": 41.0},
        {"role": "user", "content": "more", "timestamp": 42.0},
        {"role": "assistant", "content": "latest", "timestamp": 43.0},
        {"role": "user", "content": "active request", "timestamp": 44.0},
    ]


def _capture(monkeypatch):
    seen = []
    monkeypatch.setattr(ContextCompressor, "_call_summary_llm",
                        lambda self, messages, *a, **k: seen.append([dict(m) for m in messages]) or "## Goal\nupdated")
    return seen


def _run(monkeypatch, messages, mode="lean"):
    seen = _capture(monkeypatch)
    c = ContextCompressor(model="test/model", threshold_percent=0.85, protect_first_n=3, protect_last_n=1,
                          quiet_mode=True, config_context_length=100_000, tail_mode=mode)
    out = c.compress(messages, force=True)
    assert len(seen) == 1
    return seen[0], out


@pytest.mark.parametrize("mode", ["lean", "legacy"])
def test_opening_rows_are_sent_as_older_than_the_summary(monkeypatch, mode):
    request, out = _run(monkeypatch, _messages(), mode)
    wire = "\n".join(m["content"] for m in request[1:])
    old, new = "[OLDER THAN PREVIOUS SUMMARY]", "[NEWER THAN PREVIOUS SUMMARY]"
    assert f"{old} {OLD}" in wire
    assert f"{new} next step" in wire
    assert "it conflicts with the previous summary or a later turn, it loses" in request[-1]["content"]
    assert "_before_previous_summary" not in json.dumps([request, out], default=str)


def test_correction_merged_onto_an_opening_row_is_not_read_as_old(monkeypatch):
    request, _ = _run(monkeypatch, _messages(first_tail=NOW))
    row = next(m["content"] for m in request if NOW in m["content"] and m["role"] == "user")
    assert row.index("[NEWER THAN PREVIOUS SUMMARY]") < row.index(NOW)


def test_sampling_away_the_transition_does_not_demote_later_corrections(monkeypatch):
    messages = _messages()
    messages[6:6] = [{"role": "assistant", "content": "noted"}, {"role": "user", "content": "Cancel release"}]
    original = ContextCompressor._sample_summary_records

    def sample(self, records, slices):
        # Simulate the sampler dropping the first post-summary record.
        records[:] = ["" if "next step" in record else record for record in records]
        return original(records, slices)

    monkeypatch.setattr(ContextCompressor, "_sample_summary_records", sample)
    request, _ = _run(monkeypatch, messages)
    turns = json.dumps(request[1:-1])
    assert "Cancel release" in turns and "[OLDER THAN PREVIOUS SUMMARY]" in turns
    assert "[NEWER THAN PREVIOUS SUMMARY]" not in turns
    assert "only to the marked record" in request[-1]["content"]


def test_old_quote_does_not_claim_to_override_the_correction(monkeypatch):
    _, out = _run(monkeypatch, _messages())
    summary = next(m["content"] for m in out if m.get(COMPRESSED_SUMMARY_METADATA_KEY))
    assert f"[SENT BEFORE AN EARLIER SUMMARY]\n> {OLD}" in summary
    assert "loses to any later change recorded above" in summary
    assert "[SENT BEFORE AN EARLIER SUMMARY]\n> next step" not in summary


def test_row_stamped_after_the_summary_is_new(monkeypatch):
    request, _ = _run(monkeypatch, _messages(early_ts=35.0))
    assert "OLDER THAN PREVIOUS SUMMARY" not in json.dumps(request)


def test_first_compaction_request_and_quotes_are_unchanged(monkeypatch):
    messages = [m for m in _messages() if not m.get(COMPRESSED_SUMMARY_METADATA_KEY)]
    messages[4:4] = [{"role": "assistant", "content": "x"}, {"role": "user", "content": NOW}, {"role": "assistant", "content": "ok"}]
    request, out = _run(monkeypatch, messages)
    assert "PREVIOUS SUMMARY]" not in json.dumps([request, out], default=str)
    assert "EARLIER SUMMARY]" not in json.dumps(out, default=str)


def test_task_snapshot_is_not_reset_to_an_opening_row(monkeypatch):
    """Added after the grid: only tool-free assistant work was folded since the summary, no newer user row."""
    messages = _messages()
    messages[5:8] = [{"role": "assistant", "content": "work one", "timestamp": 40.0},
                     {"role": "assistant", "content": "work two", "timestamp": 41.0}]
    monkeypatch.setattr(ContextCompressor, "_call_summary_llm",
                        lambda self, *a, **k: "## Historical Task Snapshot\nUser asked: the newer task\n\n## Goal\nupdated")
    c = ContextCompressor(model="test/model", threshold_percent=0.85, protect_first_n=3, protect_last_n=1,
                          quiet_mode=True, config_context_length=100_000, tail_mode="lean")
    out = c.compress(messages, force=True)
    summary = next(m["content"] for m in out if m.get(COMPRESSED_SUMMARY_METADATA_KEY))
    assert "User asked: the newer task" in summary
