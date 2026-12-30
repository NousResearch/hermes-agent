"""The A2A audit summary scans only the start of a message."""

import json
import time

from plugins.platforms.a2a import security


def _summary(monkeypatch, tmp_path, text):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    security.audit("inbound", "peer-y", "task-1", text)
    return json.loads((tmp_path / "a2a_audit.jsonl").read_text())["summary"]


def test_audit_time_does_not_grow_with_the_message(monkeypatch, tmp_path):
    """The scrub is slow on some repeated text, and a peer may send 1 MB of it."""
    t0 = time.perf_counter()
    summary = _summary(monkeypatch, tmp_path, "password." * 900 + " a=b")
    assert time.perf_counter() - t0 < 5.0
    assert summary == ("password." * 900)[:500]


def test_token_cut_by_the_scan_limit_is_dropped(monkeypatch, tmp_path):
    """A masked key block shrinks, which can pull the end of the scanned part into the summary."""
    key = "PRIVATE " + "KEY"
    block = f"-----BEGIN {key}-----\n" + "MIIEvQIBADANZq8xR2vT9pL4mN7k\n" * 60 + f"-----END {key}-----\n"
    lead = block + "x" * (security._AUDIT_SCAN_CHARS - len(block) - 9) + " "
    summary = _summary(monkeypatch, tmp_path, lead + "gh" + "p_" + "Qq7zP2mX9vLk4nRt8wYb1cDf6gHj3sA05tUv")
    assert summary.startswith("[REDACTED PRIVATE KEY]\nxx") and "gh" + "p_" not in summary


def test_long_word_stays_in_the_summary(monkeypatch, tmp_path):
    text = "decode " + "word-" * 1000
    assert _summary(monkeypatch, tmp_path, text) == text[:500]
