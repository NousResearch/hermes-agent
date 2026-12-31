"""A summary killed at the compaction ceiling must arm the deterministic fallback for the NEXT agent too.

``hermes.compression.count`` failure_class ``commit_fence_cancelled`` is the host pre-commit ceiling
cancelling a summarizer that is still streaming (it never went silent, so it is not a stall): a small or
reasoning summarizer over-generating on a large transcript. The designed recovery (#112420) is that once a
summary has burned one window, the next stall/ceiling commits the deterministic fallback summary instead of
re-burning the window. That needs ``_consecutive_timeout_failures`` >= 1, which lived only in the in-memory
compressor: every surface that builds a fresh agent for the session (each gateway turn after a cache
eviction, Desktop/TUI resume, a CLI restart) started at zero, so the session re-ran the same doomed summary
forever and never compacted. The cooldown row already persists ``backoff:<kind>`` "for restarts"; a fresh
compressor now reads it back.

Real ``AIAgent``, real SQLite store, real compaction, recording loopback provider; only the time budgets
are shrunk to seconds.
"""

from __future__ import annotations

import sqlite3

import pytest

from tests.e2e.core.compaction._helpers import CONTEXT_LENGTH, TRUNCATED_TEXT, good_summary
from tests.fakes.fake_llm_provider import Text

SID = "ceiling-streak"
APPROX_TOKENS = 20_000  # over the 12K trigger, under the 64K window (an over-window request escalates anyway)


def _record_attempts(monkeypatch) -> list:
    import agent.compaction.ui.telemetry as tel

    rows: list = []
    real = tel._log_attempt_record

    def spy(payload):
        rows.append((payload.get("commit_status"), payload.get("failure_class")))
        return real(payload)

    monkeypatch.setattr(tel, "_log_attempt_record", spy)
    return rows


@pytest.fixture
def ceiling_scenario(make_scenario, monkeypatch):
    import agent.auxiliary_client as aux

    # The aux request budget (floored at 300 s in production) also floors the host ceiling: pin both to seconds.
    monkeypatch.setattr(aux, "_COMPRESSION_TIMEOUT_FLOOR_SECONDS", 1.0)
    sc = make_scenario("good", extra="  context_timeout_seconds: 1\n  context_total_ceiling_seconds: 2\n")
    cfg = sc.home / "config.yaml"
    cfg.write_text(cfg.read_text() + "  compression:\n    timeout: 1\n", encoding="utf-8")
    sc.session_id = SID
    # A live summarizer that never goes silent but needs ~6 s: every summary call outruns the 2 s ceiling.
    sc.dispatch.aux = lambda _rec: Text(good_summary(1) + "y" * 240, chunk_chars=8, delay_per_chunk=0.1)
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    sc.db = open_persistence(profile_scope(home=sc.home))
    seed_session(sc.db, SID, "cli")
    rows = []
    for i in range(40):
        role = "user" if i % 2 == 0 else "assistant"
        rows.append({"role": role, "content": f"turn {i} " + ("lorem ipsum dolor " * 110)})
    seed_messages(sc.db, SID, *rows)
    return sc


def _history(sc):
    from tests.fixtures.storage_read import conversation

    return conversation(sc.db, SID)


def _compress(sc):
    messages = _history(sc)
    out, _prompt = sc.agent._compress_context(messages, "", approx_tokens=APPROX_TOKENS, trigger="pre_api")
    return len(messages), len(out)


def _let_cooldown_lapse(sc) -> None:
    """Time passes: the failure cooldown expires, its diagnostic (the error column) stays."""
    with sqlite3.connect(sc.db_path) as conn:
        conn.execute("UPDATE sessions SET compression_failure_cooldown_until = 1 WHERE id = ?", (SID,))


@pytest.mark.parametrize("next_agent", ["fresh", "same"])
def test_ceiling_cancelled_summary_arms_deterministic_fallback(ceiling_scenario, monkeypatch, next_agent):
    sc = ceiling_scenario
    attempts = _record_attempts(monkeypatch)
    sc.build_agent()

    before, after = _compress(sc)
    assert attempts == [("aborted", "commit_fence_cancelled")], attempts
    assert after == before, "a ceiling-cancelled summary must not commit"

    _let_cooldown_lapse(sc)
    if next_agent == "fresh":
        # Gateway turn after eviction / Desktop resume / CLI restart: a new agent bound to the same session.
        sc.close_agent()
        sc.build_agent()
    attempts.clear()
    before, after = _compress(sc)

    assert ("committed", "stall_deterministic_fallback") in attempts, (
        f"{next_agent} agent: the second ceiling-cancelled summary did not fall back to the deterministic "
        f"summary, so the session never compacts: {attempts}")
    assert after < before


@pytest.mark.parametrize("abort", [False, True])
def test_stall_fallback_after_truncation_respects_abort_policy(ceiling_scenario, monkeypatch, abort):
    sc = ceiling_scenario
    attempts = _record_attempts(monkeypatch)
    sc.build_agent().context_compressor.abort_on_summary_failure = abort
    slow = sc.dispatch.aux
    sc.dispatch.aux = lambda _rec: Text(TRUNCATED_TEXT, finish_reason="length")
    before, after = _compress(sc)
    assert after == before
    assert attempts == [("aborted", "summary_truncated_failure")]

    # The same agent now exceeds its window, so the first ceiling hit earns the local fallback.
    _let_cooldown_lapse(sc)
    sc.dispatch.aux = slow
    out, _ = sc.agent._compress_context(_history(sc), "", approx_tokens=CONTEXT_LENGTH + 1, trigger="pre_api")
    saved = _history(sc)
    if abort:
        assert attempts[-1] == ("aborted", "summary_generation_aborted")
        assert len(out) == len(saved) == before
        warning = next(msg for kind, msg in sc.statuses if kind == "warn" and "stalled" in msg)
        assert "aborted" in warning and "inserted" not in warning
    else:
        assert ("committed", "stall_deterministic_fallback") in attempts, attempts
        assert len(out) < before and len(saved) < before
    assert all(TRUNCATED_TEXT not in row["content"] for row in saved)
