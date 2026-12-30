"""The completion path stamps usage onto the card, and never fails because of it.

Two properties matter and are cheap to regress:
  1. the card carries its own token/cost rollup, so per-card cost no longer needs
     a join against a state store that may prune the rows;
  2. a missing or unreadable state store leaves the handoff untouched — telemetry
     must not be able to fail a completion.
"""
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hermes_cli import kanban_usage


def _make_state_db(path: Path, rows):
    """Minimal store with the columns the rollup reads."""
    conn = sqlite3.connect(path)
    conn.execute(
        """create table session_model_usage (
               session_id text, model text, billing_provider text, billing_base_url text,
               billing_mode text, task text, api_call_count integer, input_tokens integer,
               output_tokens integer, cache_read_tokens integer, cache_write_tokens integer,
               reasoning_tokens integer, estimated_cost_usd real, actual_cost_usd real,
               cost_status text, cost_source text, first_seen real, last_seen real)"""
    )
    conn.executemany(
        "insert into session_model_usage (session_id, model, api_call_count, input_tokens,"
        " output_tokens, cache_read_tokens, cache_write_tokens, reasoning_tokens,"
        " estimated_cost_usd, actual_cost_usd, cost_status) values (?,?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    conn.commit()
    conn.close()


def test_stamp_reads_the_profile_store(tmp_path):
    home = tmp_path / "hermes"
    prof = home / "profiles" / "rust-dev"
    prof.mkdir(parents=True)
    _make_state_db(prof / "state.db", [
        ("sess-1", "model-a", 10, 1000, 200, 50, 0, 5, 0.25, 0.0, "estimated"),
        ("sess-1", "model-b", 4, 400, 80, 0, 0, 1, 0.05, 0.01, "estimated"),
    ])
    usage = kanban_usage.usage_for_session("sess-1", home=str(home), profile="rust-dev")
    assert usage is not None
    assert usage["api_calls"] == 14
    assert usage["input_tokens"] == 1400
    assert usage["output_tokens"] == 280
    assert usage["cache_read_tokens"] == 50
    assert usage["cost_usd"] == 0.31
    assert sorted(usage["models"]) == ["model-a", "model-b"]
    assert usage["cost_status"] == "estimated"


def test_unknown_session_returns_none_and_leaves_metadata_alone(tmp_path):
    home = tmp_path / "hermes"
    (home / "profiles" / "p").mkdir(parents=True)
    _make_state_db(home / "profiles" / "p" / "state.db", [])
    original = {"summary": "done"}
    out = kanban_usage.stamp(original, "nope", home=str(home), profile="p")
    assert out == original          # unchanged object contents, no partial "usage"
    assert "usage" not in (out or {})


def test_missing_store_is_not_an_error(tmp_path):
    out = kanban_usage.stamp({"a": 1}, "sess", home=str(tmp_path / "absent"), profile="p")
    assert out == {"a": 1}


def test_corrupt_store_is_not_an_error(tmp_path):
    home = tmp_path / "hermes"
    prof = home / "profiles" / "p"
    prof.mkdir(parents=True)
    (prof / "state.db").write_bytes(b"this is not a sqlite database")
    assert kanban_usage.stamp({"a": 1}, "sess", home=str(home), profile="p") == {"a": 1}


def test_falls_back_to_any_profile_store(tmp_path):
    """A worker routed to a profile whose env it did not inherit still resolves."""
    home = tmp_path / "hermes"
    (home / "profiles" / "other").mkdir(parents=True)
    _make_state_db(home / "profiles" / "other" / "state.db",
                   [("sess-2", "m", 2, 20, 2, 0, 0, 0, 0.001, 0.0, "estimated")])
    usage = kanban_usage.usage_for_session("sess-2", home=str(home), profile="missing-profile")
    assert usage and usage["api_calls"] == 2


def test_partial_cost_status_when_a_call_is_unpriced(tmp_path):
    home = tmp_path / "hermes"
    prof = home / "profiles" / "p"
    prof.mkdir(parents=True)
    _make_state_db(prof / "state.db", [
        ("sess-3", "m1", 5, 50, 5, 0, 0, 0, 0.01, 0.0, "estimated"),
        ("sess-3", "m2", 1, 10, 1, 0, 0, 0, 0.0, 0.0, "unknown"),
    ])
    usage = kanban_usage.usage_for_session("sess-3", home=str(home), profile="p")
    assert usage["cost_status"] == "partial"
