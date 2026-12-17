"""Per-call usage deltas must accumulate on ``sessions`` rows whose token counters are NULL.

Field report (2026-12-17, zai/gateway session ``20261217_173159_d23448b3``): the row showed
``api_call_count=199`` (``COALESCE(api_call_count, 0) + ?``) while every token column stayed
NULL and all usage landed only in the ``session_model_usage`` attribution rows. The delta
``UPDATE`` used bare ``col + ?`` for the five token counters, and ``NULL + x`` is NULL — any
store whose ``sessions`` rows predate the columns' ``DEFAULT 0`` (or whose rows were minted
without them) silently lost token accounting for the row's whole life. The counters now
COALESCE-fill in delta mode like the cost/call columns in the same statement.
"""
import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.conversation._store.usage import update_token_counts


@pytest.fixture
def db(tmp_path):
    return StoreHolder(tmp_path / "state.db")


def _session_row(db, session_id):
    with db._lock:
        row = db._conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    return dict(row) if row is not None else None


def _null_out_counters(db, session_id):
    """Reproduce the field store: counters NULLed the way rows created before the columns had
    defaults (or by a writer that never touched them) carry them."""
    with db._lock:
        db._conn.execute(
            "UPDATE sessions SET input_tokens = NULL, output_tokens = NULL, cache_read_tokens = NULL,"
            " cache_write_tokens = NULL, reasoning_tokens = NULL, api_call_count = NULL,"
            " estimated_cost_usd = NULL, cost_status = NULL WHERE id = ?",
            (session_id,),
        )


class TestUsageDeltaOnNullCounters:
    def test_first_delta_lands_on_null_counter_row(self, db):
        """One real zai chat-completions call (probe 2026-12-17: 13 in / 5 out / 4 reasoning)
        must turn a NULL-counter row's counters into the delta's values, not stay NULL."""
        create_session(db, "s1", source="feishu_card2")
        _null_out_counters(db, "s1")
        update_token_counts(db, "s1", input_tokens=13, output_tokens=5, reasoning_tokens=4,
                            api_call_count=1, cost_status="unknown", cost_source="none")
        row = _session_row(db, "s1")
        assert row["input_tokens"] == 13
        assert row["output_tokens"] == 5
        assert row["reasoning_tokens"] == 4
        assert row["cache_read_tokens"] == 0

    def test_second_delta_accumulates(self, db):
        create_session(db, "s1", source="feishu_card2")
        _null_out_counters(db, "s1")
        update_token_counts(db, "s1", input_tokens=13, output_tokens=5, reasoning_tokens=4, api_call_count=1)
        update_token_counts(db, "s1", input_tokens=10, output_tokens=7, api_call_count=1,
                            estimated_cost_usd=0.25, cost_status="estimated")
        row = _session_row(db, "s1")
        assert row["input_tokens"] == 23
        assert row["output_tokens"] == 12
        assert row["reasoning_tokens"] == 4
        assert row["api_call_count"] == 2
        assert row["estimated_cost_usd"] == pytest.approx(0.25)

    def test_absolute_update_still_sets_null_counters(self, db):
        """The cumulative (gateway absolute) path overwrites regardless of NULL — unchanged."""
        create_session(db, "s1", source="feishu_card2")
        _null_out_counters(db, "s1")
        update_token_counts(db, "s1", input_tokens=100, output_tokens=50, absolute=True)
        row = _session_row(db, "s1")
        assert row["input_tokens"] == 100
        assert row["output_tokens"] == 50

    def test_attribution_row_still_accumulates(self, db):
        """The per-model attribution write shares the same in-transaction call — unchanged."""
        create_session(db, "s1", source="feishu_card2")
        _null_out_counters(db, "s1")
        update_token_counts(db, "s1", input_tokens=13, output_tokens=5, api_call_count=1,
                            model="glm-5.4", billing_provider="zai",
                            billing_base_url="https://open.bigmodel.cn/api/coding/paas/v4")
        with db._lock:
            rows = db._conn.execute("SELECT * FROM session_model_usage WHERE session_id = ?", ("s1",)).fetchall()
        assert len(rows) == 1
        assert dict(rows[0])["input_tokens"] == 13
