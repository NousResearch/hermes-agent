"""The analytics totals and the daily series must count auxiliary usage (#23270).

Auxiliary calls (vision, compression, title generation, ...) are recorded in
``session_model_usage`` with a task and never touch the ``sessions`` counters, so every
sessions-derived aggregate — the daily series and the totals header — used to sit below
the ``by_model``/``models`` rows the same response carried. The auxiliary share is
add-only, so the two figures must reconcile. No store mock: each case seeds a real
temporary store through the public verbs.
"""

import time

import pytest

from hermes_cli.web_routers import analytics as web_server
from persistence.conversation.usage import BillingRoute, TokenCounts, UsageDelta
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session

MAIN_MODEL = "gpt-5.6-sol"
MAIN_INPUT, MAIN_OUTPUT = 100, 10
AUX_MODEL = "gemini-3-flash"
AUX_INPUT, AUX_OUTPUT, AUX_COST = 500, 50, 0.02


@pytest.fixture
def db(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        yield store


@pytest.fixture
def endpoints(monkeypatch, tmp_path):
    """Both analytics endpoints, run against the test DB."""
    from hermes_cli.web_server_sessions import _open_session_db_at_path

    monkeypatch.setattr(
        web_server,
        "_open_session_db_for_profile",
        lambda profile, read_only=True: _open_session_db_at_path(tmp_path / "state.db", read_only=True),
    )
    return lambda: web_server._get_usage_analytics(days=30), lambda: web_server._get_models_analytics(days=30)


def _main_loop_call(db):
    """One CLI session whose main-loop call recorded MAIN_INPUT/MAIN_OUTPUT tokens."""
    seed_session(db, "s1", "cli", model=MAIN_MODEL)
    db.usage.queue_usage("s1", UsageDelta(
        tokens=TokenCounts(input_tokens=MAIN_INPUT, output_tokens=MAIN_OUTPUT),
        route=BillingRoute(model=MAIN_MODEL, billing_provider="openai-codex"), api_call_count=1,
    ))
    db.usage.flush_usage()


def _auxiliary_call(db):
    """One vision call on another model, inside that same session."""
    db.usage.record_auxiliary_usage(
        "s1", "vision", model=AUX_MODEL, billing_provider="gemini",
        tokens=TokenCounts(input_tokens=AUX_INPUT, output_tokens=AUX_OUTPUT),
        estimated_cost_usd=AUX_COST,
    )


def test_daily_series_carries_the_auxiliary_share(db, endpoints):
    """The chart's day must hold the same figures the model rows do."""
    usage, _models = endpoints
    _main_loop_call(db)
    _auxiliary_call(db)

    daily = usage()["daily"]

    assert len(daily) == 1, "the aux share belongs to the session's day, not to a day of its own"
    assert daily[0]["input_tokens"] == MAIN_INPUT + AUX_INPUT
    assert daily[0]["output_tokens"] == MAIN_OUTPUT + AUX_OUTPUT
    assert daily[0]["estimated_cost"] == pytest.approx(AUX_COST)
    assert daily[0]["api_calls"] == 2
    # An auxiliary call happens inside a session; it never adds one.
    assert daily[0]["sessions"] == 1


def test_usage_totals_reconcile_with_the_model_rows(db, endpoints):
    """The header heads the model rows, so it must not sit below their sum."""
    usage, _models = endpoints
    _main_loop_call(db)
    _auxiliary_call(db)

    payload = usage()

    assert payload["totals"]["total_input"] == sum(m["input_tokens"] for m in payload["by_model"])
    assert payload["totals"]["total_input"] == MAIN_INPUT + AUX_INPUT
    assert payload["totals"]["total_output"] == MAIN_OUTPUT + AUX_OUTPUT
    assert payload["totals"]["total_estimated_cost"] == pytest.approx(AUX_COST)
    assert payload["totals"]["total_api_calls"] == 2
    # Still a sessions count: the aux call added none.
    assert payload["totals"]["total_sessions"] == 1


def test_models_totals_include_an_auxiliary_only_model(db, endpoints):
    """A model reached only through aux usage is in the header's sums, not just its count."""
    _usage, models = endpoints
    _main_loop_call(db)
    _auxiliary_call(db)

    payload = models()

    assert {m["model"] for m in payload["models"]} == {MAIN_MODEL, AUX_MODEL}
    assert payload["totals"]["total_input"] == sum(m["input_tokens"] for m in payload["models"])
    assert payload["totals"]["total_input"] == MAIN_INPUT + AUX_INPUT
    assert payload["totals"]["total_output"] == MAIN_OUTPUT + AUX_OUTPUT
    assert payload["totals"]["total_estimated_cost"] == pytest.approx(AUX_COST)
    assert payload["totals"]["total_api_calls"] == 2
    assert payload["totals"]["total_sessions"] == 1
    assert payload["totals"]["distinct_models"] == 2


def test_auxiliary_usage_outside_the_window_is_not_counted(db, endpoints):
    """The aux scans honour the same cutoff as the sessions scan."""
    usage, models = endpoints
    _main_loop_call(db)
    _auxiliary_call(db)
    raw_holder(db)._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET started_at = ? WHERE id = ?", (time.time() - 90 * 86400, "s1"),
    ))

    usage_payload, models_payload = usage(), models()

    assert usage_payload["daily"] == []
    assert usage_payload["by_model"] == []
    assert models_payload["models"] == []
    assert not usage_payload["totals"]["total_input"]
    assert not models_payload["totals"]["total_input"]
