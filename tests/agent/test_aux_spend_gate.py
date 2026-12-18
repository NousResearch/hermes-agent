"""Spend gate for auxiliary LLM calls (``agent/auxiliary_budget.py`` + ``call_llm``).

Covers the incident contract: every physical aux attempt (primary, same-provider retry,
fallback candidate) reserves in a durable SQLite ledger before the provider is called;
an exhausted bucket raises ``BudgetExceeded`` before any network call, never retries
and never continues ``fallback_chain``.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent import auxiliary_budget as budget
from agent import auxiliary_client as ac
from agent import auxiliary_error_policy as aux_errors
from agent.auxiliary_budget import BudgetExceeded
from agent.auxiliary_client import async_call_llm, call_llm

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _isolated_ledger(tmp_path, monkeypatch):
    # conftest isolates HERMES_HOME per test, so the ledger is a throwaway file there.
    db_path = Path(budget.ledger_path())
    assert str(tmp_path) in str(db_path)
    budget.reset_ledger_cache()
    ac._reset_aux_unhealthy_cache()
    yield db_path
    budget.reset_ledger_cache()
    ac._reset_aux_unhealthy_cache()


def _set_config(monkeypatch, cfg: dict) -> None:
    monkeypatch.setattr(budget, "_aux_config", lambda: cfg)


def _rows(db_path: Path) -> list[sqlite3.Row]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute("SELECT * FROM aux_spend ORDER BY id").fetchall()
    finally:
        conn.close()


def _messages(chars: int = 300):
    return [{"role": "user", "content": "x" * chars}]


def _reserve(slot: str, subject=None, *, now=None, model: str = "gpt-4o-mini", max_tokens: int = 1000):
    return budget.reserve(slot, subject, model=model, provider="openai",
                          messages=_messages(), max_tokens=max_tokens, now=now)


# ── ledger: reserve / commit ────────────────────────────────────────────────


def test_reserve_writes_estimated_row_and_commit_replaces_it_with_actual_usage(monkeypatch, _isolated_ledger):
    _set_config(monkeypatch, {"budget": {"enabled": True}})
    reservation = _reserve("title_generation")
    assert reservation is not None and reservation.reserved_usd > 0
    rows = _rows(_isolated_ledger)
    assert len(rows) == 1
    assert rows[0]["state"] == "reserved"
    assert rows[0]["slot"] == "title_generation"
    assert rows[0]["usd"] == pytest.approx(reservation.reserved_usd)

    # gpt-4o-mini: $0.15/M input, $0.60/M output → 200 prompt + 500 completion = $0.00033.
    response = SimpleNamespace(
        model="gpt-4o-mini",
        usage=SimpleNamespace(prompt_tokens=200, completion_tokens=500, total_tokens=700),
    )
    budget.commit(reservation, response)

    row = _rows(_isolated_ledger)[0]
    assert row["state"] == "committed"
    assert row["usd"] == pytest.approx(200 * 0.15 / 1e6 + 500 * 0.60 / 1e6)
    assert row["prompt_tokens"] == 200
    assert row["output_tokens"] == 500


def test_commit_without_usage_keeps_the_reservation(monkeypatch, _isolated_ledger):
    _set_config(monkeypatch, {"budget": {"enabled": True}})
    reservation = _reserve("title_generation")
    assert reservation is not None
    budget.commit(reservation, SimpleNamespace(model="gpt-4o-mini", usage=None))

    row = _rows(_isolated_ledger)[0]
    assert row["state"] == "reserved"
    assert row["usd"] == pytest.approx(reservation.reserved_usd)


def test_estimate_is_prompt_tokens_times_input_plus_max_tokens_times_output():
    estimate = budget.estimate_call_usd(
        model="gpt-4o-mini", provider="openai", messages=_messages(300), max_tokens=1000)
    prompt_tokens = 300 // 3 + 1
    assert estimate == pytest.approx(prompt_tokens * 0.15 / 1e6 + 1000 * 0.60 / 1e6)


def test_unpriced_model_reserves_zero_usd_but_still_counts_calls(monkeypatch, _isolated_ledger):
    _set_config(monkeypatch, {"budget": {"enabled": True, "per_hour_usd": 0, "per_day_usd": 0,
                                         "global_per_day_usd": 0, "per_subject_calls": 1}})
    reservation = _reserve("custom_slot", "kanban:t_1", model="totally-unpriced-model-xyz")
    assert reservation is not None and reservation.reserved_usd == 0.0
    with pytest.raises(BudgetExceeded) as denied:
        _reserve("custom_slot", "kanban:t_1", model="totally-unpriced-model-xyz")
    assert denied.value.bucket == "subject_calls"


# ── ledger: deny buckets ────────────────────────────────────────────────────


def test_per_hour_limit_denies_before_any_second_row(monkeypatch, _isolated_ledger):
    _set_config(monkeypatch, {"budget": {"enabled": True, "per_hour_usd": 0.001,
                                         "per_day_usd": 0, "global_per_day_usd": 0,
                                         "per_subject_calls": 0}})
    assert _reserve("approval") is not None
    with pytest.raises(BudgetExceeded) as denied:
        _reserve("approval")
    assert denied.value.bucket == "slot_hour"
    assert denied.value.slot == "approval"
    assert len(_rows(_isolated_ledger)) == 1


def test_per_day_limit_is_per_slot(monkeypatch, _isolated_ledger):
    _set_config(monkeypatch, {"budget": {"enabled": True, "per_hour_usd": 0,
                                         "per_day_usd": 0.001, "global_per_day_usd": 0,
                                         "per_subject_calls": 0}})
    assert _reserve("approval") is not None
    # Another slot has its own day bucket and is unaffected.
    assert _reserve("compression") is not None
    with pytest.raises(BudgetExceeded) as denied:
        _reserve("approval")
    assert denied.value.bucket == "slot_day"


def test_slot_budget_overrides_the_global_defaults(monkeypatch, _isolated_ledger):
    _set_config(monkeypatch, {
        "budget": {"enabled": True, "per_hour_usd": 100.0, "per_day_usd": 0,
                   "global_per_day_usd": 0, "per_subject_calls": 0},
        "kanban_decomposer": {"budget": {"per_hour_usd": 0.001}},
    })
    assert _reserve("approval") is not None
    assert _reserve("kanban_decomposer") is not None
    with pytest.raises(BudgetExceeded) as denied:
        _reserve("kanban_decomposer")
    assert denied.value.slot == "kanban_decomposer" and denied.value.bucket == "slot_hour"


def test_global_day_limit_spans_slots(monkeypatch, _isolated_ledger):
    _set_config(monkeypatch, {"budget": {"enabled": True, "per_hour_usd": 0, "per_day_usd": 0,
                                         "global_per_day_usd": 0.001, "per_subject_calls": 0}})
    assert _reserve("approval") is not None
    with pytest.raises(BudgetExceeded) as denied:
        _reserve("compression")
    assert denied.value.bucket == "global_day"


def test_subject_calls_bucket_is_per_subject(monkeypatch, _isolated_ledger):
    _set_config(monkeypatch, {"budget": {"enabled": True, "per_hour_usd": 0, "per_day_usd": 0,
                                         "global_per_day_usd": 0, "per_subject_calls": 2}})
    assert _reserve("kanban_decomposer", "kanban:t_a") is not None
    assert _reserve("kanban_decomposer", "kanban:t_a") is not None
    assert _reserve("kanban_decomposer", "kanban:t_b") is not None
    with pytest.raises(BudgetExceeded) as denied:
        _reserve("kanban_decomposer", "kanban:t_a")
    assert denied.value.bucket == "subject_calls"
    assert denied.value.subject == "kanban:t_a"


def test_disabled_gate_admits_without_touching_the_ledger(monkeypatch, _isolated_ledger):
    _set_config(monkeypatch, {"budget": {"enabled": False}})
    assert _reserve("title_generation") is None
    assert not _isolated_ledger.exists()


def test_config_is_read_through_load_config_readonly(monkeypatch, _isolated_ledger):
    """Hot-read path: the gate reads ``auxiliary.budget`` from config, not the monkeypatched helper."""
    import hermes_cli.config as config_mod
    monkeypatch.setattr(config_mod, "load_config_readonly",
                        lambda: {"auxiliary": {"budget": {"enabled": False}}})
    assert budget.reserve("title_generation", None, model="gpt-4o-mini", messages=_messages()) is None


# ── ledger: day window reset ────────────────────────────────────────────────


def test_day_window_rolls_over_at_utc_midnight(monkeypatch, _isolated_ledger):
    _set_config(monkeypatch, {"budget": {"enabled": True, "per_hour_usd": 0,
                                         "per_day_usd": 0.001, "global_per_day_usd": 0,
                                         "per_subject_calls": 0}})
    late_day = datetime(2026, 12, 18, 23, 59, 30, tzinfo=UTC).timestamp()
    next_day = datetime(2026, 12, 19, 0, 0, 30, tzinfo=UTC).timestamp()

    assert _reserve("approval", now=late_day) is not None
    with pytest.raises(BudgetExceeded):
        _reserve("approval", now=late_day)
    # Midnight UTC: a new day bucket, the next day's reservation is admitted.
    assert _reserve("approval", now=next_day) is not None


# ── ledger: persistence across process restart ──────────────────────────────


def test_ledger_survives_a_process_restart(monkeypatch, _isolated_ledger):
    _set_config(monkeypatch, {"budget": {"enabled": True, "per_hour_usd": 0.001,
                                         "per_day_usd": 0, "global_per_day_usd": 0,
                                         "per_subject_calls": 0}})
    assert _reserve("approval") is not None

    script = """
from agent import auxiliary_budget as b
b._aux_config = lambda: {"budget": {"enabled": True, "per_hour_usd": 0.001, "per_day_usd": 0,
                                    "global_per_day_usd": 0, "per_subject_calls": 0}}
try:
    b.reserve("approval", None, model="gpt-4o-mini", provider="openai",
              messages=[{"role": "user", "content": "x" * 300}], max_tokens=1000)
except b.BudgetExceeded as exc:
    print("DENIED", exc.bucket, b.ledger_path())
else:
    raise SystemExit("FAIL: fresh process admitted a second call past the hour budget")
"""
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=str(_PROJECT_ROOT), capture_output=True, text=True,
        env={**os.environ, "HERMES_HOME": str(_isolated_ledger.parent)},
        timeout=120, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("DENIED slot_hour")


# ── call_llm integration ────────────────────────────────────────────────────


def _ok_response():
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = "OK"
    resp.choices[0].message.tool_calls = None
    resp.usage = None  # commit keeps the reservation (no actual usage to price)
    resp.model = "gpt-4o-mini"
    return resp


class _HttpError(Exception):
    """A provider error carrying an HTTP status, like the SDK's ``APIStatusError``."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


def _quota_429() -> Exception:
    return _HttpError(
        "Error code: 429 - {'error': {'message': 'Weekly usage limit reached', "
        "'type': 'usage_limit_reached', 'code': 'rate_limit_exceeded'}}", 429)


def _client(base_url: str, create):
    client = MagicMock()
    client.base_url = base_url
    client.chat.completions.create = create
    return client


def _walk_patches(primary, main_chain_selections):
    return (
        patch("agent.auxiliary_client._resolve_task_provider_model",
              return_value=("auto", None, None, None, None)),
        patch("agent.auxiliary_client._get_cached_client", return_value=(primary, "gpt-4o-mini")),
        patch("agent.auxiliary_client._try_configured_fallback_chain", return_value=(None, None, "")),
        patch("agent.auxiliary_client._try_main_fallback_chain",
              side_effect=list(main_chain_selections) + [(None, None, "")]),
        patch("agent.auxiliary_client._try_payment_fallback", return_value=(None, None, "")),
    )


def test_fallback_attempts_each_consume_budget(monkeypatch, _isolated_ledger):
    monkeypatch.setattr(budget, "estimate_call_usd", lambda **kw: 1.0)
    _set_config(monkeypatch, {"budget": {"enabled": True, "per_hour_usd": 5.0,
                                         "per_day_usd": 0, "global_per_day_usd": 0,
                                         "per_subject_calls": 0}})
    primary = _client("http://127.0.0.1:1/v1", MagicMock(side_effect=_quota_429()))
    lane_b = _client("http://127.0.0.1:2/v1", MagicMock(return_value=_ok_response()))

    patches = _walk_patches(primary, [(lane_b, "gpt-4o-mini", "custom")])
    with patches[0], patches[1], patches[2], patches[3], patches[4]:
        result = call_llm(task="kanban_decomposer", messages=_messages(), subject="kanban:t_1")

    assert result.choices[0].message.content == "OK"
    rows = _rows(_isolated_ledger)
    assert [(r["slot"], r["state"], r["usd"]) for r in rows] == [
        ("kanban_decomposer", "reserved", 1.0),   # primary failed: reservation stands
        ("kanban_decomposer", "reserved", 1.0),   # fallback served, no usage → reservation stands
    ]
    assert all(r["subject"] == "kanban:t_1" for r in rows)


def test_budget_exhaustion_during_fallback_stops_the_chain_before_the_next_provider(monkeypatch, _isolated_ledger):
    monkeypatch.setattr(budget, "estimate_call_usd", lambda **kw: 1.0)
    _set_config(monkeypatch, {"budget": {"enabled": True, "per_hour_usd": 1.0,
                                         "per_day_usd": 0, "global_per_day_usd": 0,
                                         "per_subject_calls": 0}})
    primary = _client("http://127.0.0.1:1/v1", MagicMock(side_effect=_quota_429()))
    lane_b = _client("http://127.0.0.1:2/v1", MagicMock(return_value=_ok_response()))
    lane_c = _client("http://127.0.0.1:3/v1", MagicMock(return_value=_ok_response()))
    patches = _walk_patches(primary, [(lane_b, "gpt-4o-mini", "custom"),
                                      (lane_c, "gpt-4o-mini", "custom")])
    with patches[0], patches[1], patches[2], patches[3] as main_chain, patches[4]:
        with pytest.raises(BudgetExceeded) as denied:
            call_llm(task="kanban_decomposer", messages=_messages(), subject="kanban:t_1")

    assert denied.value.bucket == "slot_hour"
    # The primary was admitted and called; the fallback never reached a provider.
    assert primary.chat.completions.create.call_count == 1
    lane_b.chat.completions.create.assert_not_called()
    lane_c.chat.completions.create.assert_not_called()
    # The chain did not advance past the denied candidate and no deny row was written.
    assert main_chain.call_count == 1
    assert len(_rows(_isolated_ledger)) == 1


def test_denied_call_never_reaches_the_provider(monkeypatch, _isolated_ledger):
    monkeypatch.setattr(budget, "estimate_call_usd", lambda **kw: 1.0)
    _set_config(monkeypatch, {"budget": {"enabled": True, "per_hour_usd": 1.0,
                                         "per_day_usd": 0, "global_per_day_usd": 0,
                                         "per_subject_calls": 0}})
    assert budget.reserve("kanban_decomposer", "kanban:t_9", model="gpt-4o-mini",
                          messages=_messages()) is not None  # budget now full
    primary = _client("http://127.0.0.1:1/v1", MagicMock(return_value=_ok_response()))
    patches = _walk_patches(primary, [])
    with patches[0], patches[1], patches[2], patches[3], patches[4]:
        with pytest.raises(BudgetExceeded):
            call_llm(task="kanban_decomposer", messages=_messages(), subject="kanban:t_9")
    primary.chat.completions.create.assert_not_called()


def test_budget_exceeded_is_not_retried_on_the_same_provider(monkeypatch, _isolated_ledger):
    monkeypatch.setattr(budget, "estimate_call_usd", lambda **kw: 1.0)
    _set_config(monkeypatch, {"budget": {"enabled": True, "per_hour_usd": 1.0,
                                         "per_day_usd": 0, "global_per_day_usd": 0,
                                         "per_subject_calls": 0}})
    server_error = _HttpError("Error code: 500 - internal server error", 500)
    primary = _client("http://127.0.0.1:1/v1", MagicMock(side_effect=server_error))
    monkeypatch.setattr(ac, "_transient_retry_count", lambda: 3)
    monkeypatch.setattr(ac.time, "sleep", lambda *_: None)
    lane_b = _client("http://127.0.0.1:2/v1", MagicMock(return_value=_ok_response()))
    patches = _walk_patches(primary, [(lane_b, "gpt-4o-mini", "custom")])
    with patches[0], patches[1], patches[2], patches[3], patches[4]:
        with pytest.raises(BudgetExceeded):
            call_llm(task="kanban_decomposer", messages=_messages())

    # First (transient) attempt spent the hour budget; the retry was denied before resending,
    # and the fallback chain was never consulted.
    assert primary.chat.completions.create.call_count == 1
    lane_b.chat.completions.create.assert_not_called()


def test_budget_exceeded_verdict_is_terminal_for_the_ladder():
    exc = BudgetExceeded("denied", slot="approval", subject=None, bucket="slot_hour", limit=1.0, current=1.0)
    verdict = aux_errors.classify_attempt(exc, "openai")
    assert verdict.retryable is False
    assert verdict.should_fallback is False
    assert aux_errors.same_provider_retry(verdict) is False
    assert aux_errors.ladder_accepts(aux_errors.Failure(exc, verdict)) is False
    assert aux_errors.fallback_label(aux_errors.Failure(exc, verdict)) is None


@pytest.mark.asyncio
async def test_async_call_llm_charges_each_attempt(monkeypatch, _isolated_ledger):
    monkeypatch.setattr(budget, "estimate_call_usd", lambda **kw: 1.0)
    _set_config(monkeypatch, {"budget": {"enabled": True, "per_hour_usd": 5.0,
                                         "per_day_usd": 0, "global_per_day_usd": 0,
                                         "per_subject_calls": 0}})
    primary = _client("http://127.0.0.1:1/v1", AsyncMock(side_effect=_quota_429()))
    lane_b = _client("http://127.0.0.1:2/v1", AsyncMock(return_value=_ok_response()))
    patches = _walk_patches(primary, [(lane_b, "gpt-4o-mini", "custom")])
    with patches[0], patches[1], patches[2], patches[3], patches[4], \
            patch("agent.auxiliary_client._to_async_client", side_effect=lambda c, m, **kw: (c, m)):
        result = await async_call_llm(task="kanban_decomposer", messages=_messages(), subject="kanban:t_2")
    assert result.choices[0].message.content == "OK"
    assert len(_rows(_isolated_ledger)) == 2


# ── streaming moa_aggregator path (direct Responses-shim branch) ─────────────

def _codex_stream_client(create):
    """A real ``CodexAuxiliaryClient`` whose Responses-shim ``create`` is replaced by mock."""
    real_client = SimpleNamespace(
        api_key="test-key",
        base_url="https://chatgpt.com/backend-api/codex/",
        close=lambda: None,
    )
    client = ac.CodexAuxiliaryClient(real_client, "gpt-5.6-sol")
    client.chat.completions.create = create
    return client


def test_streaming_codex_attempt_is_denied_before_the_provider(monkeypatch, _isolated_ledger):
    """The direct Responses-shim streaming branch must reserve: a denied open never reaches
    the provider and never enters credential recovery."""
    monkeypatch.setattr(budget, "estimate_call_usd", lambda **kw: 1.0)
    _set_config(monkeypatch, {"budget": {"enabled": True, "per_hour_usd": 1.0,
                                         "per_day_usd": 0, "global_per_day_usd": 0,
                                         "per_subject_calls": 0}})
    assert budget.reserve("moa_aggregator", "kanban:t_9", model="gpt-5.6-sol",
                          messages=_messages()) is not None  # budget now full
    direct_create = MagicMock()
    client = _codex_stream_client(direct_create)
    refresh = MagicMock(return_value=True)
    monkeypatch.setattr(ac, "_get_cached_client", lambda *a, **k: (client, "gpt-5.6-sol"))
    monkeypatch.setattr(ac, "_refresh_provider_credentials", refresh)

    with pytest.raises(BudgetExceeded) as denied:
        call_llm(task="moa_aggregator", provider="openai-codex", model="gpt-5.6-sol",
                 messages=_messages(), stream=True, subject="kanban:t_9")

    assert denied.value.slot == "moa_aggregator"
    assert denied.value.bucket == "slot_hour"
    direct_create.assert_not_called()
    refresh.assert_not_called()
    assert len(_rows(_isolated_ledger)) == 1  # only the pre-filled reservation


def test_streaming_codex_success_leaves_a_ledger_row(monkeypatch, _isolated_ledger):
    monkeypatch.setattr(budget, "estimate_call_usd", lambda **kw: 0.25)
    _set_config(monkeypatch, {"budget": {"enabled": True, "per_hour_usd": 5.0,
                                         "per_day_usd": 0, "global_per_day_usd": 0,
                                         "per_subject_calls": 0}})
    completed = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
    )
    direct_create = MagicMock(return_value=completed)
    client = _codex_stream_client(direct_create)
    monkeypatch.setattr(ac, "_get_cached_client", lambda *a, **k: (client, "gpt-5.6-sol"))

    result = call_llm(task="moa_aggregator", provider="openai-codex", model="gpt-5.6-sol",
                      messages=_messages(), stream=True, subject="kanban:t_1")

    assert result is completed
    direct_create.assert_called_once()
    rows = _rows(_isolated_ledger)
    assert [(r["slot"], r["subject"], r["state"], r["usd"]) for r in rows] == [
        ("moa_aggregator", "kanban:t_1", "reserved", 0.25),  # no usage → reservation stands
    ]


def test_streaming_codex_credential_retry_reserves_again_and_denial_stops_the_ladder(
    monkeypatch, _isolated_ledger
):
    """Each physical streaming open reserves separately: the credential-rung re-send is denied
    by the budget the first attempt spent, and the ladder stops there."""
    monkeypatch.setattr(budget, "estimate_call_usd", lambda **kw: 1.0)
    _set_config(monkeypatch, {"budget": {"enabled": True, "per_hour_usd": 1.0,
                                         "per_day_usd": 0, "global_per_day_usd": 0,
                                         "per_subject_calls": 0}})
    auth_error = _HttpError("Error code: 401 - invalid bearer token", 401)
    direct_create = MagicMock(side_effect=auth_error)
    client = _codex_stream_client(direct_create)
    monkeypatch.setattr(ac, "_get_cached_client", lambda *a, **k: (client, "gpt-5.6-sol"))
    monkeypatch.setattr(ac, "_refresh_provider_credentials", MagicMock(return_value=True))

    with pytest.raises(BudgetExceeded):
        call_llm(task="moa_aggregator", provider="openai-codex", model="gpt-5.6-sol",
                 messages=_messages(), stream=True, subject="kanban:t_3")

    assert direct_create.call_count == 1  # the rebuilt-client re-send never left the gate
    rows = _rows(_isolated_ledger)
    assert [(r["slot"], r["subject"], r["usd"]) for r in rows] == [
        ("moa_aggregator", "kanban:t_3", 1.0),
    ]
