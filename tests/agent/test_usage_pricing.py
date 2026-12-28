from datetime import date, datetime, timedelta, timezone, UTC
from decimal import Decimal
from types import SimpleNamespace

import pytest

from agent import usage_pricing

from agent.usage_pricing import (
    _OFFICIAL_DOCS_PRICING,
    CanonicalUsage,
    format_cost_label,
    estimate_usage_cost,
    get_pricing_entry,
    normalize_usage,
    resolve_billing_route,
)


def test_astra_whole_request_price_tier_includes_cache_writes():
    below = estimate_usage_cost(
        "gpt-6-astra",
        CanonicalUsage(input_tokens=100_000, output_tokens=10_000, cache_read_tokens=10_000, cache_write_tokens=10_000),
        provider="openai",
    )
    above = estimate_usage_cost(
        "gpt-6-astra",
        CanonicalUsage(input_tokens=100_000, output_tokens=10_000, cache_read_tokens=100_000, cache_write_tokens=100_001),
        provider="openai",
    )

    # Whole-request tier: crossing 272K prompt tokens re-prices every component of the request,
    # including cache writes, at the *_above rates — so the cost ratio exceeds the token ratio.
    entry = _OFFICIAL_DOCS_PRICING[("openai", "gpt-6-astra")]
    assert above.amount_usd == (
        Decimal(100_000) * entry.input_cost_per_million_above
        + Decimal(10_000) * entry.output_cost_per_million_above
        + Decimal(100_000) * entry.cache_read_cost_per_million_above
        + Decimal(100_001) * entry.cache_write_cost_per_million_above
    ) / Decimal(1_000_000)
    assert below.amount_usd < above.amount_usd


_MODELS_DEV_REGISTRY = {
    "openai": {"models": {"gpt-5-nano": {"cost": {"input": 0.05, "output": 0.4, "cache_read": 0.005}}}},
    "xai": {"models": {"grok-4.3": {"cost": {"input": 1.25, "output": 2.5, "cache_read": 0.2}}}},
}
_USAGE = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000, cache_read_tokens=1_000_000)


@pytest.fixture
def models_dev_registry(monkeypatch):
    """A models.dev cache holding the vendors' rate cards; the providers' own /models carry no prices."""
    from agent import models_dev

    monkeypatch.setattr(models_dev, "_models_dev_cache", _MODELS_DEV_REGISTRY)
    monkeypatch.setattr("agent.usage_pricing.fetch_endpoint_model_metadata", lambda *_a, **_k: {})


@pytest.mark.parametrize(("provider", "base_url", "model", "expected"), [
    ("openai-api", "https://api.openai.com/v1", "gpt-5-nano", ("estimated", Decimal("0.455"))),
    ("openai", "", "gpt-5-nano", ("estimated", Decimal("0.455"))),
    ("xai", "https://api.x.ai/v1", "grok-4.3", ("estimated", Decimal("3.95"))),
    # The vendor's list price needs the vendor's own API: same provider name on
    # someone else's host, a downgraded origin, a subscription route or a custom
    # endpoint keep ``unknown`` rather than inheriting it.
    ("xai", "https://grok-relay.example.com/v1", "grok-4.3", ("unknown", None)),
    ("xai", "http://api.x.ai/v1", "grok-4.3", ("unknown", None)),
    ("xai-oauth", "https://api.x.ai/v1", "grok-4.3", ("unknown", None)),
    ("custom", "https://api.x.ai/v1", "grok-4.3", ("unknown", None)),
])
def test_direct_first_party_route_prices_models_missing_from_snapshot(models_dev_registry, provider, base_url, model, expected):
    cost = estimate_usage_cost(model, _USAGE, provider=provider, base_url=base_url)

    assert (cost.status, cost.amount_usd) == expected


def test_normalize_usage_reads_deepseek_native_cache_hit_tokens():
    """DeepSeek's native API (api.deepseek.com) reports context-cache hits as
    top-level prompt_cache_hit_tokens / prompt_cache_miss_tokens (with
    prompt_tokens = hit + miss), not OpenAI's nested
    prompt_tokens_details.cached_tokens. Before this fix, direct DeepSeek
    sessions always normalized to cache_read_tokens=0 — cache hits were
    invisible in accounting and billed at the full input rate (#61871)."""
    usage = SimpleNamespace(
        prompt_tokens=2000,
        completion_tokens=400,
        prompt_cache_hit_tokens=1500,
        prompt_cache_miss_tokens=500,
    )

    normalized = normalize_usage(usage, provider="deepseek", api_mode="chat_completions")

    assert normalized.cache_read_tokens == 1500
    # prompt_tokens includes cached; input = 2000 - 1500 = the miss bucket
    assert normalized.input_tokens == 500
    assert normalized.output_tokens == 400




def test_normalize_usage_openai_reads_top_level_anthropic_cache_fields():
    """Some OpenAI-compatible proxies (OpenRouter, Vercel AI Gateway, Cline) expose
    Anthropic-style cache token counts at the top level of the usage object when
    routing Claude models, instead of nesting them in prompt_tokens_details.

    Regression guard for the bug fixed in cline/cline#10266 — before this fix,
    the chat-completions branch of normalize_usage() only read
    prompt_tokens_details.cache_write_tokens and completely missed the
    cache_creation_input_tokens case, so cache writes showed as 0 and reflected
    inputTokens were overstated by the cache-write amount.
    """
    usage = SimpleNamespace(
        prompt_tokens=1000,
        completion_tokens=200,
        prompt_tokens_details=SimpleNamespace(cached_tokens=500),
        cache_creation_input_tokens=300,
    )

    normalized = normalize_usage(usage, provider="openrouter", api_mode="chat_completions")

    # Expected: cache read from prompt_tokens_details.cached_tokens (preferred),
    # cache write from top-level cache_creation_input_tokens (fallback).
    assert normalized.cache_read_tokens == 500
    assert normalized.cache_write_tokens == 300
    # input_tokens = prompt_total - cache_read - cache_write = 1000 - 500 - 300 = 200
    assert normalized.input_tokens == 200
    assert normalized.output_tokens == 200


















def test_bundled_pricing_skips_endpoint_metadata(monkeypatch):
    """An exact bundled price must not block on the provider's /models API."""
    monkeypatch.setattr(
        "agent.usage_pricing.fetch_endpoint_model_metadata",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("endpoint metadata should not be fetched")
        ),
    )

    entry = get_pricing_entry(
        "deepseek-chat",
        provider="deepseek",
        base_url="https://api.deepseek.com/v1",
    )

    assert entry is not None
    assert entry.source == "official_docs_snapshot"


def test_unknown_model_falls_back_to_endpoint_metadata(monkeypatch):
    """Models absent from the bundled table still use endpoint pricing."""
    monkeypatch.setattr(
        "agent.usage_pricing.fetch_endpoint_model_metadata",
        lambda *_args, **_kwargs: {
            "deepseek-future": {
                "pricing": {"prompt": "0.000001", "completion": "0.000002"}
            }
        },
    )

    entry = get_pricing_entry(
        "deepseek-future",
        provider="deepseek",
        base_url="https://api.deepseek.com/v1",
    )

    assert entry is not None
    assert entry.source == "provider_models_api"
    assert entry.input_cost_per_million == Decimal(1)
    assert entry.output_cost_per_million == Decimal(2)




def test_deepseek_deprecated_aliases_price_as_flash():
    """Invariant: deepseek-v4-flash / deepseek-chat / deepseek-reasoner are retired aliases
    served by the current Flash model — they must bill at identical rates to the
    ``deepseek-flash`` entry, or sessions on the legacy names over/under-report cost."""
    flash = get_pricing_entry("deepseek-flash", provider="deepseek")
    assert flash is not None
    for alias in ("deepseek-v4-flash", "deepseek-chat", "deepseek-reasoner"):
        entry = get_pricing_entry(alias, provider="deepseek")
        assert entry is not None, alias
        assert entry.input_cost_per_million == flash.input_cost_per_million, alias
        assert entry.output_cost_per_million == flash.output_cost_per_million, alias
        assert (
            entry.cache_read_cost_per_million == flash.cache_read_cost_per_million
        ), alias


def test_deepseek_peak_hour_boundaries_after_switchover(monkeypatch):
    """Peak windows are half-open [01:00, 04:00) and [06:00, 10:00) UTC:
    hours 1, 2, 3 and 6, 7, 8, 9 are peak; 0, 4, 5, 10+ are off-peak."""
    usage = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    off_peak = Decimal("0.75")  # flash: $0.15 in + $0.60 out per 1M
    for hour, peak in [
        (0, False), (1, True), (2, True), (3, True), (4, False),
        (5, False), (6, True), (7, True), (8, True), (9, True),
        (10, False), (11, False), (23, False),
    ]:
        now = datetime(2026, 9, 14, hour, 30, tzinfo=UTC)  # live card
        monkeypatch.setattr(usage_pricing, "_UTC_NOW", lambda: now)
        result = estimate_usage_cost("deepseek-v4-flash", usage, provider="deepseek")
        expected = off_peak * (Decimal(2) if peak else Decimal(1))
        assert result.amount_usd == expected, f"hour {hour}"
        assert any("peak" in note for note in result.notes) == peak, f"hour {hour}"


def test_deepseek_peak_hours_off_on_weekends(monkeypatch):
    """Peak hours only apply Monday through Friday; weekends are always off-peak."""
    usage = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    off_peak = Decimal("0.75")  # flash: $0.15 in + $0.60 out per 1M
    # 2026-09-12 is Saturday (isoweekday=6), 2026-09-13 is Sunday (isoweekday=7)
    for day, weekday_name in [(12, "Saturday"), (13, "Sunday")]:
        for hour in [1, 2, 3, 6, 7, 8, 9]:  # peak hours on weekdays
            now = datetime(2026, 9, day, hour, 30, tzinfo=UTC)
            monkeypatch.setattr(usage_pricing, "_UTC_NOW", lambda: now)
            result = estimate_usage_cost("deepseek-v4-flash", usage, provider="deepseek")
            assert result.amount_usd == off_peak, f"{weekday_name} hour {hour}"
            assert not any("peak" in note for note in result.notes), f"{weekday_name} hour {hour}"


def test_deepseek_chinese_holidays_are_off_peak(monkeypatch):
    """Chinese public holidays are off-peak in full, so a weekday holiday inside
    a peak window bills 1x rather than 2x — the rule DeepSeek states alongside
    the peak windows ("excluding Chinese public holidays ... including Chinese
    public holidays in full").

    Vectors from 国务院办公厅关于2026年部分节假日安排的通知 (国办发明电〔2025〕7号).
    """
    usage = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    off_peak = Decimal("0.75")  # flash: $0.15 in + $0.60 out per 1M
    peak = off_peak * 2
    # (date, label) — weekday holidays that overlap a peak window.
    for stamp, label in [
        (date(2026, 10, 1), "National Day Thu"),
        (date(2026, 10, 2), "National Day Fri"),
        (date(2026, 10, 5), "National Day Mon"),
        (date(2026, 10, 6), "National Day Tue"),
        (date(2026, 10, 7), "National Day Wed"),
        (date(2026, 9, 25), "Mid-Autumn Fri"),
        (date(2027, 1, 1), "2027 New Year Fri"),
        (date(2027, 2, 5), "2027 Spring Festival Fri"),
        (date(2027, 10, 1), "2027 National Day Fri"),
    ]:
        for hour in (2, 7):  # one hour from each peak window
            now = datetime(stamp.year, stamp.month, stamp.day, hour, 30, tzinfo=UTC)
            monkeypatch.setattr(usage_pricing, "_UTC_NOW", lambda: now)
            result = estimate_usage_cost("deepseek-v4-flash", usage, provider="deepseek")
            assert result.amount_usd == off_peak, f"{label} hour {hour}"
            assert not any("peak" in note for note in result.notes), f"{label} hour {hour}"

    # The same weekday/hour one day either side of the National Day block is peak.
    for stamp in (date(2026, 9, 30), date(2026, 10, 8)):
        now = datetime(stamp.year, stamp.month, stamp.day, 2, 30, tzinfo=UTC)
        monkeypatch.setattr(usage_pricing, "_UTC_NOW", lambda: now)
        result = estimate_usage_cost("deepseek-v4-flash", usage, provider="deepseek")
        assert result.amount_usd == peak, stamp
        assert any("peak" in note for note in result.notes), stamp


def test_deepseek_makeup_work_weekends_stay_off_peak(monkeypatch):
    """调休 makeup-work days move a weekend into the work week (2026-09-20 Sun,
    2026-10-10 Sat), but DeepSeek bills weekends off-peak regardless — so these
    must NOT become peak just because the State Council calls them work days.
    They carry no holiday-set entry; the weekday gate alone keeps them 1x."""
    usage = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    off_peak = Decimal("0.75")
    for stamp in (date(2026, 9, 20), date(2026, 10, 10)):
        assert stamp not in usage_pricing._DEEPSEEK_CN_HOLIDAYS_2026, stamp
        for hour in (2, 7):
            now = datetime(stamp.year, stamp.month, stamp.day, hour, 30, tzinfo=UTC)
            monkeypatch.setattr(usage_pricing, "_UTC_NOW", lambda: now)
            result = estimate_usage_cost("deepseek-v4-flash", usage, provider="deepseek")
            assert result.amount_usd == off_peak, f"{stamp} hour {hour}"
            assert not any("peak" in note for note in result.notes), f"{stamp} hour {hour}"


def test_deepseek_holiday_calendar_covers_only_published_years(monkeypatch):
    """The table is a dated external fact: a date past its last row bills by the
    weekday gate alone, exactly as the dated rate cards fall back to the live
    snapshot.  A model that starts guessing holidays stops being an estimator."""
    usage = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    # 2027-01-01 (Friday) is in the published 2027 calendar -> off-peak.
    now = datetime(2027, 1, 1, 2, 30, tzinfo=UTC)
    monkeypatch.setattr(usage_pricing, "_UTC_NOW", lambda: now)
    result = estimate_usage_cost("deepseek-v4-flash", usage, provider="deepseek")
    assert result.amount_usd == Decimal("0.75")
    assert not any("peak" in note for note in result.notes)
    # 2027-01-04 is a normal working Monday -> peak.
    now = datetime(2027, 1, 4, 2, 30, tzinfo=UTC)
    monkeypatch.setattr(usage_pricing, "_UTC_NOW", lambda: now)
    result = estimate_usage_cost("deepseek-v4-flash", usage, provider="deepseek")
    assert result.amount_usd == Decimal("1.50")
    assert any("peak" in note for note in result.notes)
    # 2028-01-03 (Monday) has no published calendar row -> weekday gate alone (peak).
    now = datetime(2028, 1, 3, 2, 30, tzinfo=UTC)
    monkeypatch.setattr(usage_pricing, "_UTC_NOW", lambda: now)
    result = estimate_usage_cost("deepseek-v4-flash", usage, provider="deepseek")
    assert result.amount_usd == Decimal("1.50")
    assert any("peak" in note for note in result.notes)
    # Dates before the first row have no holiday set at all.
    assert usage_pricing._deepseek_holiday_set(datetime(2025, 12, 31, tzinfo=UTC)) == frozenset()


def test_deepseek_holiday_set_matches_the_state_council_calendar():
    """Guard the tables themselves: every entry is a weekday in its year,
    matching the published State Council counts (19 in 2026, 18 in 2027)."""
    for year, holidays, expected_count, makeup_days in (
        (
            2026,
            usage_pricing._DEEPSEEK_CN_HOLIDAYS_2026,
            19,
            (date(2026, 1, 4), date(2026, 2, 14), date(2026, 2, 28),
             date(2026, 5, 9), date(2026, 9, 20), date(2026, 10, 10)),
        ),
        (
            2027,
            usage_pricing._DEEPSEEK_CN_HOLIDAYS_2027,
            18,
            (date(2027, 1, 31), date(2027, 2, 14), date(2027, 5, 8),
             date(2027, 9, 26), date(2027, 10, 9)),
        ),
    ):
        assert all(isinstance(d, date) and d.year == year for d in holidays)
        assert all(d.isoweekday() <= 5 for d in holidays), "weekend dates are unreachable"
        assert len(holidays) == expected_count
        # No makeup-work weekend may appear here.
        for makeup in makeup_days:
            assert makeup not in holidays, makeup


def test_deepseek_peak_window_edges_cross_midnight(monkeypatch):
    """Exact window-edge timestamps: 00:59:59 off-peak, 01:00 peak,
    03:59:59 peak, 04:00 off-peak, 09:59:59 peak, 10:00 off-peak."""
    usage = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    cases = [
        ("00:59:59", False), ("01:00:00", True),
        ("03:59:59", True), ("04:00:00", False),
        ("09:59:59", True), ("10:00:00", False),
    ]
    for stamp, peak in cases:
        h, m, s = (int(x) for x in stamp.split(":"))
        now = datetime(2026, 9, 14, h, m, s, tzinfo=UTC)  # live card
        monkeypatch.setattr(usage_pricing, "_UTC_NOW", lambda: now)
        result = estimate_usage_cost("deepseek-v4-flash", usage, provider="deepseek")
        expected = Decimal("0.75") * (Decimal(2) if peak else Decimal(1))
        assert result.amount_usd == expected, stamp


def test_deepseek_off_peak_and_peak_amounts_match_official_table(monkeypatch):
    """1M input (cache miss) + 1M output at the official off-peak rates."""
    usage = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    for model, off_peak, peak in [
        ("deepseek-v4-flash", "0.75", "1.50"),  # $0.15 + $0.60; 2x
        ("deepseek-v4-pro", "2.64", "5.28"),  # $0.66 + $1.98; 2x
    ]:
        monkeypatch.setattr(
            usage_pricing,
            "_UTC_NOW",
            lambda: datetime(2026, 9, 14, 12, 0, tzinfo=UTC),
        )
        result = estimate_usage_cost(model, usage, provider="deepseek")
        assert result.amount_usd == Decimal(off_peak), model
        monkeypatch.setattr(
            usage_pricing,
            "_UTC_NOW",
            lambda: datetime(2026, 9, 14, 2, 0, tzinfo=UTC),
        )
        result = estimate_usage_cost(model, usage, provider="deepseek")
        assert result.amount_usd == Decimal(peak), model


def test_deepseek_cache_read_scales_at_peak(monkeypatch):
    """Cache-hit input also bills at 2x during peak (flash $0.003 -> $0.006)."""
    usage = CanonicalUsage(cache_read_tokens=1_000_000)
    monkeypatch.setattr(
        usage_pricing,
        "_UTC_NOW",
        lambda: datetime(2026, 9, 14, 12, 0, tzinfo=UTC),
    )
    result = estimate_usage_cost("deepseek-v4-flash", usage, provider="deepseek")
    assert result.amount_usd == Decimal("0.003")
    monkeypatch.setattr(
        usage_pricing,
        "_UTC_NOW",
        lambda: datetime(2026, 9, 14, 2, 0, tzinfo=UTC),
    )
    result = estimate_usage_cost("deepseek-v4-flash", usage, provider="deepseek")
    assert result.amount_usd == Decimal("0.006")


def test_deepseek_switchover_instant_boundary(monkeypatch):
    """Peak scaling starts at 2026-08-16T16:00Z: a peak-shaped hour before it
    bills at 1x, the first peak hour after it bills at 2x.  The switchover
    instant itself falls on a Sunday at 16:00Z, so the boundary cannot be
    observed at a peak hour directly — the nearest peak hours bracket it."""
    usage = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    # A peak-shaped hour (02:00 UTC, a Friday) BEFORE the switchover is not
    # scaled: billing had no time-of-day tier yet.
    before = estimate_usage_cost(
        "deepseek-v4-flash",
        usage,
        provider="deepseek",
        billing_time=datetime(2026, 8, 14, 2, 0, tzinfo=UTC),
    )
    assert not any("peak" in note for note in before.notes)
    # The first peak hour AFTER the switchover (the switchover lands on a
    # Sunday, so Mon 2026-08-17 02:00Z is the first one) IS scaled.
    after = estimate_usage_cost(
        "deepseek-v4-flash",
        usage,
        provider="deepseek",
        billing_time=datetime(2026, 8, 17, 2, 0, tzinfo=UTC),
    )
    assert any("peak" in note for note in after.notes)
    assert after.amount_usd == before.amount_usd * 2


def test_deepseek_billing_time_prices_historical_moment(monkeypatch):
    """billing_time prices a historical instant instead of the call time —
    pre-switchover sessions stay on the legacy flat card even when the
    report runs after the switchover (insights re-estimation, #85388 review)."""
    usage = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    # Report time is post-switchover peak; the session ran pre-switchover.
    monkeypatch.setattr(
        usage_pricing,
        "_UTC_NOW",
        lambda: datetime(2026, 9, 14, 2, 0, tzinfo=UTC),
    )
    result = estimate_usage_cost(
        "deepseek-v4-flash",
        usage,
        provider="deepseek",
        billing_time=datetime(2026, 8, 10, 2, 0, tzinfo=UTC),
    )
    # Pre-switchover: no peak tier existed, so the report-time peak hour must
    # not leak into a past request.
    assert not any("peak" in note for note in result.notes)
    # Post-switchover session in a peak hour → 2x off-peak.
    result = estimate_usage_cost(
        "deepseek-v4-flash",
        usage,
        provider="deepseek",
        billing_time=datetime(2026, 9, 14, 2, 0, tzinfo=UTC),
    )
    assert result.amount_usd == Decimal("1.50")
    assert any("peak" in note for note in result.notes)
    # Post-switchover session in an off-peak hour → 1x.
    result = estimate_usage_cost(
        "deepseek-v4-flash",
        usage,
        provider="deepseek",
        billing_time=datetime(2026, 9, 14, 12, 0, tzinfo=UTC),
    )
    assert result.amount_usd == Decimal("0.75")


def test_deepseek_billing_time_rejects_naive_datetime():
    """A naive billing_time would compare against an aware constant and
    either raise TypeError or silently misprice — fail loudly instead. The
    check runs before provider branching, so it exempts no route."""
    usage = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    naive = datetime(2026, 8, 17, 2, 0)  # naive
    for model, provider in (("deepseek-v4-flash", "deepseek"), ("gpt-5.6-luna", "openai")):
        with pytest.raises(ValueError):
            estimate_usage_cost(
                model,
                usage,
                provider=provider,
                billing_time=naive,
            )


def test_deepseek_billing_time_normalized_to_utc():
    """A non-UTC aware billing_time is normalized before hour selection:
    10:00 +08:00 == 02:00 UTC — a peak hour."""
    usage = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    result = estimate_usage_cost(
        "deepseek-v4-flash",
        usage,
        provider="deepseek",
        billing_time=datetime(
            2026, 9, 14, 10, 0, tzinfo=timezone(timedelta(hours=8))
        ),
    )
    assert result.amount_usd == Decimal("1.50")
    assert any("peak" in note for note in result.notes)


def test_deepseek_billing_time_does_not_affect_other_providers():
    """billing_time is ignored for non-DeepSeek routes."""
    usage = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    result = estimate_usage_cost(
        "gpt-5.6-luna",
        usage,
        provider="openai",
        billing_time=datetime(2026, 8, 17, 2, 0, tzinfo=UTC),
    )
    assert result.amount_usd == Decimal("7.00")
    assert not any("peak" in note for note in result.notes)


def test_deepseek_peak_hour_does_not_affect_other_providers(monkeypatch):
    """The 2x peak multiplier is DeepSeek-only."""
    usage = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    monkeypatch.setattr(
        usage_pricing,
        "_UTC_NOW",
        lambda: datetime(2026, 8, 17, 2, 0, tzinfo=UTC),  # peak hour
    )
    result = estimate_usage_cost("gpt-5.6-luna", usage, provider="openai")
    assert result.amount_usd == Decimal("7.00")  # $1 + $6 per 1M
    assert not any("peak" in note for note in result.notes)


def test_bedrock_claude_rows_all_carry_cache_pricing():
    """Invariant: every Bedrock Claude pricing row must carry cache-read AND
    cache-write rates, otherwise a cached session prices as ``unknown``.

    Bedrock Claude routes through the AnthropicBedrock SDK and injects
    cache_control, so cached tokens are always reported — the pricing layer
    must be able to value them.  See #50295.
    """
    from agent.usage_pricing import _OFFICIAL_DOCS_PRICING

    claude_rows = [
        (prov, model)
        for (prov, model) in _OFFICIAL_DOCS_PRICING
        if prov == "bedrock" and "claude" in model
    ]
    assert claude_rows, "expected at least one bedrock Claude pricing row"
    for key in claude_rows:
        entry = _OFFICIAL_DOCS_PRICING[key]
        assert entry.input_cost_per_million is not None, key
        assert entry.cache_read_cost_per_million is not None, key
        assert entry.cache_write_cost_per_million is not None, key
        # Cache reads are cheaper than fresh input; cache writes cost more.
        assert entry.cache_read_cost_per_million < entry.input_cost_per_million, key
        assert entry.cache_write_cost_per_million > entry.input_cost_per_million, key






def test_bedrock_versioned_inference_profile_resolves_to_bare_pricing():
    """Bedrock profile IDs may include the provider's dated version suffix.

    The pricing table intentionally uses shorter model-family IDs, so the
    lookup needs a longest-prefix fallback after stripping the region scope.
    """
    bare = get_pricing_entry("anthropic.claude-sonnet-4-6", provider="bedrock")
    assert bare is not None

    for model in (
        "us.anthropic.claude-sonnet-4-6-20250514-v1:0",
        "global.anthropic.claude-sonnet-4-6-20250514-v1:0",
    ):
        scoped = get_pricing_entry(model, provider="bedrock")
        assert scoped is not None, model
        assert scoped.input_cost_per_million == bare.input_cost_per_million
        assert scoped.output_cost_per_million == bare.output_cost_per_million
        assert scoped.cache_read_cost_per_million == bare.cache_read_cost_per_million
        assert scoped.cache_write_cost_per_million == bare.cache_write_cost_per_million






def test_bedrock_claude_cached_session_estimates_cost_not_unknown():
    """A Bedrock Claude session with cache hits must produce a dollar estimate,
    not ``unknown`` — the user-visible symptom in #50295.
    """
    bedrock_url = "https://bedrock-runtime.us-east-1.amazonaws.com"
    usage = SimpleNamespace(
        input_tokens=55,
        output_tokens=7113,
        cache_read_input_tokens=1369379,
        cache_creation_input_tokens=42135,
    )
    canonical = normalize_usage(usage, provider="bedrock", api_mode="anthropic_messages")
    assert canonical.cache_read_tokens == 1369379
    assert canonical.cache_write_tokens == 42135

    result = estimate_usage_cost(
        "us.anthropic.claude-opus-4-6",
        canonical,
        provider="bedrock",
        base_url=bedrock_url,
    )
    assert result.status == "estimated"
    assert result.amount_usd is not None


@pytest.mark.parametrize("bare", ["claude-opus-5", "claude-opus-5-5", "claude-opus-5-6", "claude-sonnet-5-6", "claude-fable-5-2"])
@pytest.mark.parametrize("scope", ["", "us.", "global."])
def test_bedrock_claude_opus_5_prices_like_direct_anthropic(bare, scope):
    """Regression for #100848: Bedrock bills Claude at Anthropic's per-token
    rates, so a Bedrock Opus 5 / 5.5 session must price from the snapshot at
    the direct-Anthropic rates instead of falling through to ``unknown``."""
    direct = get_pricing_entry(bare, provider="anthropic")
    scoped = get_pricing_entry(f"{scope}anthropic.{bare}", provider="bedrock")
    assert direct is not None and scoped is not None
    assert scoped.source == "official_docs_snapshot"
    for field in ("input", "output", "cache_read", "cache_write"):
        attr = f"{field}_cost_per_million"
        assert getattr(scoped, attr) == getattr(direct, attr), attr


def test_static_bedrock_catalog_claude_models_price_from_snapshot():
    """Every Claude id Hermes offers in the offline Bedrock picker must price
    from the official snapshot; a missing row records $0 / ``unknown``."""
    from hermes_cli.models_catalog_static import _PROVIDER_MODELS

    claude_ids = [m for m in _PROVIDER_MODELS["bedrock"] if "anthropic.claude" in m]
    assert claude_ids
    for model in claude_ids:
        entry = get_pricing_entry(model, provider="bedrock")
        assert entry is not None and entry.source == "official_docs_snapshot", model


def test_fireworks_router_fast_tier_prices_distinctly():
    """Fast serving tiers live under accounts/fireworks/routers/<name>-fast and
    bill at higher rates than the standard model — the routing layer's
    rsplit("/", 1) must land on the distinct fast-tier entry."""
    standard = get_pricing_entry(
        "accounts/fireworks/models/kimi-k2p6",
        provider="fireworks",
        base_url="https://api.fireworks.ai/inference/v1",
    )
    fast = get_pricing_entry(
        "accounts/fireworks/routers/kimi-k2p6-fast",
        provider="fireworks",
        base_url="https://api.fireworks.ai/inference/v1",
    )
    assert standard is not None and fast is not None
    assert fast.input_cost_per_million > standard.input_cost_per_million
    assert fast.output_cost_per_million > standard.output_cost_per_million












def test_google_and_vertex_routes_share_official_pricing_snapshot():
    """Direct Gemini, Vertex, and Vertex's OpenAI-compatible hostname must
    all normalize to the Google official-pricing route.
    """
    routes = (
        resolve_billing_route("model", provider="gemini"),
        resolve_billing_route("google/model", provider="vertex"),
        resolve_billing_route(
            "google/model",
            provider="custom",
            base_url="https://aiplatform.googleapis.com/v1/projects/example",
        ),
    )

    assert all(route.provider == "google" for route in routes)
    assert all(route.billing_mode == "official_docs_snapshot" for route in routes)


def test_vertex_default_model_estimates_cached_usage(monkeypatch):
    """The bundled Vertex profile's default auxiliary model must fall back to
    Google snapshot pricing when the OpenAI-compatible endpoint has no model
    metadata, including for cache-read accounting.
    """
    from providers import get_provider_profile

    monkeypatch.setattr(
        "agent.usage_pricing.fetch_endpoint_model_metadata",
        lambda *_args, **_kwargs: {},
    )
    vertex = get_provider_profile("vertex")
    result = estimate_usage_cost(
        vertex.default_aux_model,
        CanonicalUsage(input_tokens=100, output_tokens=100, cache_read_tokens=100),
        provider=vertex.name,
        base_url=vertex.base_url,
    )

    assert result.status == "estimated"
    assert result.amount_usd is not None and result.amount_usd > 0


def test_curated_google_flash_models_resolve_official_snapshot_pricing(monkeypatch):
    """Every ``google/gemini-*-flash`` model curated for the OpenRouter and Nous
    pickers must also bill through the Google official-docs snapshot on the
    direct Gemini and Vertex routes — a model pickable via the aggregators but
    ``unknown`` to Google-route accounting is a catalog/pricing drift.
    """
    from hermes_cli.models_catalog_static import OPENROUTER_MODELS, _PROVIDER_MODELS

    monkeypatch.setattr(
        "agent.usage_pricing.fetch_endpoint_model_metadata",
        lambda *_args, **_kwargs: {},
    )
    curated = {m for m, _desc in OPENROUTER_MODELS} | set(_PROVIDER_MODELS["nous"])
    flash = sorted(m for m in curated if m.startswith("google/gemini-") and m.endswith("-flash"))
    assert flash, "expected curated google/gemini-*-flash picker entries"
    usage = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000, cache_read_tokens=1_000_000)
    for model in flash:
        bare = model.split("/", 1)[1]
        gemini = estimate_usage_cost(bare, usage, provider="gemini")
        vertex = estimate_usage_cost(model, usage, provider="vertex")
        assert gemini.status == "estimated", (model, gemini.status)
        assert gemini.source == "official_docs_snapshot", model
        assert vertex.amount_usd == gemini.amount_usd, model
        # Direct-route models the picker offers must also be pickable directly.
        from hermes_cli.models import static_catalog
        gemini_catalog = static_catalog("gemini")
        if gemini_catalog:
            assert bare in gemini_catalog, model
        assert model in _PROVIDER_MODELS["vertex"], model


def test_gemini_helium_is_priced_like_hydrogen(monkeypatch):
    monkeypatch.setattr("agent.usage_pricing.fetch_endpoint_model_metadata", lambda *_args, **_kwargs: {})
    usage = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000, cache_read_tokens=1_000_000)
    hydrogen = estimate_usage_cost("gemini-4-hydrogen", usage, provider="gemini")
    for model in ("gemini-helium", "gemini-4-helium"):
        cost = estimate_usage_cost(model, usage, provider="gemini")
        vertex_cost = estimate_usage_cost(f"google/{model}", usage, provider="vertex")
        assert (cost.status, cost.source) == ("estimated", "official_docs_snapshot"), model
        assert cost.amount_usd == hydrogen.amount_usd, model
        assert vertex_cost.amount_usd == cost.amount_usd, model


def test_gemini_4_neon_is_pickable_and_priced(monkeypatch):
    from hermes_cli.models import static_catalog

    monkeypatch.setattr("agent.usage_pricing.fetch_endpoint_model_metadata", lambda *_args, **_kwargs: {})
    usage = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000, cache_read_tokens=1_000_000)
    cost = estimate_usage_cost("gemini-4-neon", usage, provider="gemini")
    vertex_cost = estimate_usage_cost("google/gemini-4-neon", usage, provider="vertex")
    gemini_catalog = static_catalog("gemini")
    if gemini_catalog:
        assert "gemini-4-neon" in gemini_catalog
    assert (cost.status, cost.source) == ("estimated", "official_docs_snapshot")
    assert vertex_cost.amount_usd == cost.amount_usd


def test_gemini_4_hydrogen_is_pickable_and_priced(monkeypatch):
    from hermes_cli.models import static_catalog

    monkeypatch.setattr("agent.usage_pricing.fetch_endpoint_model_metadata", lambda *_args, **_kwargs: {})
    usage = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000, cache_read_tokens=1_000_000)
    cost = estimate_usage_cost("gemini-4-hydrogen", usage, provider="gemini")
    gemini_catalog = static_catalog("gemini")
    if gemini_catalog:
        assert "gemini-4-hydrogen" in gemini_catalog
    assert (cost.status, cost.source) == ("estimated", "official_docs_snapshot")


def test_gemini_4_carbon_is_pickable_and_prices_like_argon(monkeypatch):
    from hermes_cli.models import static_catalog

    monkeypatch.setattr("agent.usage_pricing.fetch_endpoint_model_metadata", lambda *_args, **_kwargs: {})
    usage = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000, cache_read_tokens=1_000_000)
    carbon = estimate_usage_cost("gemini-4-carbon", usage, provider="gemini")
    argon = estimate_usage_cost("gemini-4-argon", usage, provider="gemini")
    gemini_catalog = static_catalog("gemini")
    if gemini_catalog:
        assert "gemini-4-carbon" in gemini_catalog
    assert (carbon.status, carbon.source) == ("estimated", "official_docs_snapshot")
    assert carbon.amount_usd == argon.amount_usd and carbon.amount_usd > 0






# ---------------------------------------------------------------------------
# Cost label formatting (#79220: sub-cent costs render as $0.00)
# ---------------------------------------------------------------------------


class TestFormatCostLabel:
    """Tests for magnitude-scaled cost label formatting."""

    def test_zero_renders_as_dollar_zero(self):
        assert format_cost_label(Decimal(0)) == "$0.00"

    def test_sub_cent_renders_4dp(self):
        """Costs below $0.01 render at 4 decimal places (#79220)."""
        label = format_cost_label(Decimal("0.004640"))
        assert label == "~$0.0046"
        # Must NOT be $0.00
        assert "$0.00" != label

    def test_exactly_one_cent_renders_2dp(self):
        """$0.01 renders at 2dp."""
        assert format_cost_label(Decimal("0.01")) == "~$0.01"

    def test_normal_cost_renders_2dp(self):
        assert format_cost_label(Decimal("1.23")) == "~$1.23"



    def test_below_4dp_floor_never_reads_zero(self):
        """Amounts below $0.00005 must not render as '~$0.0000' (#79220).

        4dp truncation of a positive amount would produce a zero-looking
        label — the exact dishonesty the formatter exists to fix.
        """
        label = format_cost_label(Decimal("0.00004"))
        assert label == "~$<0.0001"
        # Exact boundary: $0.00005 rounds to 0.0000 under ROUND_HALF_EVEN
        # and must also take the fallback.
        assert format_cost_label(Decimal("0.00005")) == "~$<0.0001"



# ---------------------------------------------------------------------------
# Subscription-included cost notes
# ---------------------------------------------------------------------------


class TestSubscriptionIncludedNotes:
    """Subscription-included costs should carry a note clarifying no invoice."""

    def test_included_cost_has_note(self):
        """estimate_usage_cost for subscription-included route includes a note."""
        # openai-codex is subscription_included
        usage = CanonicalUsage(
            input_tokens=1000,
            output_tokens=500,
            cache_read_tokens=0,
            cache_write_tokens=0,
            reasoning_tokens=0,
        )
        result = estimate_usage_cost(
            "gpt-5.4-mini",
            usage,
            provider="openai-codex",
        )
        assert result.status == "included"
        assert result.amount_usd == Decimal(0)
        assert len(result.notes) > 0


def test_normalize_usage_reads_kimi_top_level_cached_tokens():
    """Kimi/Moonshot's native API reports context-cache hits as a top-level
    usage.cached_tokens, not OpenAI's nested
    prompt_tokens_details.cached_tokens and not DeepSeek's
    prompt_cache_hit_tokens. Neither existing fallback matches that name, so
    direct Kimi sessions normalized to cache_read_tokens=0 — the hits were
    invisible in accounting and billed at the full input rate (#65722)."""
    usage = SimpleNamespace(
        prompt_tokens=3000,
        completion_tokens=250,
        cached_tokens=1800,
    )

    normalized = normalize_usage(usage, provider="kimi", api_mode="chat_completions")

    assert normalized.cache_read_tokens == 1800
    # prompt_tokens includes the cached prefix: 3000 - 1800 = fresh input
    assert normalized.input_tokens == 1200
    assert normalized.output_tokens == 250


def test_kimi_fallback_does_not_override_the_nested_openai_shape():
    """A provider that reports BOTH shapes must keep the nested value.

    The new branch is last in the chain, so it only fills a genuine zero.
    """
    usage = SimpleNamespace(
        prompt_tokens=1000,
        completion_tokens=100,
        prompt_tokens_details=SimpleNamespace(cached_tokens=400),
        cached_tokens=999,  # must be ignored
    )

    normalized = normalize_usage(usage, provider="kimi", api_mode="chat_completions")

    assert normalized.cache_read_tokens == 400


def test_kimi_fallback_does_not_override_deepseek_hit_tokens():
    usage = SimpleNamespace(
        prompt_tokens=2000,
        completion_tokens=100,
        prompt_cache_hit_tokens=1500,
        cached_tokens=999,  # must be ignored
    )

    normalized = normalize_usage(usage, provider="deepseek", api_mode="chat_completions")

    assert normalized.cache_read_tokens == 1500


def test_usage_without_any_cache_fields_still_normalizes():
    usage = SimpleNamespace(prompt_tokens=500, completion_tokens=50)

    normalized = normalize_usage(usage, provider="kimi", api_mode="chat_completions")

    assert normalized.cache_read_tokens == 0
    assert normalized.input_tokens == 500


def test_normalize_usage_handles_dict_openai_chat_completions():
    """Dict-shaped usage must also work in the default (OpenAI chat-completions)
    branch, not just the codex_responses branch.
    """
    payload = {
        "prompt_tokens": 500,
        "completion_tokens": 100,
        "prompt_tokens_details": {"cached_tokens": 200},
        "completion_tokens_details": {"reasoning_tokens": 30},
    }

    result = normalize_usage(payload, api_mode="chat_completions")

    assert result.output_tokens == 100
    assert result.cache_read_tokens == 200
    assert result.input_tokens == 500 - 200  # prompt_total - cache_read
    assert result.reasoning_tokens == 30


def test_normalize_usage_openai_reads_nested_cache_creation_tokens():
    usage = SimpleNamespace(
        prompt_tokens=1000,
        completion_tokens=200,
        prompt_tokens_details=SimpleNamespace(
            cached_tokens=100,
            cache_creation_input_tokens=300,
        ),
    )

    normalized = normalize_usage(usage, provider="openrouter", api_mode="chat_completions")

    assert normalized.cache_read_tokens == 100
    assert normalized.cache_write_tokens == 300
    assert normalized.input_tokens == 600


def test_normalize_usage_openai_prefers_nested_cache_write_tokens():
    usage = SimpleNamespace(
        prompt_tokens=1000,
        prompt_tokens_details=SimpleNamespace(
            cache_write_tokens=200,
            cache_creation_input_tokens=300,
        ),
        cache_creation_input_tokens=400,
        cache_write_tokens=500,
    )

    normalized = normalize_usage(usage, provider="openrouter", api_mode="chat_completions")

    assert normalized.cache_write_tokens == 200


def test_normalize_usage_mapping_anthropic_fields():
    usage = {
        "input_tokens": 80,
        "output_tokens": 20,
        "cache_read_input_tokens": 50,
        "cache_creation_input_tokens": 10,
        "output_tokens_details": {"reasoning_tokens": 7},
    }

    normalized = normalize_usage(usage, provider="anthropic", api_mode="anthropic_messages")

    assert normalized.cache_read_tokens == 50
    assert normalized.cache_write_tokens == 10
    assert normalized.reasoning_tokens == 7


def test_normalize_usage_mapping_codex_fields():
    usage = {
        "input_tokens": 100,
        "output_tokens": 20,
        "input_tokens_details": {
            "cached_tokens": 60,
            "cache_creation_tokens": 10,
        },
        "output_tokens_details": {"reasoning_tokens": 5},
    }

    normalized = normalize_usage(usage, provider="openai-codex", api_mode="codex_responses")

    assert normalized.input_tokens == 30
    assert normalized.cache_read_tokens == 60
    assert normalized.cache_write_tokens == 10
    assert normalized.reasoning_tokens == 5


def test_normalize_usage_clamps_negative_counters():
    usage = SimpleNamespace(
        prompt_tokens=100,
        completion_tokens=-5,
        prompt_tokens_details=SimpleNamespace(
            cached_tokens=-10,
            cache_write_tokens=-20,
        ),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=-3),
    )

    normalized = normalize_usage(usage, provider="openrouter", api_mode="chat_completions")

    assert normalized.input_tokens == 100
    assert normalized.output_tokens == 0
    assert normalized.cache_read_tokens == 0
    assert normalized.cache_write_tokens == 0
    assert normalized.reasoning_tokens == 0


def test_normalize_usage_clamps_inconsistent_cache_total():
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 10,
        "prompt_tokens_details": {
            "cached_tokens": 80,
            "cache_creation_input_tokens": 50,
        },
    }

    normalized = normalize_usage(usage, provider="openrouter", api_mode="chat_completions")

    assert normalized.input_tokens == 0
    assert normalized.prompt_tokens == 130


@pytest.mark.parametrize(
    ("usage", "input_tokens", "prompt_tokens"),
    [
        # Portkey: prompt_tokens is the uncached input, total_tokens is the real sum.
        ({"prompt_tokens": 60000, "completion_tokens": 100, "total_tokens": 110100,
          "cache_read_input_tokens": 50000}, 60000, 110000),
        ({"prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 10539,
          "prompt_tokens_details": {"cached_tokens": 10427}, "cache_creation_input_tokens": 100}, 7, 10534),
        # OpenAI: cached tokens are part of prompt_tokens.
        ({"prompt_tokens": 60000, "completion_tokens": 100, "total_tokens": 60100,
          "prompt_tokens_details": {"cached_tokens": 50000}}, 10000, 60000),
        # The excess is reasoning added to the total only, not cache.
        ({"prompt_tokens": 60000, "completion_tokens": 100, "total_tokens": 60600,
          "prompt_tokens_details": {"cached_tokens": 500},
          "completion_tokens_details": {"reasoning_tokens": 500}}, 59500, 60000),
        # ollama-cloud: a cumulative cache counter; the total does not vouch for it.
        ({"prompt_tokens": 1689, "completion_tokens": 10, "total_tokens": 1699,
          "prompt_tokens_details": {"cached_tokens": 106240}}, 0, 106240),
    ],
    ids=["exclusive", "exclusive-read-and-write", "openai", "reasoning-in-total", "cumulative-counter"],
)
def test_normalize_usage_adds_cache_only_when_the_total_proves_it_was_left_out(usage, input_tokens, prompt_tokens):
    normalized = normalize_usage(usage, provider="custom", api_mode="chat_completions")
    assert (normalized.input_tokens, normalized.prompt_tokens) == (input_tokens, prompt_tokens)


def test_normalize_usage_codex_responses_reads_cache_write_tokens():
    """GPT-5.6+ explicit prompt caching reports cache writes as
    input_tokens_details.cache_write_tokens (billed at 1.25x), per OpenAI's
    documented Responses API schema. Before this fix, the codex_responses
    branch only read the undocumented `cache_creation_tokens` name and always
    normalized cache writes to 0."""
    usage = SimpleNamespace(
        input_tokens=2006,
        output_tokens=400,
        input_tokens_details=SimpleNamespace(cached_tokens=1920, cache_write_tokens=50),
    )

    normalized = normalize_usage(usage, provider="openai", api_mode="codex_responses")

    assert normalized.cache_read_tokens == 1920
    assert normalized.cache_write_tokens == 50
    assert normalized.input_tokens == 2006 - 1920 - 50


def test_normalize_usage_codex_responses_falls_back_to_cache_creation_tokens():
    """If cache_write_tokens is absent, fall back to the legacy
    cache_creation_tokens name rather than reporting 0."""
    usage = SimpleNamespace(
        input_tokens=1000,
        output_tokens=100,
        input_tokens_details=SimpleNamespace(cached_tokens=200, cache_creation_tokens=80),
    )

    normalized = normalize_usage(usage, provider="openai", api_mode="codex_responses")

    assert normalized.cache_write_tokens == 80


# ── Context-tiered pricing (Gemini Pro >200k prompts, #93469) ─────────────


def test_gemini_31_pro_below_tier_threshold_uses_base_rates():
    """Prompts at or below 200k tokens bill at the base rates — the tier
    fields must not change any below-threshold estimate."""
    result = estimate_usage_cost(
        "gemini-3.1-pro",
        CanonicalUsage(input_tokens=100_000, output_tokens=10_000),
        provider="google",
    )
    # 100k * $2/M + 10k * $12/M
    assert result.amount_usd == Decimal("0.32")

    at_threshold = estimate_usage_cost(
        "gemini-3.1-pro",
        CanonicalUsage(input_tokens=200_000, output_tokens=10_000),
        provider="google",
    )
    # Exactly 200k is still the lower tier (Google bills "> 200k" higher).
    # 200k * $2/M + 10k * $12/M
    assert at_threshold.amount_usd == Decimal("0.52")


def test_gemini_31_pro_above_tier_threshold_uses_tiered_rates_whole_request():
    """Once the prompt exceeds 200k tokens the >200k rates ($4 input /
    $18 output per million) apply to the ENTIRE request, not just the
    marginal tokens — matching Google's billing semantics (#93469).

    Before the fix this request priced at 250k*$2/M + 10k*$12/M = $0.62,
    under-counting input 2x and output 1.5x."""
    result = estimate_usage_cost(
        "gemini-3.1-pro",
        CanonicalUsage(input_tokens=250_000, output_tokens=10_000),
        provider="google",
    )
    # 250k * $4/M + 10k * $18/M
    assert result.amount_usd == Decimal("1.18")
    assert result.status == "estimated"


def test_gemini_31_pro_cache_read_tokens_count_toward_tier_and_tier_rate():
    """prompt_tokens (input + cache read + cache write) drives tier selection,
    and cache reads above the threshold bill at the $0.40/M tier rate."""
    result = estimate_usage_cost(
        "gemini-3.1-pro",
        CanonicalUsage(input_tokens=150_000, cache_read_tokens=100_000),
        provider="google",
    )
    # prompt = 250k > 200k → 150k * $4/M + 100k * $0.40/M
    assert result.amount_usd == Decimal("0.64")


def test_gemini_31_pro_preview_alias_shares_tiered_pricing():
    """The provider-emitted preview id aliases the canonical row, so it must
    pick up the tier fields too."""
    result = estimate_usage_cost(
        "gemini-3.1-pro-preview",
        CanonicalUsage(input_tokens=250_000, output_tokens=10_000),
        provider="google",
    )
    assert result.amount_usd == Decimal("1.18")


def test_gemini_25_pro_tiered_rates_with_cache_read_fallback():
    """gemini-2.5-pro tiers at the same 200k threshold ($2.50 input / $15
    output above). Its snapshot has no tiered cache-read rate, so cache reads
    fall back to the base $0.125/M even above the threshold."""
    result = estimate_usage_cost(
        "gemini-2.5-pro",
        CanonicalUsage(input_tokens=250_000, output_tokens=10_000),
        provider="google",
    )
    # 250k * $2.50/M + 10k * $15/M
    assert result.amount_usd == Decimal("0.775")

    with_cache = estimate_usage_cost(
        "gemini-2.5-pro",
        CanonicalUsage(input_tokens=150_000, cache_read_tokens=100_000),
        provider="google",
    )
    # prompt = 250k > 200k → 150k * $2.50/M + 100k * $0.125/M (base fallback)
    assert with_cache.amount_usd == Decimal("0.3875")


def test_flat_entries_unaffected_by_tier_machinery():
    """Entries without tier fields keep pricing every token at the flat rate
    no matter how large the prompt is."""
    entry = get_pricing_entry("gemini-3.1-flash-lite", provider="google")
    assert entry is not None
    assert entry.tier_threshold_tokens is None

    result = estimate_usage_cost(
        "gemini-3.1-flash-lite",
        CanonicalUsage(input_tokens=250_000, output_tokens=10_000),
        provider="google",
    )
    # 250k * $0.25/M + 10k * $1.50/M
    assert result.amount_usd == Decimal("0.0775")


def _anthropic_usage(speed=None):
    """Canonical usage from an Anthropic-shaped usage payload; ``speed`` rides ``raw_usage``."""
    payload = {"input_tokens": 100_000, "output_tokens": 10_000, "cache_read_input_tokens": 200_000, "cache_creation_input_tokens": 50_000}
    if speed:
        payload["speed"] = speed
    return normalize_usage(payload, provider="anthropic", api_mode="anthropic_messages")


def test_anthropic_fast_mode_responses_price_from_the_fast_rate_row():
    from agent.model_metadata import _ANTHROPIC_FAST_MODE_MODELS
    from agent.usage_pricing import _ANTHROPIC_FAST_MODE_PRICING

    # Every model the fast-mode gate sends ``speed`` to has a fast rate and a standard rate.
    assert set(_ANTHROPIC_FAST_MODE_PRICING) == set(_ANTHROPIC_FAST_MODE_MODELS)
    for model in _ANTHROPIC_FAST_MODE_MODELS:
        standard_entry = get_pricing_entry(model, provider="anthropic")
        assert standard_entry is not None
        fast = estimate_usage_cost(model, _anthropic_usage("fast"), provider="anthropic")
        standard = estimate_usage_cost(model, _anthropic_usage(), provider="anthropic")
        assert fast.pricing_version == _ANTHROPIC_FAST_MODE_PRICING[model].pricing_version
        assert standard.pricing_version == standard_entry.pricing_version
        assert fast.amount_usd > standard.amount_usd
        # A response the API reports as standard speed is billed like one without the field.
        assert estimate_usage_cost(model, _anthropic_usage("standard"), provider="anthropic").amount_usd == standard.amount_usd
    # Vendor-prefixed, dotted ids price from the same fast row.
    assert estimate_usage_cost("anthropic/claude-opus-5.5", _anthropic_usage("fast"), provider="anthropic").amount_usd == (
        estimate_usage_cost("claude-opus-5-5", _anthropic_usage("fast"), provider="anthropic").amount_usd
    )


def test_anthropic_fast_response_without_a_fast_rate_is_unknown():
    result = estimate_usage_cost("claude-sonnet-4-6", _anthropic_usage("fast"), provider="anthropic")
    assert result.amount_usd is None
    assert result.status == "unknown"
