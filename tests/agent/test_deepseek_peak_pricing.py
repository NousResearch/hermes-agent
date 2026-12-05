"""011 — DeepSeek peak/off-peak billing, verified against the LIVE price page.

Source of truth (fetched 2026-10-19 from
``api-docs.deepseek.com/quick_start/pricing``, page published 2026-10-17):

    model            cache-hit in    cache-miss in    output
    deepseek-flash   $0.003 offpeak  $0.15            $0.60
                     $0.006 peak     $0.30            $1.20
    deepseek-v4-pro  $0.022 offpeak  $0.66            $1.98
                     $0.044 peak     $1.32            $3.96

    Peak = 01:00-04:00 and 06:00-10:00 UTC, MONDAY TO FRIDAY only.
    Everything else — including weekends and Chinese public holidays — is off-peak.

The 0.22.x restructure dropped the peak multiplier, so every estimate quoted the
off-peak baseline even inside a peak window: cost-conscious routing saw half the
true price for 7 hours of the working day. Ported back here, and the window
predicate is now pinned in BOTH directions — a weekday-in-window case and a
weekend-in-window case — because the original defect was precisely "the
multiplier ignored the weekday" (it applied all 7 days and over-reported
weekend spend by 2x).

Known limitation, recorded rather than modelled: DeepSeek also bills Chinese
public holidays at off-peak. There is no holiday calendar in-tree, so those days
still over-report by 2x.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

import agent.usage_pricing as up
from agent.usage_pricing import (
    CanonicalUsage,
    _DEEPSEEK_PEAK_NOTE,
    _in_deepseek_peak_window,
    estimate_usage_cost,
)

# Monday 2026-10-19 02:00 UTC (in window), Monday 05:00 UTC (between windows),
# Saturday 2026-10-17 02:00 UTC (same clock hour, weekend).
MON_PEAK = datetime(2026, 10, 19, 2, 0, tzinfo=UTC)
MON_OFFPEAK = datetime(2026, 10, 19, 5, 0, tzinfo=UTC)
SAT_PEAK_HOUR = datetime(2026, 10, 17, 2, 0, tzinfo=UTC)


# ---------------------------------------------------------------------------
# Window predicate
# ---------------------------------------------------------------------------

def test_window_open_on_weekday_inside_hours():
    assert _in_deepseek_peak_window(MON_PEAK) is True


def test_window_closed_on_weekday_outside_hours():
    assert _in_deepseek_peak_window(MON_OFFPEAK) is False


def test_window_closed_all_weekend_even_inside_hours():
    """The original defect: the multiplier ignored the weekday."""
    assert _in_deepseek_peak_window(SAT_PEAK_HOUR) is False


@pytest.mark.parametrize("hour,expected", [
    (0, False),   # 00:00 before the first window
    (1, True),    # 01:00 open
    (3, True),    # 03:59 inside
    (4, False),   # 04:00 exclusive end
    (5, False),   # between windows
    (6, True),    # 06:00 open
    (9, True),    # 09:59 inside
    (10, False),  # 10:00 exclusive end
    (23, False),
])
def test_window_boundaries(hour, expected):
    dt = datetime(2026, 10, 19, hour, 30, tzinfo=UTC)  # a Monday
    assert _in_deepseek_peak_window(dt) is expected


# ---------------------------------------------------------------------------
# Price application — off-peak table baseline, doubled inside a peak window
# ---------------------------------------------------------------------------

def _entry():
    return up.PricingEntry(
        input_cost_per_million=Decimal("0.15"),
        output_cost_per_million=Decimal("0.60"),
        cache_read_cost_per_million=Decimal("0.003"),
        source="official_docs_snapshot",
        source_url="https://api-docs.deepseek.com/quick_start/pricing",
        pricing_version="deepseek-pricing-2026-10-17",
    )


_USAGE = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000, cache_read_tokens=1_000_000)


def _estimate(monkeypatch, peak: bool):
    monkeypatch.setattr(up, "get_pricing_entry", lambda *a, **k: _entry())
    monkeypatch.setattr(up, "_in_deepseek_peak_window", lambda *a, **k: peak)
    return estimate_usage_cost("deepseek-flash", _USAGE, provider="deepseek")


def test_offpeak_estimate_uses_table_rates(monkeypatch):
    result = _estimate(monkeypatch, peak=False)
    # 0.15 + 0.60 + 0.003 per 1M tokens, no multiplier.
    assert result.amount_usd == Decimal("0.753")
    assert _DEEPSEEK_PEAK_NOTE not in result.notes


def test_peak_estimate_is_exactly_double(monkeypatch):
    result = _estimate(monkeypatch, peak=True)
    assert result.amount_usd == Decimal("1.506")
    assert _DEEPSEEK_PEAK_NOTE in result.notes


def test_peak_multiplier_is_deepseek_only(monkeypatch):
    """A non-deepseek route must never take the multiplier, even in a peak window."""
    monkeypatch.setattr(up, "get_pricing_entry", lambda *a, **k: _entry())
    monkeypatch.setattr(up, "_in_deepseek_peak_window", lambda *a, **k: True)

    result = estimate_usage_cost("gpt-4.1", _USAGE, provider="openai")

    assert result.amount_usd == Decimal("0.753")
    assert _DEEPSEEK_PEAK_NOTE not in result.notes


def test_live_table_values_are_the_offpeak_baseline():
    """The committed table rows must equal the live off-peak price card.

    If DeepSeek re-prices, this fails and forces a fresh fetch rather than a
    silent stale estimate.
    """
    entry = up._OFFICIAL_DOCS_PRICING[("deepseek", "deepseek-flash")]
    assert entry.input_cost_per_million == Decimal("0.15")
    assert entry.output_cost_per_million == Decimal("0.60")
    assert entry.cache_read_cost_per_million == Decimal("0.003")

    pro = up._OFFICIAL_DOCS_PRICING[("deepseek", "deepseek-v4-pro")]
    assert pro.input_cost_per_million == Decimal("0.66")
    assert pro.output_cost_per_million == Decimal("1.98")
    assert pro.cache_read_cost_per_million == Decimal("0.022")
