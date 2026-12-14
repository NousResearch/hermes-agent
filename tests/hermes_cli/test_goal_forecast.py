"""Forecasting a tracked goal from dated observations (``hermes goals target/observe``).

Contracts: a slower latest interval pushes the projected range out and names the drift; one
observation, a stalled or reversing pace, or no target yields an insufficient-trend verdict with no
date; the user's own observations are the only input (no account data).
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st


@pytest.fixture
def portfolio(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli.goals import manager
    from hermes_cli.goals import portfolio as module

    manager._DB_CACHE.clear()
    yield module
    manager._DB_CACHE.clear()


START = date(2026, 1, 1)


def test_a_slower_saving_rate_pushes_the_projection_out(portfolio):
    steady = portfolio.track("Emergency fund")
    slowed = portfolio.track("Emergency fund (slower month)")
    for goal in (steady, slowed):
        portfolio.set_target(goal.id, 10_000, unit="USD")
        portfolio.observe(goal.id, 1_000, on=START)
        portfolio.observe(goal.id, 2_000, on=START + timedelta(days=30))
    portfolio.observe(steady.id, 3_000, on=START + timedelta(days=60))
    portfolio.observe(slowed.id, 2_300, on=START + timedelta(days=60))

    fast, slow = portfolio.forecast(steady.id), portfolio.forecast(slowed.id)

    assert (fast.status, slow.status) == ("projected", "projected")
    assert fast.earliest == fast.latest == START + timedelta(days=60 + 210)
    assert slow.latest > fast.latest and slow.earliest > fast.earliest
    assert slow.drift < 0 and "slower" in slow.drift_text and fast.drift_text == ""
    assert any("straight-line" in line for line in slow.assumptions)
    assert portfolio.measurement(slowed.id).unit == "USD"


def test_one_observation_or_a_nonpositive_pace_shows_insufficient_trend(portfolio):
    goal = portfolio.track("Run a 5k")
    assert portfolio.forecast(goal.id).status == "no-target"

    portfolio.set_target(goal.id, 25, unit="min")  # lower is better: a decreasing target
    portfolio.observe(goal.id, 31, on=START)
    one = portfolio.forecast(goal.id)
    assert (one.status, one.earliest, one.latest) == ("insufficient", None, None)
    assert "two dated observations" in one.reason

    portfolio.observe(goal.id, 32, on=START + timedelta(days=14))  # moving away from 25
    away = portfolio.forecast(goal.id)
    assert (away.status, away.earliest, away.latest) == ("insufficient", None, None)
    assert "not moving toward" in away.reason

    portfolio.observe(goal.id, 29, on=START + timedelta(days=14))  # same day replaces the reading
    assert portfolio.forecast(goal.id).status == "projected"
    assert len(portfolio.measurement(goal.id).observations) == 2

    with pytest.raises(portfolio.PortfolioError):
        portfolio.observe(goal.id, 28, on=date.today() + timedelta(days=1))
    with pytest.raises(portfolio.PortfolioError):
        portfolio.observe(goal.id, float("nan"), on=START)


@given(
    gains=st.lists(st.integers(min_value=1, max_value=500), min_size=2, max_size=6),
    cut=st.integers(min_value=1, max_value=499),
)
def test_shrinking_the_latest_gain_never_brings_the_date_closer(gains, cut):
    from hermes_cli.goals.forecast import Observation, project

    def series(last_gain: int) -> list[Observation]:
        values, total = [], 0
        for i, gain in enumerate([*gains[:-1], last_gain]):
            total += gain
            values.append(Observation(START + timedelta(days=7 * (i + 1)), float(total)))
        return [Observation(START, 0.0), *values]

    target = float(sum(gains) * 10)
    before = project(series(gains[-1]), target)
    after = project(series(max(1, gains[-1] - cut)), target)
    assert before.status == after.status == "projected"
    assert after.latest >= before.latest and after.earliest >= before.earliest
