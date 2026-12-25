"""A provider's published retirement day reaches the pickers and the /model confirmation."""

import json
from datetime import date, timedelta

import pytest

import hermes_cli.catalog_retirement as cr
import hermes_cli.inventory as inv
import hermes_cli.models_pricing as mp
from hermes_cli import models

_PRICE = {"prompt": "0.000001", "completion": "0.000002"}
_CATALOG = {"data": [
    {"id": "a/leaving", "pricing": _PRICE, "expiration_date": "2099-01-08"},
    {"id": "a/uncurated", "pricing": _PRICE, "expiration_date": "2099-02-09"},
    {"id": "a/staying", "pricing": _PRICE, "expiration_date": None},
    {"id": "a/garbled", "pricing": _PRICE, "expiration_date": "2099-02-30"},
]}


class _Response:
    headers: dict = {}

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False

    def read(self):
        return json.dumps(_CATALOG).encode()


@pytest.fixture
def catalog(monkeypatch):
    requests = []
    monkeypatch.setattr(cr, "_days_by_endpoint", {})
    monkeypatch.setattr(mp, "_pricing_cache", {})
    monkeypatch.setattr(mp, "_seed_reasoning_caps", lambda *_a, **_k: None)
    monkeypatch.setattr(models, "_urlopen_model_catalog_request",
                        lambda req, **_k: requests.append(req.full_url) or _Response())
    return requests


def test_picker_row_carries_every_valid_day_the_catalog_publishes(catalog, monkeypatch):
    monkeypatch.setattr(mp, "_resolve_openrouter_api_key", lambda: "")
    rows = [{"slug": "openrouter", "models": ["a/leaving", "a/staying", "a/garbled"]}]
    inv._apply_pricing(rows)
    # The uncurated id too: it may be the session's current model.
    assert rows[0]["retiring"] == {"a/leaving": "2099-01-08", "a/uncurated": "2099-02-09"}
    assert "a/leaving" in rows[0]["pricing"]  # still offered


def test_nous_row_waiting_for_its_plan_still_has_the_days(monkeypatch):
    monkeypatch.setattr(mp, "get_pricing_for_provider",
                        lambda *_a, **_k: {"a/leaving": {**_PRICE, "expiration_date": "2099-01-08"}})
    monkeypatch.setattr(models, "get_cached_nous_free_tier", lambda: None)
    rows = [{"slug": "nous", "models": ["a/leaving"]}]
    inv._apply_pricing(rows, cached_only=True, allow_nous_plan=False)
    assert rows[0]["free_tier_pending"] is True
    assert rows[0]["retiring"] == {"a/leaving": "2099-01-08"}


def test_validating_a_typed_model_is_the_only_request_its_day_needs(catalog):
    models.probe_api_models("", "https://catalog.example/v1")
    assert cr.known_retirement_day("a/leaving", "https://catalog.example/v1/") == "2099-01-08"
    assert cr.known_retirement_day("a/staying", "https://catalog.example/v1") is None
    assert cr.known_retirement_day("a/leaving", "https://other.example/v1") is None
    assert catalog == ["https://catalog.example/v1/models"]


@pytest.mark.parametrize("offset, word", [(-1, "Retired"), (0, "Retires"), (1, "Retires")])
def test_line_turns_past_only_after_the_users_own_day(offset, word):
    day = date.today() + timedelta(days=offset)
    line = cr.retirement_line(day.isoformat(), "en")
    assert line.startswith(word) and line.endswith(f" {day.day}, {day.year}")


@pytest.mark.parametrize("bad", [None, "", "soon", "2027-1-8", "2027-02-30", "2027-01-08T00:00:00Z", 20270108])
def test_anything_but_an_iso_day_stays_silent(bad):
    assert cr.retirement_line(bad, "en") == ""
