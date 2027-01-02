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


def test_curated_openrouter_pick_knows_its_day_even_in_a_process_that_downloads_nothing(catalog, monkeypatch):
    monkeypatch.setattr("hermes_cli.model_catalog.get_curated_openrouter_models",
                        lambda: [("a/leaving", ""), ("a/staying", "")])
    base = "https://openrouter.ai/api/v1"
    models.fetch_openrouter_models(force_refresh=True)
    assert cr.known_retirement_day("a/leaving", base) == "2099-01-08"

    cr._days_by_endpoint.clear()  # the next process: its model list comes from the disk snapshot
    catalog.clear()
    assert [mid for mid, _ in models.fetch_openrouter_models()] == ["a/leaving", "a/staying"]
    assert cr.known_retirement_day("a/leaving", base) == "2099-01-08"
    # The classic CLI builds its rows without pricing, so without ``retiring``.
    tagged = cr.tag_retiring_rows({"slug": "openrouter"}, ["a/leaving", "a/staying"], ["L", "S"])
    assert tagged == ["L  · Retires Jan 8, 2099", "S"]
    assert catalog == []


def test_unpriced_nous_row_reads_the_profiles_own_endpoint(catalog, monkeypatch):
    cr.note_catalog("https://inference-api.nousresearch.com/v1", _CATALOG["data"])
    row = {"slug": "nous"}
    assert cr.tag_retiring_rows(row, ["a/leaving"], ["L"]) == ["L  · Retires Jan 8, 2099"]
    monkeypatch.setattr(mp, "get_cached_nous_inference_base_url", lambda: "https://staging.example")
    assert cr.tag_retiring_rows(row, ["a/leaving"], ["L"]) == ["L"]


def test_a_row_without_pricing_still_carries_its_endpoints_days(catalog):
    """A named custom endpoint has no pricing source: Desktop's button and menu read ``retiring`` all the same."""
    models.probe_api_models("", "https://catalog.example/v1")
    cr._days_by_endpoint.clear()  # the gateway restarted since
    rows = [{"slug": "my-proxy", "models": ["a/leaving"], "api_url": "https://catalog.example/v1"},
            {"slug": "other", "models": ["a/leaving"], "api_url": "https://other.example/v1"}]
    inv._apply_pricing(rows, cached_only=True)
    assert rows[0]["retiring"]["a/leaving"] == "2099-01-08"
    assert "retiring" not in rows[1]


def test_a_withdrawn_day_is_forgotten_on_disk_too(catalog):
    url = "https://openrouter.ai/api/v1/models"
    cr.note_catalog(url, _CATALOG["data"])
    cr.note_catalog(url, [{"id": "a/leaving", "expiration_date": None}])
    cr._days_by_endpoint.clear()
    assert cr.known_retirement_day("a/leaving", url) is None


@pytest.mark.parametrize("picked, day", [
    ("a/leaving:nitro", "2099-01-08"), ("a/leaving@preset/work", "2099-01-08"),
    ("a/leaving:floor@preset/work", "2099-01-08"), ("a/leaving:free", None)])
def test_openrouter_routing_picks_share_the_base_models_day(catalog, picked, day):
    for base in ("https://openrouter.ai/api/v1", "https://other.example/v1"):
        cr.note_catalog(base, _CATALOG["data"])
    assert cr.known_retirement_day(picked, "https://openrouter.ai/api/v1") == day
    assert cr.known_retirement_day(picked, "https://other.example/v1") is None


@pytest.mark.parametrize("offset, word", [(-1, "Retired"), (0, "Retires"), (1, "Retires")])
def test_line_turns_past_only_after_the_users_own_day(offset, word):
    day = date.today() + timedelta(days=offset)
    line = cr.retirement_line(day.isoformat(), "en")
    assert line.startswith(word) and line.endswith(f" {day.day}, {day.year}")


@pytest.mark.parametrize("bad", [None, "", "soon", "2027-1-8", "2027-02-30", "2027-01-08T00:00:00Z", 20270108])
def test_anything_but_an_iso_day_stays_silent(bad):
    assert cr.retirement_line(bad, "en") == ""
