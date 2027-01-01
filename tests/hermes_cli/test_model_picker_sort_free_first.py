"""model_catalog.sort_free_first: deterministic picker ordering (free first, then alphabetical)."""

from unittest.mock import patch

from hermes_cli.models import _chat_catalog_rows
from hermes_cli.model_switch_providers import _finalize_picker_rows


class _Catalog(list):
    """Stand-in for the chat-catalog list subclass (keeps the type on sort)."""


def test_chat_catalog_rows_default_keeps_upstream_order():
    rows = _Catalog(["zeta-model", "alpha:free", "mid-model"])
    with patch("hermes_cli.models._picker_free_first_sort", return_value=False):
        assert _chat_catalog_rows(rows) == ["zeta-model", "alpha:free", "mid-model"]


def test_chat_catalog_rows_free_first_then_alphabetical():
    rows = _Catalog(["zeta-model", "alpha:free", "Beta-model", "kilo-auto/free", "aaa-paid"])
    with patch("hermes_cli.models._picker_free_first_sort", return_value=True):
        assert _chat_catalog_rows(rows) == [
            "alpha:free", "kilo-auto/free", "aaa-paid", "Beta-model", "zeta-model",
        ]


def _rows():
    return [
        {"name": "Zeta", "slug": "zeta", "is_current": True, "total_models": 1,
         "models": ["zeta-big", "zeta-a:free", "zeta-alpha"]},
        {"name": "alpha", "slug": "alpha", "is_current": False, "total_models": 2,
         "models": ["b-model", "A-model"]},
    ]


def test_finalize_picker_rows_default_keeps_current_first_then_count():
    rows = _finalize_picker_rows(_rows(), None, "")
    assert [r["slug"] for r in rows] == ["zeta", "alpha"]
    assert rows[0]["models"] == ["zeta-big", "zeta-a:free", "zeta-alpha"]


def test_finalize_picker_rows_sorts_providers_and_models_when_enabled():
    with patch("hermes_cli.models._picker_free_first_sort", return_value=True):
        rows = _finalize_picker_rows(_rows(), None, "")
    assert [r["slug"] for r in rows] == ["alpha", "zeta"]
    assert rows[0]["models"] == ["A-model", "b-model"]
    assert rows[1]["models"] == ["zeta-a:free", "zeta-alpha", "zeta-big"]
