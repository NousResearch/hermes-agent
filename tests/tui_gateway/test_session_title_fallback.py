"""``_title_lookup``: exact-first title lookup with an id-direct normalized fallback.

SQLite's ``WHERE s.title = ?`` is case-sensitive, so ``session.list {title}`` and
``/resume <title>`` used to 4007 against a stored title that differed only in case
or spacing (``Navigate To Semester 5`` vs stored ``Navigate to Semester 5``).

Pinned here against a REAL SQLite store (no stub, so a drift in the query shape
cannot hide behind a fake):

* exact match wins before the fallback ever runs (title stays identity);
* a normalized case/whitespace variant resolves to the FULL row;
* a busy profile with a 261-row lineage family still resolves - the fallback
  compares every candidate id, never a windowed page;
* two rows differing only in case are ambiguous -> ``None``, never the newest;
* the canonical Bot Chat title never falls back (its identity is the exact name);
* no match, or an empty/whitespace title, returns ``None``;
* a fallback failure degrades to exact-only behaviour instead of propagating.
"""

from __future__ import annotations

import pytest

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from tui_gateway.methods_session import _title_lookup


@pytest.fixture()
def store(tmp_path):
    db = open_persistence(profile_scope(home=tmp_path))
    yield db
    db.close()


def _seed(store, sid, title):
    return seed_session(store, sid, "cli", title=title)


def test_exact_match_wins_without_fallback(store, monkeypatch):
    _seed(store, "s1", "Navigate to Semester 5")
    calls = []
    monkeypatch.setattr(type(store.sessions), "ids_by_normalized_title",
                        lambda self, norm: calls.append(norm) or ())
    row = _title_lookup(store, "Navigate to Semester 5")
    assert row["id"] == "s1"
    assert calls == [], "exact hit must not run the fallback scan"


def test_case_variant_resolves_to_full_row(store):
    _seed(store, "s1", "Navigate to Semester 5")
    row = _title_lookup(store, "Navigate To Semester 5")
    assert row is not None
    assert row["id"] == "s1"
    assert row["title"] == "Navigate to Semester 5"


def test_whitespace_variant_resolves(store):
    _seed(store, "s1", "Navigate to  Semester 5")
    row = _title_lookup(store, "Navigate  to Semester 5")
    assert row is not None
    assert row["id"] == "s1"


def test_busy_profile_beyond_the_old_200_row_window_still_resolves(store):
    # The 261-row family get_next_title_in_lineage mints. A 200-row page would
    # hide the base row; the id-direct fallback compares every candidate.
    _seed(store, "base", "Weekly report")
    for n in range(2, 262):
        _seed(store, f"w{n}", f"Weekly report #{n}")
    row = _title_lookup(store, "Weekly Report")
    assert row is not None
    assert row["id"] == "base"


def test_ambiguous_case_variants_refuse_instead_of_picking_the_newest(store):
    # BINARY collation lets both persist; picking by last_active would load the
    # wrong session silently. Each one alone resolves; together they refuse.
    _seed(store, "dup-a", "Quarterly Report")
    assert _title_lookup(store, "QUARTERLY REPORT")["id"] == "dup-a"
    _seed(store, "dup-b", "quarterly report")
    assert _title_lookup(store, "QUARTERLY REPORT") is None


def test_bot_chat_identity_never_falls_back(store):
    _seed(store, "impostor", "bot chat")
    assert _title_lookup(store, "Bot Chat") is None


def test_missing_title_returns_none(store):
    _seed(store, "s1", "some other session")
    assert _title_lookup(store, "Does Not Exist") is None


def test_empty_title_returns_none_without_scan(store, monkeypatch):
    _seed(store, "s1", "Navigate to Semester 5")
    calls = []
    monkeypatch.setattr(type(store.sessions), "ids_by_normalized_title",
                        lambda self, norm: calls.append(norm) or ())
    assert _title_lookup(store, "   ") is None
    assert calls == [], "empty normalized title must skip the fallback"


def test_fallback_failure_degrades_to_exact_only(store, monkeypatch):
    _seed(store, "s1", "Navigate to Semester 5")

    def boom(self, norm):
        raise RuntimeError("store unavailable")

    monkeypatch.setattr(type(store.sessions), "ids_by_normalized_title", boom)
    assert _title_lookup(store, "Navigate To Semester 5") is None
    assert _title_lookup(store, "Navigate to Semester 5")["id"] == "s1"
