"""``goals.rank.read`` / ``goals.rank.move``: rank tracked goals among their siblings from a view.

Contract: a move carries the sibling order the caller loaded; a stale order writes nothing and the
refusal carries the fresh group, so a title edited meanwhile in another process survives the reload.
"""

from __future__ import annotations

import importlib
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture()
def server(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    with patch.dict("sys.modules", {"hermes_cli.env_loader": MagicMock(), "hermes_cli.banner": MagicMock()}):
        mod = importlib.import_module("tui_gateway.server")
    monkeypatch.setattr(mod, "_hermes_home", home)
    yield mod


def _call(server, name, **params):
    return server._methods[name](3, params)


def test_a_low_activity_goal_moves_to_first_and_a_stale_view_is_refused_with_fresh_titles(server):
    from hermes_cli.goals import portfolio

    ship, docs, taxes = (portfolio.track(t) for t in ("Ship v2", "Write docs", "File taxes"))
    loaded = [g["id"] for g in _call(server, "goals.rank.read", goal_id=taxes.id)["result"]["goals"]]
    assert loaded == [ship.id, docs.id, taxes.id]

    moved = _call(server, "goals.rank.move", goal_id=taxes.id, position=0, expect_order=loaded)["result"]
    assert [g["title"] for g in moved["goals"]] == ["File taxes", "Ship v2", "Write docs"]
    assert moved["parent_id"] is None

    # Another process renames a goal and reorders; a move from the old view is refused unwritten.
    portfolio.edit(docs.id, title="Write the v2 docs")
    portfolio.reorder(ship.id, "first")
    refused = _call(server, "goals.rank.move", goal_id=docs.id, position=0,
                    expect_order=[g["id"] for g in moved["goals"]])
    assert refused["error"]["code"] == 4090
    fresh = refused["error"]["data"]["goals"]
    assert [g["title"] for g in fresh] == ["Ship v2", "File taxes", "Write the v2 docs"]
    assert [g.id for g in portfolio.siblings(docs.id)[1]] == [ship.id, taxes.id, docs.id]


def test_milestones_rank_within_their_own_goal(server):
    from hermes_cli.goals import portfolio

    parent = portfolio.track("Lisbon in May")
    flights, hotel = portfolio.track("Flights", parent_id=parent.id), portfolio.track("Hotel", parent_id=parent.id)
    portfolio.track("Unrelated top-level goal")

    view = _call(server, "goals.rank.read", goal_id=hotel.id)["result"]
    assert (view["parent_id"], view["parent_title"]) == (parent.id, "Lisbon in May")
    assert [g["id"] for g in view["goals"]] == [flights.id, hotel.id]
    missing = _call(server, "goals.rank.read", goal_id="nope")
    assert missing["error"]["code"] == 4004
