"""``hermes sessions cost`` over a real store: hit %, savings, unpriced, part-priced and compressed sessions."""

from argparse import Namespace

import pytest

from hermes_cli import sessions_cmd
from hermes_cli.session_cost import cache_hit_ratio_from_config, session_cost_breakdown
from persistence.conversation.sessions import NewSession
from persistence.conversation.usage import BillingRoute, TokenCounts, UsageDelta
from persistence_assembly import open_persistence, profile_scope


def _call(store, session_id, model, cost, *, tokens):
    store.usage.queue_usage(session_id, UsageDelta(
        tokens=TokenCounts(**tokens), api_call_count=1, estimated_cost_usd=cost,
        cost_status="unknown" if cost is None else "estimated", route=BillingRoute(model, "openrouter"), source="cli"))


_CACHED = {"input_tokens": 100_000, "cache_read_tokens": 800_000, "cache_write_tokens": 100_000}
_COLD = {"input_tokens": 50_000, "output_tokens": 1_000}


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        _call(store, "priced", "model-a", 1.0, tokens=_CACHED)
        _call(store, "unpriced", "model-b", None, tokens=_COLD)
        assert store.usage.flush_usage()
        yield store


def _cost(store, capsys):
    sessions_cmd._cmd_cost(Namespace(session=None, limit=20, source=None), persistence=store)
    return {line.split()[0]: line.split() for line in capsys.readouterr().out.splitlines()
            if line.startswith(("priced", "unpriced", "root", "tip"))}


def test_counterfactual_reprices_cache_reads_at_the_cold_rate(store, capsys):
    rows = _cost(store, capsys)
    # 80% hit; all cost is input-side; savings = 1.0 * 0.8 * (1/0.1 - 1) = 7.20
    assert rows["priced"][1:2] == ["80.0%"]
    assert rows["priced"][6:9] == ["$1.00", "$8.20", "$7.20"]


def test_unpriced_session_is_not_reported_as_free(store, capsys):
    assert store.sessions.get("unpriced").estimated_cost_usd == 0  # what the store holds
    assert _cost(store, capsys)["unpriced"][6:9] == ["n/a", "n/a", "n/a"]
    b = session_cost_breakdown({"cache_read_tokens": 10, "estimated_cost_usd": 0.0, "cost_status": "included"})
    assert (b["estimated_cost"], b["savings"]) == (0.0, 0.0)  # a subscription zero stays a real zero
    assert cache_hit_ratio_from_config({"cost": {"cache_hit_ratio": 5}}) == 0.10


@pytest.mark.parametrize("session_id, model, cost", [("priced", "model-b", None), ("unpriced", "model-a", 1.0)])
def test_a_partial_estimate_is_never_shown_as_the_full_price(store, capsys, session_id, model, cost):
    """A model switch leaves one priced and one unpriced call in a session, in either order."""
    _call(store, session_id, model, cost, tokens=_COLD)
    assert store.usage.flush_usage()
    assert store.sessions.get(session_id).estimated_cost_usd == pytest.approx(1.0)
    assert _cost(store, capsys)[session_id][6:9] == ["n/a", "n/a", "n/a"]
    sessions_cmd._cmd_cost(Namespace(session=session_id, limit=20, source=None), persistence=store)
    detail = capsys.readouterr().out.splitlines()
    assert next(line.split()[-1] for line in detail if line.strip().startswith("Estimated cost:")) == "n/a"


def test_a_compressed_chain_shows_the_listed_ids_own_usage(store, capsys):
    store.sessions.create(NewSession("root", "cli"))
    _call(store, "root", "model-a", 5.0, tokens=_CACHED)
    assert store.usage.flush_usage()
    store.sessions.end("root", "compression")
    store.sessions.create(NewSession("tip", "cli", parent_session_id="root"))
    _call(store, "tip", "model-a", 0.5, tokens=_COLD)
    assert store.usage.flush_usage()
    rows = _cost(store, capsys)
    assert "root" not in rows
    assert (rows["tip"][2], rows["tip"][6]) == ("50,000", "$0.50")
