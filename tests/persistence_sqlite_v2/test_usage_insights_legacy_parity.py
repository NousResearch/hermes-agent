"""Usage and insights: the pins of each ledger line this group fixed.

The wrong-content causes (C3, C5, C6) are asserted against legacy's answer on the data shape each needs. Each shape is
written through the legacy provider's own verbs, then the legacy store is migrated by the migration's own stager (as
Jonny's store was), and the insight reads of both are compared; C3 and C5 are compared again on a store sqlite-v2
wrote itself. The speed lines pin the work removed (the backward usage walks a statement runs) so it cannot come back.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Any, Iterator

import pytest

import persistence_assembly
from persistence import SessionId
from persistence.conversation.messages import HeldMessage, NewMessage, PrunedRowChange
from persistence.conversation.sessions import NewSession
from persistence.conversation.usage import BillingRoute, TokenCounts, UsageDelta
from persistence.sqlite_v2 import SQLiteV2Backend, sql_registry
from persistence.sqlite_v2.migrate import _stage
from persistence.sqlite_v2.migrate._check_sides import Api
from persistence.sqlite_v2.migrate._layout import Layout

NOW = 1_800_000_000.0
# Past sqlite-v2's 64 KiB spill size: the tool_call part keeps an 8,192-character preview, payloads.db the body.
HUGE_ARGS = json.dumps({"cmd": "q" * 70_000})
PRUNED_BODY = "listing line\n" * 40


# ------------------------------------------------------------------ the shapes, written through any provider's verbs

def _write_shapes(h: Any) -> None:
    """C3: a tool result a prune rewrote (legacy keeps the pre-prune original as an archived twin row).
    C5: an assistant row whose tool_calls array is past the spill size.
    C6: a session with a billing provider and no billing mode, with counted usage (legacy: the session row's mode NULL,
    its attribution row's mode '')."""
    new = h.sessions.create
    new(NewSession(session_id=SessionId("pr"), source="cli", model="m1"))
    h.messages.append(SessionId("pr"), NewMessage(role="user", content="list the files"))
    call = {"id": "call-pr", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
    h.messages.append(SessionId("pr"), NewMessage(role="assistant", content="", tool_calls=(call,)))
    tool_id = h.messages.append(SessionId("pr"), NewMessage(role="tool", content=PRUNED_BODY, tool_call_id="call-pr",
                                                            tool_name="terminal"))
    before = NewMessage("tool", PRUNED_BODY, tool_call_id="call-pr", tool_name="terminal")
    after = NewMessage("tool", "[pruned]", tool_call_id="call-pr", tool_name="terminal")
    held = HeldMessage("tool", PRUNED_BODY, tool_call_id="call-pr", row_id=tool_id, persisted=True)
    assert h.messages.rewrite_pruned_rows(SessionId("pr"), [PrunedRowChange(held, after, before)]).rewritten == 1

    new(NewSession(session_id=SessionId("sp"), source="cli", model="m1"))
    h.messages.append(SessionId("sp"), NewMessage(role="user", content="run the big one"))
    huge = {"id": "call-huge", "type": "function", "function": {"name": "terminal", "arguments": HUGE_ARGS}}
    h.messages.append(SessionId("sp"), NewMessage(role="assistant", content="", tool_calls=(huge,)))
    h.messages.append(SessionId("sp"), NewMessage(role="tool", content="done", tool_call_id="call-huge",
                                                  tool_name="terminal"))

    new(NewSession(session_id=SessionId("bm"), source="cli", model="m-bm"))
    h.messages.append(SessionId("bm"), NewMessage(role="user", content="hello"))
    h.usage.queue_usage(SessionId("bm"), UsageDelta(
        tokens=TokenCounts(input_tokens=10, output_tokens=5), api_call_count=1, estimated_cost_usd=0.01,
        route=BillingRoute(model="m-bm", billing_provider="prov", billing_base_url="https://b")))
    h.usage.flush_usage()


def _legacy_home(base: Path) -> Path:
    home = base / "home"
    home.mkdir(parents=True)
    with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=home), eager=True) as h:
        _write_shapes(h)
    persistence_assembly.close_all_stores()
    with closing(sqlite3.connect(home / "state.db")) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode = DELETE")
    return home


@pytest.fixture(scope="module")
def migrated(tmp_path_factory) -> tuple[Path, Path]:
    """The legacy store (the shapes as its verbs wrote them) and its migrated sqlite-v2 state.db."""
    home = _legacy_home(tmp_path_factory.mktemp("ppc"))
    backup = home / "backup" / "state.db"
    backup.parent.mkdir()
    backup.write_bytes((home / "state.db").read_bytes())
    layout = Layout(home)
    layout.work.mkdir(parents=True)
    _stage.create_files(layout, backup, now=NOW)
    _stage.migrate(layout, backup, now=NOW, chunk=3)
    _stage.project(layout, now=NOW)
    return backup, layout.staged("state.db")


@pytest.fixture
def sides(migrated: tuple[Path, Path]) -> Iterator[Api]:
    """Both providers on the migrated pair, read-only."""
    with ExitStack() as stack:
        yield Api(*migrated, stack)


@pytest.fixture
def native(tmp_path: Path) -> Iterator[Any]:
    """A sqlite-v2 store the provider wrote itself, holding the same shapes."""
    home = tmp_path / "home"
    home.mkdir()
    scope = persistence_assembly.profile_scope(home=home)
    backend = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"})
    handle = backend.open(scope)
    handle.ready()
    try:
        _write_shapes(handle)
        yield handle
    finally:
        backend.close()


def _counts(rows: Any) -> list[tuple[str, str, int]]:
    return sorted((r["session_id"], r["tool_name"], r["count"]) for r in rows)


def _payloads(rows: Any) -> list[tuple[str, Any]]:
    """Each row's calls as decoded JSON (the comparison the supervisor ruled: canonical JSON equality); a fragment
    that is not JSON fails here."""
    return sorted(((r["session_id"], json.loads(r["tool_calls"])) for r in rows), key=repr)


# ------------------------------------------------------------------ C3: insights count the pre-prune originals

def test_tool_result_counts_hold_the_prune_twin_as_legacy_does(sides: Api) -> None:
    legacy = _counts(sides.legacy.usage_analytics.insight_tool_result_counts(started_since=0))
    assert ("pr", "terminal", 2) in legacy, "the shape needs legacy's twin row"
    assert _counts(sides.v2.usage_analytics.insight_tool_result_counts(started_since=0)) == legacy


def test_message_stats_hold_the_prune_twin_as_legacy_does(sides: Api) -> None:
    legacy = sides.legacy.usage_analytics.insight_message_stats(started_since=0)
    assert sides.v2.usage_analytics.insight_message_stats(started_since=0) == legacy
    assert sides.v2.usage_analytics.insight_message_stats(started_since=0, source="cli") == \
        sides.legacy.usage_analytics.insight_message_stats(started_since=0, source="cli")


def test_a_store_sqlite_v2_wrote_counts_its_own_prune_twin(native: Any) -> None:
    counts = _counts(native.usage_analytics.insight_tool_result_counts(started_since=0))
    assert ("pr", "terminal", 2) in counts
    stats = native.usage_analytics.insight_message_stats(started_since=0)
    # pr: user, assistant, tool + its twin; sp: user, assistant, tool; bm: user
    assert stats == {"total_messages": 8, "user_messages": 3, "assistant_messages": 2, "tool_messages": 3}


# ------------------------------------------------------------------ C5: a spilled tool-call payload whole

def test_a_spilled_tool_call_payload_is_the_stored_json_as_legacy_returns_it(sides: Api) -> None:
    legacy = _payloads(sides.legacy.usage_analytics.insight_tool_call_payloads(started_since=0))
    assert any(call["function"]["arguments"] == HUGE_ARGS for _sid, calls in legacy for call in calls)
    assert _payloads(sides.v2.usage_analytics.insight_tool_call_payloads(started_since=0)) == legacy


def test_a_store_sqlite_v2_wrote_serves_its_spilled_payload_whole(native: Any) -> None:
    [huge] = [r for r in native.usage_analytics.insight_tool_call_payloads(started_since=0) if r["session_id"] == "sp"]
    assert json.loads(huge["tool_calls"])[0]["function"]["arguments"] == HUGE_ARGS


# ------------------------------------------------------------------ C6: the session's own billing mode

def test_billing_mode_is_the_sessions_own_null_as_legacy_returns_it(sides: Api) -> None:
    for source in (None, "cli"):
        legacy = {r["id"]: r for r in sides.legacy.usage_analytics.insight_sessions(started_since=0, source=source)}
        v2 = {r["id"]: r for r in sides.v2.usage_analytics.insight_sessions(started_since=0, source=source)}
        assert legacy["bm"]["billing_mode"] is None and legacy["bm"]["billing_provider"] == "prov"
        assert {sid: r["billing_mode"] for sid, r in v2.items()} == {sid: r["billing_mode"] for sid, r in legacy.items()}
        for sid in legacy:
            assert (v2[sid]["billing_provider"], v2[sid]["billing_base_url"]) == \
                (legacy[sid]["billing_provider"], legacy[sid]["billing_base_url"])


def _open(stack: ExitStack, backend_type: Any, path: Path) -> Any:
    scope = persistence_assembly.profile_scope(home=path.parent)
    backend = backend_type({scope.hermes_home_key: path})
    stack.callback(backend.close)
    handle = backend.open(scope)
    handle.ready()
    return handle


def test_a_route_change_or_delta_after_migration_keeps_the_sessions_null_mode(migrated: tuple[Path, Path],
                                                                                tmp_path: Path) -> None:
    """The migrated attribution rows' ``''`` is no mode on the write paths either: a provider-only route change and a
    delta without a mode leave the session's mode NULL, as legacy's ``COALESCE`` keeps it (review R1 F2)."""
    from persistence.sqlite import SQLiteBackend

    legacy_src, v2_src = migrated
    legacy = tmp_path / "legacy" / "state.db"
    legacy.parent.mkdir()
    legacy.write_bytes(legacy_src.read_bytes())
    v2 = tmp_path / "v2" / "state.db"
    v2.parent.mkdir()
    for name in ("state.db", "projections.db", "payloads.db"):
        (v2.parent / name).write_bytes((v2_src.parent / name).read_bytes())
    modes = []
    for backend_type, path in ((SQLiteBackend, legacy), (SQLiteV2Backend, v2)):
        with ExitStack() as stack:
            h = _open(stack, backend_type, path)

            def mode() -> Any:
                return next(r["billing_mode"] for r in h.usage_analytics.insight_sessions(started_since=0)
                            if r["id"] == "bm")

            seen = [mode()]
            h.usage.set_billing_route(SessionId("bm"), provider="p2", base_url="u2")
            seen += [mode(), h.sessions.get(SessionId("bm")).billing_mode]
            h.usage.queue_usage(SessionId("bm"), UsageDelta(
                tokens=TokenCounts(input_tokens=1), api_call_count=1,
                route=BillingRoute(model="m-bm", billing_provider="p2", billing_base_url="u2")))
            h.usage.flush_usage()
            seen += [mode(), h.sessions.get(SessionId("bm")).billing_mode]
            modes.append(seen)
    assert modes[0] == [None] * 5
    assert modes[1] == modes[0]


def test_a_set_billing_mode_still_reads_back(native: Any) -> None:
    native.usage.queue_usage(SessionId("pr"), UsageDelta(
        tokens=TokenCounts(input_tokens=1), api_call_count=1,
        route=BillingRoute(model="m1", billing_provider="p", billing_base_url="u", billing_mode="subscription")))
    native.usage.flush_usage()
    native.usage.set_billing_route(SessionId("sp"), provider="p2", base_url="u2", billing_mode="")
    rows = {r["id"]: r for r in native.usage_analytics.insight_sessions(started_since=0)}
    assert (rows["pr"]["billing_provider"], rows["pr"]["billing_base_url"], rows["pr"]["billing_mode"]) == \
        ("p", "u", "subscription")
    assert (rows["sp"]["billing_provider"], rows["sp"]["billing_base_url"], rows["sp"]["billing_mode"]) == \
        ("p2", "u2", "")
    assert rows["bm"]["billing_mode"] is None


# ------------------------------------------------------------------ L04 (V2C-F17): one route walk, not two

_ROUTE_WALK = re.compile(r"u\.entry IN \('route', 'call'\) AND u\.task = '' AND u\.billing_provider IS NOT NULL")


@pytest.mark.parametrize("name", ["usage_analytics.insight.sessions", "usage_analytics.insight.sessions.source"])
def test_insight_sessions_walks_the_route_row_once(name: str) -> None:
    sql = sql_registry.get(name).sql
    assert len(_ROUTE_WALK.findall(sql)) == 1


# ------------------------------------------------------------------ O01: no sorter carries a call body

@pytest.mark.parametrize("name", ["usage_analytics.insight.tool_calls", "usage_analytics.insight.tool_calls.source"])
def test_tool_call_payloads_sort_entry_ids_only(native: Any, tmp_path: Path, name: str) -> None:
    home = tmp_path / "home"
    with closing(sqlite3.connect(f"file:{home / 'state.db'}?mode=ro", uri=True)) as conn:
        conn.execute(f"ATTACH 'file:{home / 'projections.db'}?mode=ro' AS pj")
        conn.execute(f"ATTACH 'file:{home / 'payloads.db'}?mode=ro' AS pl")
        plan = [r[3] for r in conn.execute("EXPLAIN QUERY PLAN " + sql_registry.get(name).sql,
                                           {"cutoff": 0.0, "source": "cli"})]
    assert not any("GROUP BY" in line for line in plan), plan
    assert [line for line in plan if "TEMP B-TREE" in line] == ["USE TEMP B-TREE FOR ORDER BY"], plan
