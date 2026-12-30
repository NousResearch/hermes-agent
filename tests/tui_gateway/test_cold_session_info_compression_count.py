"""A cold session's ``session.info`` reports the committed-compaction count its stored row carries (#146153),
before any agent is bound, through the same ``usage.compressions`` field a bound agent's snapshot fills.

A client treats any ``usage`` as the session's whole snapshot, so the row's token totals ride with the count (a count
alone would zero the totals it painted from the same row); a compute host's mirrored snapshot, newer than any row,
wins; and a reattach reports the row it just read, not the one the record was built from.

Zero mocks: a real store (``open_persistence``), the real resume context, record builder and info builders.
"""

from __future__ import annotations

import contextlib
import tempfile
from pathlib import Path

from hypothesis import HealthCheck, given, settings, strategies as st

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session, seed_usage
from tui_gateway import server

_SETTINGS = settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


@contextlib.contextmanager
def _store(home: Path):
    handle = open_persistence(profile_scope(home=home))
    try:
        yield handle
    finally:
        handle.close()


def _cold_resume(store, session_id: str):
    """The resume context of a cold ``session.resume`` that found ``session_id``'s row (no agent built)."""
    ctx = server._Resume("rid", {}, session_id)
    ctx.found = server._row_of(store.sessions.get(session_id))
    return ctx


@_SETTINGS
@given(count=st.integers(min_value=-5, max_value=10_000))
def test_cold_resume_info_reports_the_stored_count(count):
    with tempfile.TemporaryDirectory() as tmp, _store(Path(tmp)) as store:
        seed_session(store, "s1", "tui")
        store.lineage.set_compression_count("s1", count)
        stored = store.lineage.compression_count("s1")
        ctx = _cold_resume(store, "s1")
        info = ctx.info(tmp, {})
        expected = {"compressions": stored, "input": 0, "output": 0, "total": 0}
        assert info["lazy"] is True
        assert info["usage"] == expected
        # The live record keeps it, so a second window reattaching before the build sees the same count.
        record = ctx.record("tui", tmp, [])
        assert record["agent"] is None
        assert server._fallback_session_info(record)["usage"] == expected


@settings(max_examples=8, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(count=st.integers(min_value=0, max_value=50), incoming=st.integers(min_value=0, max_value=10**7),
       outgoing=st.integers(min_value=0, max_value=10**6))
def test_cold_usage_carries_the_rows_token_totals(count, incoming, outgoing):
    with tempfile.TemporaryDirectory() as tmp, _store(Path(tmp)) as store:
        seed_session(store, "s1", "desktop")
        if incoming or outgoing:
            seed_usage(store, "s1", input_tokens=incoming, output_tokens=outgoing)
        store.lineage.set_compression_count("s1", count)
        ctx = _cold_resume(store, "s1")
        expected = {"compressions": count, "input": incoming, "output": outgoing, "total": incoming + outgoing}
        assert ctx.info(tmp, {})["usage"] == expected
        assert server._fallback_session_info(ctx.record("desktop", tmp, []))["usage"] == expected


def test_cold_usage_keeps_nonzero_stored_totals():
    """The totals Desktop painted from the row survive the resume's ``usage`` (700 + 80 never becomes 0)."""
    ctx = server._Resume("rid", {}, "s1")
    ctx.found = {"id": "s1", "compression_count": 2, "input_tokens": 700, "output_tokens": 80}
    expected = {"compressions": 2, "input": 700, "output": 80, "total": 780}
    assert ctx.info("/tmp", {})["usage"] == expected
    assert server._fallback_session_info(ctx.record("desktop", "/tmp", []))["usage"] == expected


def test_a_compute_hosts_mirrored_usage_wins_over_the_stored_row(tmp_path):
    ctx = server._Resume("rid", {}, "stored")
    ctx.found = {"id": "stored", "compression_count": 1, "input_tokens": 10, "output_tokens": 2}
    record = ctx.record("desktop", str(tmp_path), [])
    record["_compute_host_active"] = True
    usage = {"calls": 3, "compressions": 2, "total": 5000, "context_used": 900}
    record["_metadata_mirror"] = {"usage": usage}
    assert server._fallback_session_info(record)["usage"] == usage


def test_a_reattach_reports_the_row_it_just_read():
    """A watch window built before its child flushed a row reports nothing; the next resume reads the row (and
    later a newer count) and the reattach reports that, not the stale value the record was built with."""
    with tempfile.TemporaryDirectory() as tmp, _store(Path(tmp)) as store:
        ctx = server._Resume("rid", {}, "s1")
        ctx.found = {}
        record = ctx.record("tui", tmp, [])
        assert "usage" not in server._fallback_session_info(record)
        seed_session(store, "s1", "tui")
        for count in (1, 2):
            store.lineage.set_compression_count("s1", count)
            row = server._row_of(store.sessions.get("s1"))
            payload = server._live_session_payload("sid", record, omit_messages=True, stored_row=row)
            assert payload["info"]["usage"]["compressions"] == count


def test_a_resume_without_a_row_reports_no_count():
    """A fresh watch window whose child has not flushed yet has no row: the readout stays unavailable."""
    with tempfile.TemporaryDirectory() as tmp:
        ctx = server._Resume("rid", {}, "missing")
        ctx.found = {}
        assert "usage" not in ctx.info(tmp, {})
        assert "usage" not in server._fallback_session_info(ctx.record("tui", tmp, []))


@given(count=st.one_of(st.none(), st.booleans(), st.integers(max_value=-1), st.text(max_size=3), st.floats()))
def test_an_unknown_stored_count_is_not_reported(count):
    assert server._stored_compression_usage(count) == {}


@given(count=st.integers(min_value=0, max_value=10**9))
def test_a_known_stored_count_is_reported_as_is(count):
    assert server._stored_compression_usage(count) == {"usage": {"compressions": count}}
