"""A cold session's ``session.info`` reports the committed-compaction count its stored row carries (#146153),
before any agent is bound, through the same ``usage.compressions`` field a bound agent's snapshot fills.

Zero mocks: a real store (``open_persistence``), the real resume context, record builder and info builders.
"""

from __future__ import annotations

import contextlib
import tempfile
from pathlib import Path

from hypothesis import HealthCheck, given, settings, strategies as st

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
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
        assert info["lazy"] is True
        assert info["usage"] == {"compressions": stored}
        # The live record keeps it, so a second window reattaching before the build sees the same count.
        record = ctx.record("tui", tmp, [])
        assert record["agent"] is None
        assert server._fallback_session_info(record)["usage"] == {"compressions": stored}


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
