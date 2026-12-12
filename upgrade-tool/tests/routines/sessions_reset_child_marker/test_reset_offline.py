import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest

from hermes_upgrade.passes.api import PassState
from hermes_upgrade.routines.sessions_reset_child_marker import VARIANTS
from hermes_upgrade.routines.sessions_reset_child_marker.reopen import has_excluded_legacy_edge


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda variant: variant.since)
def test_reset_variant_is_inert_even_when_run_directly(variant):
    db = Mock(spec=sqlite3.Connection)
    state = Mock(spec=PassState)
    assert variant.pending(db, state) is False
    assert variant.run(db, state) is None
    assert not db.mock_calls
    assert not state.mock_calls


@pytest.mark.parametrize(
    "config,source,start,key,expected",
    [
        (None, "telegram", 10, "k", False),
        (None, "telegram", 9, "k", True),
        (None, "telegram", None, "k", True),
        (None, "tool", 11, "k", True),
        ('{"_branched_from":"p"}', "telegram", 11, "k", True),
        ('{"_delegate_from":"p"}', "telegram", 11, "k", True),
        ('{"_reset_from":"p"}', "tool", 11, "k", False),
        (None, "tool", 11, "other", False),
    ],
)
def test_notice_matches_pre_reopen_selector_difference(config, source, start, key, expected):
    with closing(sqlite3.connect(":memory:", isolation_level=None)) as db:
        db.executescript("""
            CREATE TABLE sessions(id TEXT PRIMARY KEY, parent_session_id, session_key, end_reason,
                                  model_config, source, started_at);
            INSERT INTO sessions VALUES ('p', NULL, 'k', 'session_reset', NULL, 'telegram', 10);
        """)
        db.execute("INSERT INTO sessions VALUES ('c', 'p', ?, NULL, ?, ?, ?)", (key, config, source, start))
        assert has_excluded_legacy_edge(db) is expected
        db.execute("UPDATE sessions SET end_reason=NULL WHERE id='p'")
        assert not has_excluded_legacy_edge(db)
