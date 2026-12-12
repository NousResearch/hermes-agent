"""Idle state-meta probes seek the key index without changing LIKE or stored-order semantics."""

import pytest

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder


@pytest.mark.parametrize("prefix", ["heartbeat:", "loop:"])
def test_idle_prefix_probe_seeks_key_index(tmp_path, monkeypatch, prefix):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        store.state_meta.set(prefix + "z", "1")
        holder = raw_holder(store)
        read_all = holder._read_all
        captured = []

        def capture(sql, params=()):
            captured.append((sql, params))
            return read_all(sql, params)

        monkeypatch.setattr(holder, "_read_all", capture)
        assert holder.list_meta_prefix(prefix) == [(prefix + "z", "1")]
        (sql, params), = captured
        with holder._read_ctx() as conn:
            plan = "\n".join(row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + sql, params))
        assert "SEARCH state_meta USING INDEX" in plan
        assert "SCAN state_meta" not in plan
