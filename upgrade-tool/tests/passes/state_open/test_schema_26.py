"""Schema 26 declarations carried through the next four releases."""

from pathlib import Path

import harness
import pytest
from test_0_23_2 import _assert_later
from test_moved import migration
from test_review_regressions import Store
from test_state_open import CACHE, ENGINE, execute

TARGETS = ("0.20.2", "0.20.3", "0.20.4", "0.20.5")
OWNED = [
    harness.Owned(CACHE),
    harness.Owned(
        "state.db",
        objects=[
            "sessions",
            "gateway_hygiene_state",
            "session_turn_leases",
            "idx_session_turn_leases_expires",
            "sqlite_autoindex_gateway_hygiene_state_1",
            "sqlite_autoindex_session_turn_leases_1",
        ],
        tables=["schema_version", "gateway_hygiene_state", "session_turn_leases"],
        columns={"sessions": ["git_metadata_generation", "hidden"]},
    ),
]


@pytest.mark.parametrize(
    "lineage,before,after", [p for t in TARGETS for p in harness.pass_pairs("state-open", t)]
)
def test_schema_26(tmp_path: Path, lineage: str, before: str, after: str) -> None:
    root = harness.stage(lineage, before, tmp_path)
    move = migration(before, after)
    assert execute(root, move)
    owned = OWNED if after == "0.20.2" else []
    harness.assert_owned_matches(root, lineage, after, owned=owned)
    harness.assert_rest_untouched(root, lineage, before, owned=[*owned, *ENGINE])
    _assert_later(root, move)


def test_fresh_26(tmp_path: Path) -> None:
    move = migration("0.20.1", "0.20.2")
    assert execute(tmp_path, move) == [False]
    store = Store(tmp_path / "state.db")
    assert store.execute("SELECT version FROM schema_version") == [(26,)]
    assert store.execute("SELECT key,value FROM state_meta") == [("fts_storage_version", "1")]
    store.execute("INSERT INTO sessions(id,source,started_at) VALUES('s','cli',0)")
    assert store.execute("SELECT hidden,git_metadata_generation FROM sessions") == [(0, 0)]
    assert store.execute("SELECT conversation_id FROM session_turn_leases") == []
    assert store.execute("SELECT failure_streak FROM gateway_hygiene_state") == []
    _assert_later(tmp_path, move)


@pytest.mark.parametrize("lineage,before,after", harness.pass_pairs("state-open", "0.20.6"))
def test_compressed_summary_declaration(tmp_path: Path, lineage: str, before: str, after: str) -> None:
    root = harness.stage(lineage, before, tmp_path)
    move = migration(before, after)
    assert execute(root, move)
    owned = [
        harness.Owned(CACHE),
        harness.Owned(
            "state.db",
            objects=["messages"],
            columns={"messages": ["_compressed_summary"]},
        ),
    ]
    harness.assert_owned_matches(root, lineage, after, owned=owned)
    harness.assert_rest_untouched(root, lineage, before, owned=[*owned, *ENGINE])
    _assert_later(root, move)


@pytest.mark.parametrize("lineage,before,after", harness.pass_pairs("state-open", "0.21.0"))
def test_heartbeat_declaration(tmp_path: Path, lineage: str, before: str, after: str) -> None:
    root = harness.stage(lineage, before, tmp_path)
    move = migration(before, after)
    assert execute(root, move)
    owned = [
        harness.Owned(CACHE),
        harness.Owned(
            "state.db",
            objects=["gateway_heartbeats", "sqlite_autoindex_gateway_heartbeats_1"],
            tables=["gateway_heartbeats"],
        ),
    ]
    harness.assert_owned_matches(root, lineage, after, owned=owned)
    harness.assert_rest_untouched(root, lineage, before, owned=[*owned, *ENGINE])
    _assert_later(root, move)
