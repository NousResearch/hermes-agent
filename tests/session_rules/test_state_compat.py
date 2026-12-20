"""Saved-state compatibility rules: the verdict a build takes before owning a store another build left.

Pure rules over a store's feature markers and writer stamp; the SQLite reads and the takeover wiring are pinned in
``tests/persistence_sqlite/authority/test_saved_state_compat.py``.
"""

from __future__ import annotations

import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from persistence.core.errors import AuthorityRefusal
from session_rules.state_compat import (
    STATE_FEATURES, WRITER_KEY, CompatStatus, IncompatibleSavedState, StateRelease, assess_state_compatibility,
    declared_features, parse_writer_record, require_compatible,
)

CURRENT = StateRelease("state-35", 35, STATE_FEATURES)
NEWER = StateRelease("state-36", 36, STATE_FEATURES | {"detached_worker_hold"})


def test_markers_for_features_the_target_reads_are_compatible():
    verdict = assess_state_compatibility(frozenset({"worker_execution"}), source=NEWER, target=CURRENT)
    assert verdict.status is CompatStatus.COMPATIBLE and verdict.blocking_features == ()
    assert (verdict.source_version, verdict.target_version) == ("state-36", "state-35")


def test_a_marker_for_a_feature_an_older_target_does_not_know_is_an_incompatible_downgrade():
    verdict = assess_state_compatibility(frozenset({"detached_worker_hold", "worker_execution"}), source=NEWER,
                                         target=CURRENT)
    assert verdict.status is CompatStatus.INCOMPATIBLE_DOWNGRADE
    assert verdict.blocking_features == ("detached_worker_hold",)
    assert "detached_worker_hold" in verdict.reason


def test_a_newer_target_that_dropped_a_marked_feature_is_an_incompatible_upgrade():
    newer = StateRelease("state-36", 36, STATE_FEATURES - {"admission_pending"})
    verdict = assess_state_compatibility(frozenset({"admission_pending"}), source=CURRENT, target=newer)
    assert verdict.status is CompatStatus.INCOMPATIBLE_UPGRADE and verdict.blocking_features == ("admission_pending",)


def test_a_blocking_marker_between_releases_of_one_schema_is_unverified():
    same_schema = StateRelease("state-35-plus", 35, STATE_FEATURES | {"pending_wait"})
    verdict = assess_state_compatibility(frozenset({"pending_wait"}), source=same_schema, target=CURRENT)
    assert verdict.status is CompatStatus.UNVERIFIED and verdict.blocking_features == ("pending_wait",)


def test_an_unreadable_writer_stamp_is_unverified_and_names_the_stamp():
    verdict = assess_state_compatibility(frozenset(), source=None, target=CURRENT)
    assert verdict.status is CompatStatus.UNVERIFIED and verdict.blocking_features == ()
    assert WRITER_KEY in verdict.reason and verdict.source_version == "unreadable"


@pytest.mark.parametrize("raw", ["", "not json", "[]", "7", '{"version": "v"}',
                                 '{"version": 1, "schema_version": 35, "features": []}',
                                 '{"version": "v", "schema_version": true, "features": []}',
                                 '{"version": "v", "schema_version": 35, "features": [1]}'])
def test_a_malformed_writer_stamp_reads_as_unreadable(raw):
    assert parse_writer_record(raw, schema_version=35) is None


def test_a_stamp_nested_past_the_decoder_limit_reads_as_unreadable():
    assert parse_writer_record("[" * 100_000 + "]" * 100_000, schema_version=35) is None


def test_a_missing_writer_stamp_is_an_unrecorded_release_at_the_stored_schema():
    assert parse_writer_record(None, schema_version=36) == StateRelease("unrecorded", 36, frozenset())
    assert parse_writer_record(json.dumps(CURRENT.to_record()), schema_version=35) == CURRENT


def test_declared_features_reads_only_named_markers():
    keys = ["state_compat.feature.v1.pending_wait", "state_compat.feature.v1.", "gateway.x.v1.y", WRITER_KEY, 7]
    assert declared_features(keys) == {"pending_wait"}


def test_an_incompatible_verdict_refuses_with_the_verdict_attached():
    verdict = assess_state_compatibility(frozenset({"detached_worker_hold"}), source=NEWER, target=CURRENT)
    with pytest.raises(IncompatibleSavedState) as exc:
        require_compatible(verdict)
    assert isinstance(exc.value, AuthorityRefusal) and exc.value.verdict is verdict
    assert exc.value.reason == "incompatible_saved_state" and exc.value.field == "saved_state"
    assert str(exc.value).startswith("incompatible_saved_state (saved_state): incompatible_downgrade")


def test_a_compatible_verdict_is_returned():
    verdict = assess_state_compatibility(frozenset(), source=CURRENT, target=CURRENT)
    assert require_compatible(verdict) is verdict


@given(st.frozensets(st.sampled_from(sorted(STATE_FEATURES | {"detached_worker_hold", "pending_wait", "queue_hold"}))))
def test_exactly_the_declared_features_the_target_does_not_read_block(declared):
    verdict = assess_state_compatibility(declared, source=NEWER, target=CURRENT)
    assert verdict.blocking_features == tuple(sorted(declared - STATE_FEATURES))
    assert (verdict.status is CompatStatus.COMPATIBLE) == declared.issubset(STATE_FEATURES)
