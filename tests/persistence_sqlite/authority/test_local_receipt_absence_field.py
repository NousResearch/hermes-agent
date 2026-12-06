"""Proven-absent local receipt is classified, not just refused (t_cbbb4f4c).

``local_receipt`` had two indistinguishable ``storage_unavailable`` sites: a successful read of a
key that was NEVER MINTED (no retry can make it appear — the mint point is commit_local_session)
and JSON corruption (genuinely suspect storage, retryable). The absent-row site now carries
``field='receipt_row_absent'`` so permanence consumers (gateway/wake.py →
WakeNotAccepted.permanent) can tell them apart; the corruption site stays a bare
storage_unavailable. Mirrors the upstream proposal in
~/.hermes/research/2026-12-03-upstream-defect-wake-rewind-livelock.md.
"""
import json
import sqlite3
from contextlib import contextmanager

import pytest

from persistence.core.errors import AuthorityRefusal
from persistence.sqlite.authority._local import local_receipt
from persistence.sqlite.conversation._store.local import POLICY_PREFIX


class _Holder:
    """Minimal read-context holder over an in-memory state_meta table."""

    def __init__(self, rows=()):
        self._conn = sqlite3.connect(":memory:")
        self._conn.execute("CREATE TABLE state_meta (key TEXT PRIMARY KEY, value TEXT)")
        self._conn.executemany("INSERT INTO state_meta VALUES (?, ?)", list(rows))
        self._conn.commit()

    @contextmanager
    def _read_ctx(self):
        yield self._conn


def test_absent_receipt_is_proven_not_transient():
    with pytest.raises(AuthorityRefusal) as raised:
        local_receipt(_Holder(), "20261203_002030_e4b8cd")
    assert raised.value.reason == "storage_unavailable"
    assert raised.value.field == "receipt_row_absent", (
        "the never-minted case must prove absence to permanence consumers")


def test_corrupt_receipt_stays_transient():
    """Suspect storage keeps the bare code: only the proven-absent read marks final."""
    holder = _Holder([(POLICY_PREFIX + "sid-1", "{not json")])
    with pytest.raises(AuthorityRefusal) as raised:
        local_receipt(holder, "sid-1")
    assert raised.value.reason == "storage_unavailable"
    assert raised.value.field != "receipt_row_absent"


def test_minted_receipt_reads_unchanged():
    receipt = {"session_id": "sid-2"}
    holder = _Holder([(POLICY_PREFIX + "sid-2", json.dumps(receipt))])
    assert local_receipt(holder, "sid-2") == receipt
