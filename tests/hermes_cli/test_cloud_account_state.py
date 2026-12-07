"""Behaviour contracts for ``hermes_cli.cloud_agents.state.CloudAccountStore``."""

from __future__ import annotations

import logging

from hermes_cli.cloud_agents.portal import CloudAgentsError, Session
from hermes_cli.cloud_agents.state import (
    AccessReady,
    AccountListing,
    CloudAccountStore,
    ExchangeUnsupported,
    ListingScopeRefused,
    MachinePass,
    PassScopeRefused,
)


def _session(grant: str) -> Session:
    return Session(token="tok", portal="https://portal.example.test", grant=grant)


def test_access_state_transitions_prevent_contradictory_refusal_and_pass_states():
    store = CloudAccountStore()
    grant_a = _session("u1|2026-01|inference:invoke")
    grant_b = _session("u1|2026-03|inference:invoke")
    grant_c = _session("u1|2026-06|cloud_agents:manage inference:invoke")
    scope_err = CloudAgentsError("missing scope", 403, "insufficient_scope")

    # 1. Listing 403 blocks creation/connect; a subsequent 200 listing clears it to AccessReady.
    store.note_refusal("u1:o1", scope_err, now=100.0)
    assert isinstance(store.access("u1:o1"), ListingScopeRefused)
    assert store.capabilities("u1:o1", grant_a) == (False, False, False)
    assert store.is_stale("u1:o1", now=130.0, stale_after_s=60.0) is False

    seq = store.next_seq()
    store.store_listing_if_newest(
        "u1:o1", seq, AccountListing(listed_at=135.0, seq=seq), clear_listing_scope_refusal=True
    )
    assert isinstance(store.access("u1:o1"), AccessReady)
    assert store.capabilities("u1:o1", grant_a) == (True, True, False)

    # 2. A pass refusal on grant A evicts held passes. If a newer grant B then hits a listing
    # 403 insufficient_scope, B must also show canCreate/canConnect False (not advertise actions
    # Portal still refuses), while grant A stays pass_refused.
    store.store_pass("u1:o1", "m1", MachinePass(token="p1", expires_at=999.0))
    store.note_refusal("u1:o1", scope_err, grant_a, now=200.0)
    assert isinstance(store.access("u1:o1"), PassScopeRefused)
    assert store.get_pass("u1:o1", "m1") is None
    assert store.capabilities("u1:o1", grant_a) == (False, False, True)

    store.note_refusal("u1:o1", scope_err, now=202.0)
    assert store.capabilities("u1:o1", grant_b) == (False, False, False)
    assert store.capabilities("u1:o1", grant_a) == (False, False, True)

    # 3. A 200 listing clears the listing refusal for grant C while keeping grant A pass-refused.
    seq2 = store.next_seq()
    store.store_listing_if_newest(
        "u1:o1", seq2, AccountListing(listed_at=205.0, seq=seq2), clear_listing_scope_refusal=True
    )
    assert store.pass_refused("u1:o1", grant_a) is True
    assert store.pass_refused("u1:o1", grant_c) is False
    assert store.capabilities("u1:o1", grant_c) == (True, True, False)

    # 4. Storing a minted pass under grant C restores AccessReady.
    store.store_pass("u1:o1", "m1", MachinePass(token="p2", expires_at=1999.0))
    assert isinstance(store.access("u1:o1"), AccessReady)
    assert store.get_pass("u1:o1", "m1") == MachinePass(token="p2", expires_at=1999.0)


def test_forget_account_drops_passes_and_rejects_stale_in_flight_mints():
    store = CloudAccountStore()
    grant = _session("u1|2026-06|cloud_agents:manage")

    seq = store.next_seq()
    store.store_listing_if_newest("u1:o1", seq, AccountListing(machines=({"id": "m1"},), listed_at=100.0, seq=seq))
    epoch_before_signout = store.mint_epoch("u1:o1")
    store.store_pass("u1:o1", "m1", MachinePass(token="p1", expires_at=999.0), epoch=epoch_before_signout)
    store.note_refusal("u1:o1", CloudAgentsError("unsupported", 409, "exchange_unsupported"))
    assert isinstance(store.access("u1:o1"), ExchangeUnsupported)
    assert store.capabilities("u1:o1", grant) == (True, False, False)

    store.forget_account("u1:o1")
    assert store.listing("u1:o1") == AccountListing()
    assert store.get_pass("u1:o1", "m1") is None
    assert isinstance(store.access("u1:o1"), AccessReady)

    # An in-flight mint that started before sign-out cannot write its pass or refusal back.
    assert store.store_pass(
        "u1:o1", "m1", MachinePass(token="stale-secret", expires_at=1999.0), epoch=epoch_before_signout
    ) is False
    assert store.get_pass("u1:o1", "m1") is None
    assert store.note_refusal(
        "u1:o1", CloudAgentsError("missing scope", 403, "insufficient_scope"), grant, epoch=epoch_before_signout
    ) is False
    assert isinstance(store.access("u1:o1"), AccessReady)


def test_machine_pass_repr_never_exposes_bearer_token():
    secret = "live-agent-bearer-pass-12345"
    mp = MachinePass(token=secret, expires_at=1234.0, scope="agent:connect")
    assert secret not in repr(mp)


def test_failed_relist_logs_exception_and_clears_loading_flag(caplog):
    store = CloudAccountStore()
    store.set_listing("u1:o1", AccountListing(loading=True))

    def boom():
        raise OSError("disk full")

    with caplog.at_level(logging.ERROR, logger="hermes_cli.cloud_agents.state"):
        store.submit_relist("u1:o1", boom)
        store.wait_relists(5.0)

    assert store.listing("u1:o1").loading is False
    assert "Cloud re-list failed for u1:o1" in caplog.text
