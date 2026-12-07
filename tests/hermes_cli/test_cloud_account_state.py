"""Behaviour contracts for ``hermes_cli.cloud_agents.state.CloudAccountStore``."""

from __future__ import annotations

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
    old_grant = _session("u1|2026-01|inference:invoke")
    new_grant = _session("u1|2026-06|cloud_agents:manage inference:invoke")
    scope_err = CloudAgentsError("missing scope", 403, "insufficient_scope")

    # 1. Listing 403 blocks creation/connect; a subsequent 200 listing clears it to AccessReady.
    store.note_refusal("u1:o1", scope_err, now=100.0)
    assert isinstance(store.access("u1:o1"), ListingScopeRefused)
    assert store.capabilities("u1:o1", old_grant) == (False, False, False)
    assert store.is_stale("u1:o1", now=130.0, stale_after_s=60.0) is False

    seq = store.next_seq()
    store.store_listing_if_newest(
        "u1:o1", seq, AccountListing(listed_at=135.0, seq=seq), clear_listing_scope_refusal=True
    )
    assert isinstance(store.access("u1:o1"), AccessReady)
    assert store.capabilities("u1:o1", old_grant) == (True, True, False)

    # 2. A pass refusal evicts any held pass and survives a 200 listing (listing != exchange scope).
    store.store_pass("u1:o1", "m1", MachinePass(token="p1", expires_at=999.0))
    store.note_refusal("u1:o1", scope_err, old_grant, now=200.0)
    assert isinstance(store.access("u1:o1"), PassScopeRefused)
    assert store.get_pass("u1:o1", "m1") is None
    assert store.capabilities("u1:o1", old_grant) == (False, False, True)

    seq2 = store.next_seq()
    store.store_listing_if_newest(
        "u1:o1", seq2, AccountListing(listed_at=205.0, seq=seq2), clear_listing_scope_refusal=True
    )
    assert store.pass_refused("u1:o1", old_grant) is True
    assert store.pass_refused("u1:o1", new_grant) is False
    assert store.capabilities("u1:o1", new_grant) == (True, True, False)

    # 3. Storing a minted pass under the new grant restores AccessReady.
    store.store_pass("u1:o1", "m1", MachinePass(token="p2", expires_at=1999.0))
    assert isinstance(store.access("u1:o1"), AccessReady)
    assert store.get_pass("u1:o1", "m1") == MachinePass(token="p2", expires_at=1999.0)


def test_forget_account_atomically_drops_listings_refusals_and_cached_passes():
    store = CloudAccountStore()
    grant = _session("u1|2026-06|cloud_agents:manage")

    seq = store.next_seq()
    store.store_listing_if_newest("u1:o1", seq, AccountListing(machines=({"id": "m1"},), listed_at=100.0, seq=seq))
    store.store_pass("u1:o1", "m1", MachinePass(token="p1", expires_at=999.0))
    store.note_refusal("u1:o1", CloudAgentsError("unsupported", 409, "exchange_unsupported"))
    assert isinstance(store.access("u1:o1"), ExchangeUnsupported)
    assert store.capabilities("u1:o1", grant) == (True, False, False)

    store.forget_account("u1:o1")
    assert store.listing("u1:o1") == AccountListing()
    assert store.get_pass("u1:o1", "m1") is None
    assert isinstance(store.access("u1:o1"), AccessReady)
    assert store.capabilities("u1:o1", grant) == (True, True, False)
