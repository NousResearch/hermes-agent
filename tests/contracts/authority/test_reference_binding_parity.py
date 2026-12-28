"""Binding projections preserve the stored scalar and timestamp semantics."""

from dataclasses import replace

import pytest

from persistence import FenceStale, PermanentStoreError
from tests.contracts._reference._real_text import real_as_text
from tests.contracts.authority.test_bindings_contract import begin, make_binding


# A REAL in a TEXT column is spelled by the linked SQLite (15 or 17 significant digits, by build), so the float row reads the spelling from it.
@pytest.mark.parametrize("value, expected", [(7, "7"), (True, "1"), (1.2345678901234567, real_as_text(1.2345678901234567)), (-(2**63), "-9223372036854775808"), (2**63 - 1, "9223372036854775807")])
def test_binding_chat_id_uses_text_affinity(backend, scope_a, value, expected):
    store_a = backend.open(scope_a)
    epoch = begin(store_a)
    binding = make_binding()
    binding = replace(binding, entry={**binding.entry, "origin": {"chat_id": value}})
    store_a.bindings.reserve(epoch=epoch, binding=binding, owner=None)
    assert (store_a.sessions.get(binding.session_id)).chat_id == expected
    assert (store_a.bindings.receipt(binding.session_id)).entry["origin"]["chat_id"] == value


@pytest.mark.parametrize("value, error", [(2**63, (OverflowError, PermanentStoreError)), (-(2**63) - 1, (OverflowError, PermanentStoreError)), ([7], PermanentStoreError), ({"id": 7}, PermanentStoreError)])
def test_binding_refuses_unbindable_chat_ids_atomically(backend, scope_a, value, error):
    store_a = backend.open(scope_a)
    epoch = begin(store_a)
    binding = make_binding()
    binding = replace(binding, entry={**binding.entry, "origin": {"chat_id": value}})
    with pytest.raises(FenceStale):
        store_a.bindings.reserve(epoch=0, binding=binding, owner=None)
    with pytest.raises(error):
        store_a.bindings.reserve(epoch=epoch, binding=binding, owner=None)
    assert store_a.sessions.get(binding.session_id) is None
    assert store_a.routing.load_routing_entries() == {}


def test_naive_binding_timestamp_uses_local_timezone(backend, scope_a, monkeypatch):
    store_a = backend.open(scope_a)
    import time

    binding = make_binding()
    binding = replace(binding, entry={**binding.entry, "created_at": "2026-09-16T10:00:00"})
    epoch = begin(store_a)
    try:
        with monkeypatch.context() as clock:
            clock.setenv("TZ", "Asia/Kolkata")
            time.tzset()
            store_a.bindings.reserve(epoch=epoch, binding=binding, owner=None)
            assert (store_a.sessions.get(binding.session_id)).started_at == 1789533000.0
    finally:
        time.tzset()
