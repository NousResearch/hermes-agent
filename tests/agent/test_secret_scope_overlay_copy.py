"""A child-spawn read of a store's live scope reads one snapshot.

``overlay_secret_scope`` composes a caller mapping over a live profile scope; ``copy()`` is what
``terminal_backends.local`` materialises for a child, ``items()`` is what spawn sites walk
(``routed_terminal_base``, the gateway restart env). A store write that revokes a name between a
walk's enumeration and its lookups must neither fail the spawn nor mix two store versions.
"""

import pytest

from hermes_constants import reset_hermes_home_override, set_hermes_home_override

import hermes_secret_routing as routing
from agent import secret_scope as ss
from tests.conformance.secrets.reference_view import MemoryViewProvider


@pytest.fixture
def store(tmp_path, monkeypatch):
    home = tmp_path / "overlay-copy-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    routing.reset_for_tests()
    provider = MemoryViewProvider()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    provider._remote(home)["env"] = {"KEEP_KEY": "kept", "REVOKED_KEY": "old-value"}
    provider.refresh(home)
    yield home, provider
    routing.reset_for_tests()


def revoke_after_each_enumeration(monkeypatch, provider, home, live):
    """Every enumeration of *live* still lists REVOKED_KEY, and the store drops it right after:
    any walk that enumerates and then looks names up meets the revocation in between."""
    enumerate_live = ss.LiveSecretScope.__iter__

    def set_revoked(present):
        remote = provider._remote(home)
        if present:
            remote["env"]["REVOKED_KEY"] = "old-value"
        else:
            remote["env"].pop("REVOKED_KEY", None)
        remote["version"] += 1
        provider.refresh(home)

    def enumerate_then_revoke(scope):
        if scope is not live:
            return enumerate_live(scope)
        set_revoked(True)
        names = list(enumerate_live(scope))
        set_revoked(False)
        return iter(names)

    monkeypatch.setattr(ss.LiveSecretScope, "__iter__", enumerate_then_revoke)


def test_overlay_copy_survives_a_revocation_between_enumeration_and_lookup(store, monkeypatch):
    home, provider = store
    live = ss.build_profile_secret_scope(home)
    composed = ss.overlay_secret_scope(live, {"CALLER_KEY": "caller"})
    revoke_after_each_enumeration(monkeypatch, provider, home, live)
    child_env = composed.copy()
    assert child_env["CALLER_KEY"] == "caller"
    assert child_env["KEEP_KEY"] == "kept"


def test_items_walk_survives_a_revocation_between_enumeration_and_lookup(store, monkeypatch):
    home, provider = store
    live = ss.build_profile_secret_scope(home)
    revoke_after_each_enumeration(monkeypatch, provider, home, live)
    walked = dict(live.items())
    assert walked["KEEP_KEY"] == "kept"
    assert set(live.values()) <= {"kept", "old-value"}


def test_routed_terminal_base_survives_a_revocation_during_its_read(store, monkeypatch):
    home, provider = store
    from terminal_backends import local
    live = ss.build_profile_secret_scope(home)
    composed = ss.overlay_secret_scope(live, {"CALLER_KEY": "caller"})
    multiplex_token = ss.set_multiplex_context(True)
    home_token = set_hermes_home_override(str(home))
    secret_token = ss.set_secret_scope(composed, profile_home=str(home))
    revoke_after_each_enumeration(monkeypatch, provider, home, live)
    try:
        base = local.routed_terminal_base()
    finally:
        ss.reset_secret_scope(secret_token)
        reset_hermes_home_override(home_token)
        ss.reset_multiplex_context(multiplex_token)
    assert base["CALLER_KEY"] == "caller"
    assert base["KEEP_KEY"] == "kept"
