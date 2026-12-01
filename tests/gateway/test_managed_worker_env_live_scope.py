"""A managed worker's env reads one snapshot of its profile's live secret scope.

``gateway.session_managed_worker._worker_env`` builds the child env of a routed profile's worker
from that profile's scope, and of the launch profile's worker from its launch scope as well. Under a
secret store both are live views: a store write that revokes a name while the env is built must
neither fail the worker spawn nor leave the name half-read.
"""

from types import SimpleNamespace

import pytest

import hermes_secret_routing as routing
from agent import secret_scope as ss
from tests.conformance.secrets.reference_view import MemoryViewProvider
from tui_gateway import launch_profile_policy


@pytest.fixture
def homes(tmp_path, monkeypatch):
    launch = tmp_path / "launch-home"
    other = launch / "profiles" / "other"
    other.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    monkeypatch.setattr(launch_profile_policy, "_snapshot", None)
    monkeypatch.setattr(launch_profile_policy, "_source_writes", {})
    routing.reset_for_tests()
    provider = MemoryViewProvider()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    for home in (launch, other):
        provider._remote(home)["env"] = {"KEEP_API_KEY": "kept", "REVOKED_API_KEY": "old-value"}
        provider.refresh(home)
    yield launch, other, provider
    routing.reset_for_tests()


def revoke_after_each_enumeration(monkeypatch, provider, home):
    """Every enumeration of *home*'s live scope still lists REVOKED_API_KEY, and the store drops
    it right after: a walk that enumerates and then looks names up meets the revocation."""
    enumerate_live = ss.LiveSecretScope.__iter__

    def set_revoked(present):
        remote = provider._remote(home)
        if present:
            remote["env"]["REVOKED_API_KEY"] = "old-value"
        else:
            remote["env"].pop("REVOKED_API_KEY", None)
        remote["version"] += 1
        provider.refresh(home)

    def enumerate_then_revoke(scope):
        if scope.profile_home is None or str(scope.profile_home) != str(home):
            return enumerate_live(scope)
        set_revoked(True)
        names = list(enumerate_live(scope))
        set_revoked(False)
        return iter(names)

    monkeypatch.setattr(ss.LiveSecretScope, "__iter__", enumerate_then_revoke)


def test_a_routed_profile_worker_env_survives_a_revocation(homes, monkeypatch):
    _launch, other, provider = homes
    from gateway.session_managed_worker import _worker_env
    revoke_after_each_enumeration(monkeypatch, provider, other)
    env = _worker_env(SimpleNamespace(profile_id=str(other)))
    assert env["KEEP_API_KEY"] == "kept"
    assert env["HERMES_HOME"] == str(other)


def test_the_launch_profile_worker_env_survives_a_revocation(homes, monkeypatch):
    launch, _other, provider = homes
    from gateway.session_managed_worker import _worker_env
    token = ss.set_multiplex_context(True)
    try:
        revoke_after_each_enumeration(monkeypatch, provider, launch)
        env = _worker_env(SimpleNamespace(profile_id=str(launch)))
    finally:
        ss.reset_multiplex_context(token)
    assert env["KEEP_API_KEY"] == "kept"
    assert env["HERMES_HOME"] == str(launch)
