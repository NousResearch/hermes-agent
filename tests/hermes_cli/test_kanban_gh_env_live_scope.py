"""The kanban PR-acceptance gh child env reads one snapshot of the profile's secret scope.

``hermes_cli.kanban_pr_acceptance._gh_env`` re-adds gh's login and transport keys from the
target profile's scope. Under a secret store that scope is a live view, so a check-then-index
read (``scope.get(key)`` then ``scope[key]``) meets a store write that revokes the key in
between: the acceptance check must not fail with ``KeyError``.
"""

import pytest

import hermes_secret_routing as routing
from agent import secret_scope as ss
from tests.conformance.secrets.reference_view import MemoryViewProvider


@pytest.fixture
def routed_home(tmp_path, monkeypatch):
    launch = tmp_path / "launch-home"
    other = launch / "profiles" / "other"
    other.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    routing.reset_for_tests()
    provider = MemoryViewProvider()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    provider._remote(other)["env"] = {"GH_TOKEN": "gh-token", "HTTPS_PROXY": "http://proxy"}
    provider.refresh(other)
    yield other, provider
    routing.reset_for_tests()


def test_gh_env_survives_a_revocation_between_check_and_read(routed_home, monkeypatch):
    home, provider = routed_home
    from hermes_cli.kanban_pr_acceptance import _gh_env
    read = ss.LiveSecretScope.get

    def set_present(present):
        remote = provider._remote(home)
        for name, value in (("GH_TOKEN", "gh-token"), ("HTTPS_PROXY", "http://proxy")):
            if present:
                remote["env"][name] = value
            else:
                remote["env"].pop(name, None)
        remote["version"] += 1
        provider.refresh(home)

    def read_then_revoke(scope, key, default=None):
        set_present(True)
        value = read(scope, key, default)
        set_present(False)
        return value

    monkeypatch.setattr(ss.LiveSecretScope, "get", read_then_revoke)
    env = _gh_env(str(home))
    assert env["GH_TOKEN"] == "gh-token"
