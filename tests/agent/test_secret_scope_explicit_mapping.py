"""An explicit secret mapping is bound exactly as given, as on main, with any secret store selected.

``bind_state(..., secrets={})`` is the status reporter's bind on every beat and the session registry's
fallback after a failed build: no store view is built under it, so an unavailable store cannot stop that
bind, and the store's values never appear in a scope the caller asked to be empty.
"""

from pathlib import Path

import pytest

import hermes_secret_routing as routing
from tests.conformance.secrets.reference_view import MemoryViewProvider


@pytest.fixture
def store(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    provider = MemoryViewProvider()
    routing.reset_for_tests()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    yield provider, root
    routing.reset_for_tests()


def test_an_explicit_empty_scope_stays_empty(store):
    provider, root = store
    provider.seed_external(root, {"UNEXPECTED_KEY": "from-store"})
    from agent.runtime_scope import bind_state, scope_for_profile
    from agent.secret_scope import current_secret_scope
    with bind_state(scope_for_profile(root), secrets={}, terminal=False):
        assert dict(current_secret_scope()) == {}


def test_an_explicit_mapping_is_bound_as_given(store):
    provider, root = store
    provider.seed_external(root, {"STORE_KEY": "from-store"})
    from agent.runtime_scope import bind_state, scope_for_profile
    from agent.secret_scope import current_secret_scope, reset_secret_scope, set_secret_scope
    with bind_state(scope_for_profile(root), secrets={"SETUP_KEY": "setup"}, terminal=False):
        assert dict(current_secret_scope()) == {"SETUP_KEY": "setup"}
    token = set_secret_scope({"SETUP_KEY": "setup"}, profile_home=str(root))
    try:
        assert dict(current_secret_scope()) == {"SETUP_KEY": "setup"}
    finally:
        reset_secret_scope(token)


def test_a_failed_build_still_binds_the_target_home_with_the_store_down(store, monkeypatch):
    """Main's oracle (passes there unchanged): the session registry's fallback after a failed build binds
    the target's home with an empty secret scope, and that bind must not ask the unavailable store."""
    provider, root = store
    target = root / "profiles" / "ops"
    target.mkdir(parents=True)
    (target / "config.yaml").write_text("{}\n", encoding="utf-8")

    def down(*_a, **_kw):
        raise RuntimeError("secret store outage")

    monkeypatch.setattr(provider, "current_snapshot", down)
    from agent.runtime_scope import bind_state, scope_for_profile
    from hermes_constants import get_hermes_home
    with bind_state(scope_for_profile(target), secrets={}, terminal=False):
        assert get_hermes_home() == target
