"""The selected secret store's user plugin is the process's, whichever profile asks for it first.

``HERMES_SECRET_STORE`` selects one store for the whole process, and the routing caches the provider
by that name. A user plugin is found under ``<home>/plugins/<name>/``: resolving it under the first
caller's profile made a secondary profile's copy serve every profile when that profile asked first.
"""

import pytest

import hermes_secret_routing as routing
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

_PLUGIN = '''
from hermes_secret_port import SecretStoreProvider


class OriginStore(SecretStoreProvider):
    origin = {origin!r}

    @property
    def name(self):
        return "originstore"

    def open(self, home=None):
        raise NotImplementedError

    def assert_isolating(self):
        return


def register(ctx):
    ctx.register_secret_store(OriginStore())
'''


def _home_with_plugin(root, origin):
    plugin = root / "plugins" / "originstore"
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text(_PLUGIN.format(origin=origin), encoding="utf-8")
    return root


@pytest.fixture
def two_profiles(tmp_path, monkeypatch):
    launch = _home_with_plugin(tmp_path / "launch", "launch")
    secondary = _home_with_plugin(tmp_path / "secondary", "secondary")
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv("HERMES_SECRET_STORE", "originstore")
    routing.reset_for_tests()
    yield launch, secondary
    routing.reset_for_tests()


def test_a_secondary_profile_asking_first_gets_the_process_store(two_profiles):
    _launch, secondary = two_profiles
    token = set_hermes_home_override(secondary)
    try:
        asked_from_secondary = routing.routed_provider()
    finally:
        reset_hermes_home_override(token)
    assert asked_from_secondary.origin == "launch"
    assert routing.routed_provider() is asked_from_secondary


def test_a_host_mirroring_the_served_profile_still_gets_its_own_store(two_profiles, monkeypatch):
    """A host that pins its home and mirrors the served profile into HERMES_HOME (Hermes WebUI)."""
    import hermes_constants
    launch, secondary = two_profiles
    monkeypatch.setattr(hermes_constants, "_PINNED_PROCESS_HERMES_HOME", str(launch))
    monkeypatch.setenv("HERMES_HOME", str(secondary))
    assert routing.routed_provider().origin == "launch"
