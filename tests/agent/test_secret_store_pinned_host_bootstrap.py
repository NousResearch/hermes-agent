"""A host that pins its own home and mirrors the served profile into ``HERMES_HOME`` publishes no deployment for it.

An embedding host (Hermes WebUI) pins the launch home with ``pin_process_hermes_home`` and mirrors the
active turn's profile into the live ``HERMES_HOME`` env var. The dotenv loader's multiplex guard asks the
pinned home, so it loads nothing process-wide for that profile. The store wrapper's bootstrap ran before
that guard and compared against the live env var, so the served profile's ``.env`` deployment (the
secret store selector, the store's bootstrap names) reached ``os.environ`` for every profile.
"""

import os

import pytest

import hermes_constants
import hermes_secret_routing as routing
from agent import secret_scope
from tests.conformance.secrets.reference_view import MemoryViewProvider


@pytest.fixture
def mirrored_host(tmp_path, monkeypatch):
    launch = tmp_path / "launch"
    served = launch / "profiles" / "served"
    served.mkdir(parents=True)
    (served / ".env").write_text("HERMES_SECRET_STORE=memview\nVIEW_STORE_TOKEN=served-only\n", encoding="utf-8")
    for name in ("HERMES_SECRET_STORE", "VIEW_STORE_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(hermes_constants, "_PINNED_PROCESS_HERMES_HOME", str(launch))
    monkeypatch.setenv("HERMES_HOME", str(served))  # the host's mirror of the served profile
    monkeypatch.setattr(secret_scope, "is_multiplex_active", lambda: True)
    routing.reset_for_tests()
    monkeypatch.setitem(routing._PROVIDERS, "memview", MemoryViewProvider())
    yield served
    routing.reset_for_tests()


def test_a_mirrored_served_profile_publishes_no_store_selection(mirrored_host):
    from hermes_cli.env_loader import load_hermes_dotenv
    token = hermes_constants.set_hermes_home_override(mirrored_host)
    try:
        load_hermes_dotenv(hermes_home=mirrored_host, load_external_secrets=False)
    finally:
        hermes_constants.reset_hermes_home_override(token)
    assert "HERMES_SECRET_STORE" not in os.environ
    assert "VIEW_STORE_TOKEN" not in os.environ
