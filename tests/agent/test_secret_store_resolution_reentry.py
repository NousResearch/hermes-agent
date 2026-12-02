"""Selecting a secret store whose loading reads a secret fails instead of hanging.

A user store plugin's load checks ``plugins.isolation`` through the config; with a remote config
backend that read resolves the backend's credential from ``auth.json``, whose routed load asks for
the store being loaded. The provider lock is the same thread's, so the re-entry must refuse.
"""

import threading

import pytest

import hermes_secret_port
from hermes_secret_port import routing


@pytest.fixture
def user_store(monkeypatch):
    monkeypatch.setenv("HERMES_SECRET_STORE", "userstore")
    routing.reset_selection_for_tests()  # this test's process starts with the user store selected
    monkeypatch.setattr(routing, "_PROVIDERS", {})
    # A fresh lock, so a head that deadlocks leaves only this test's lock held.
    monkeypatch.setattr(routing, "_PROVIDERS_LOCK", threading.Lock())

    def resolve_that_reads_a_secret(name):
        routing.routed_provider()  # the auth.json read inside the remote config backend's credential
        raise LookupError("not reached")

    monkeypatch.setattr(hermes_secret_port, "resolve_secret_store", resolve_that_reads_a_secret)


def test_store_resolution_that_reads_a_secret_refuses_instead_of_hanging(user_store):
    outcome = []

    def select():
        try:
            routing.routed_provider()
        except BaseException as exc:  # the outcome under test
            outcome.append(exc)

    worker = threading.Thread(target=select, daemon=True)
    worker.start()
    worker.join(10)
    assert not worker.is_alive(), "selecting the store hung on its own provider lock"
    assert len(outcome) == 1 and isinstance(outcome[0], routing.SecretStoreUnavailable)
    assert "userstore" in str(outcome[0])


def test_a_resolution_that_asks_for_another_store_refuses_instead_of_hanging(monkeypatch):
    """A bootstrap resolves the incoming store while the environment still names the outgoing one."""
    monkeypatch.setenv("HERMES_SECRET_STORE", "incoming")
    monkeypatch.setattr(routing, "_PROVIDERS", {})
    monkeypatch.setattr(routing, "_PROVIDERS_LOCK", threading.Lock())

    def resolve_while_the_env_names_the_old_store(name):
        monkeypatch.setenv("HERMES_SECRET_STORE", "outgoing")
        routing.routed_provider()
        raise LookupError("not reached")

    monkeypatch.setattr(hermes_secret_port, "resolve_secret_store", resolve_while_the_env_names_the_old_store)
    outcome = []

    def select():
        try:
            routing.get_secret_store_provider()
        except BaseException as exc:  # the outcome under test
            outcome.append(exc)

    worker = threading.Thread(target=select, daemon=True)
    worker.start()
    worker.join(10)
    assert not worker.is_alive(), "selecting the store hung on its own provider lock"
    assert len(outcome) == 1 and isinstance(outcome[0], routing.SecretStoreUnavailable)
