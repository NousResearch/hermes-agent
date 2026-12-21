"""Local store behavior through real profile bindings and the public port."""

import json
import traceback
from dataclasses import replace

import pytest

import hermes_constants
from agent.runtime_scope import bind_profile_scope, bind_state, scope_for_profile
from hermes_cli import auth, config, guest_handoff
from hermes_cli.anon_auth import ANON_AUTH_METHOD
from hermes_secret_port import (
    LEVELS,
    SecretAdminRefused,
    SecretLevelRefused,
    SecretPinRefused,
    SecretWriteFailed,
    resolve_secret_store,
)
from hermes_secret_port.local import LocalSecretStoreProvider
from plugins import secret_store

KEY = "PORT_TEST_KEY"
MARKER = "private-test-value"


@pytest.fixture
def store(tmp_path):
    home = tmp_path / "profiles" / "one"
    home.mkdir(parents=True)
    with bind_profile_scope(home, hydrate_secrets=False):
        yield resolve_secret_store("").open()


def test_local_crud(store):
    assert store.get(KEY) is None
    store.set(KEY, "first", level="agent")
    assert store.get(KEY) == "first"
    store.set(KEY, "second", level="agent")
    assert store.get(KEY) == "second"
    assert KEY in store.names()
    assert store.names() == sorted(store.names())
    assert store.delete(KEY, level="agent") is True
    assert store.get(KEY) is None and KEY not in store.names()
    assert store.delete(KEY, level="agent") is False


def test_delete_reports_whether_the_resolved_value_disappeared(store, monkeypatch):
    monkeypatch.setattr(store, "_resolved", lambda: {KEY: "injected"})
    store.set(KEY, "file", level="agent")
    assert store.delete(KEY, level="agent") is False


def test_auth_and_guest_handoff_use_only_the_profiles_own_record(store, tmp_path, monkeypatch):
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda: tmp_path)
    monkeypatch.setattr(guest_handoff, "_records_path", lambda: tmp_path / "handoff.json")
    guest = {"auth_method": ANON_AUTH_METHOD, "anon_token": "root-guest"}
    root = tmp_path / "auth.json"
    root.write_text(json.dumps({"providers": {"nous": guest}}))
    assert auth._load_provider_state({}, "nous") == guest  # legacy fallback is reachable
    assert store.get_auth("nous") is None
    store.set_auth("other", {"id": "kept"})
    account = {"id": "signed-in"}
    store.set_auth("nous", account)
    assert guest_handoff.record_status("root-guest") is None
    store.set_auth("nous", dict(guest, anon_token="profile-guest"))
    store.set_auth("nous", account)
    status = guest_handoff.record_status("profile-guest")
    assert status is not None and status["state"] == guest_handoff.PENDING
    assert store.get_auth("nous") == account
    assert store.get_auth("other") == {"id": "kept"}
    assert json.loads(root.read_text()) == {"providers": {"nous": guest}}


@pytest.mark.parametrize("tenant", ["local", "hosted"])
def test_bound_identity_is_checked_on_every_operation(store, tmp_path, tenant):
    scope = scope_for_profile(store.home if tenant == "hosted" else tmp_path)
    with bind_state(replace(scope, tenant=tenant), secrets={}, terminal=False):
        with pytest.raises(SecretPinRefused):
            store.get(KEY)
        with pytest.raises(SecretPinRefused):
            store.names()
        with pytest.raises(SecretPinRefused):
            store.get_auth("other")
        with pytest.raises(SecretPinRefused):
            store.set(KEY, MARKER, level="agent")


def _writes_refused(store, refusal):
    with pytest.raises(refusal):
        store.set(KEY, MARKER, level="agent")
    with pytest.raises(refusal):
        store.delete(KEY, level="agent")
    with pytest.raises(refusal):
        store.set_auth("other", {"id": MARKER})


def test_partial_bind_keeps_reads_pinned_but_refuses_writes(store, tmp_path):
    store.set(KEY, "one", level="agent")
    with bind_profile_scope(tmp_path, hydrate_secrets=False):
        with bind_state(scope_for_profile(store.home), home_override=False, secrets={}, terminal=False):
            assert store.get(KEY) == "one"
            _writes_refused(store, SecretPinRefused)
    assert not (tmp_path / ".env").exists()
    assert not (tmp_path / "auth.json").exists()


def test_non_admin_can_read_but_not_write(store):
    store.set(KEY, "one", level="agent")
    with bind_state(replace(scope_for_profile(store.home), can_administer=False), secrets={}, terminal=False):
        assert store.get(KEY) == "one"
        _writes_refused(store, SecretAdminRefused)


@pytest.mark.parametrize("level", ["owner", "tenant"])
def test_unsupported_level_does_not_fall_back_to_agent(store, level):
    with pytest.raises(SecretLevelRefused):
        store.set(KEY, MARKER, level=level)
    with pytest.raises(SecretLevelRefused):
        store.delete(KEY, level=level)
    assert store.get(KEY) is None


def _assert_clean(error):
    assert MARKER not in str(error) and MARKER not in repr(error.args)
    assert error.__cause__ is None and error.__context__ is None
    # Skip only the test caller; all frames below it belong to the operation.
    for frame, _ in traceback.walk_tb(error.__traceback__.tb_next):
        assert MARKER not in repr(dict(frame.f_locals))


def test_invalid_level_never_echoes_caller_text(store):
    with pytest.raises(ValueError, match="not a secret level") as caught:
        store.set(KEY, MARKER, level=MARKER)
    _assert_clean(caught.value)


def test_managed_key_refusal_is_not_a_write_failure(store, monkeypatch):
    monkeypatch.setattr(config.managed_scope, "is_env_managed", lambda key: key == KEY)
    with pytest.raises(ValueError, match="managed") as caught:
        store.set(KEY, MARKER, level="agent")
    _assert_clean(caught.value)
    with pytest.raises(ValueError, match="managed"):
        store.delete(KEY, level="agent")


@pytest.mark.parametrize("operation, module, writer", [
    ("set", config, "save_env_value"),
    ("delete", config, "remove_env_value"),
    ("set_auth", auth, "_auth_store_lock"),
    ("set_auth", auth, "_load_auth_store"),
    ("set_auth", auth, "_save_auth_store"),
])
def test_failed_write_discards_writer_and_plaintext(store, monkeypatch, operation, module, writer):
    def fail(*args):
        raise OSError(MARKER)

    monkeypatch.setattr(module, writer, fail)
    with pytest.raises(SecretWriteFailed) as caught:
        if operation == "set_auth":
            store.set_auth(KEY, {"id": MARKER})
        elif operation == "delete":
            store.delete(KEY, level="agent")
        else:
            store.set(KEY, MARKER, level="agent")
    assert str(caught.value) == f"the credential write failed: {operation} {KEY!r}"
    _assert_clean(caught.value)


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_interrupts_are_not_writer_failures(store, monkeypatch, interrupt):
    def stop(*args):
        raise interrupt

    monkeypatch.setattr(config, "save_env_value", stop)
    with pytest.raises(interrupt):
        store.set(KEY, MARKER, level="agent")


def test_unbound_store_is_pinned_to_the_ambient_home_at_open(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = resolve_secret_store("local").open()
    assert store.get_auth("other") is None
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "another"))
    with pytest.raises(SecretPinRefused):
        store.get_auth("other")


def test_resolve_local():
    assert LEVELS == {"agent", "owner", "tenant"}
    for name in ("", "local"):
        provider = resolve_secret_store(name)
        assert isinstance(provider, LocalSecretStoreProvider)
        assert provider.name == "local" and provider.levels == {"agent"}
        provider.assert_isolating()


def test_named_resolution_never_falls_back(monkeypatch):
    def load(name):
        if name == "refused":
            raise secret_store.SecretStoreRefused("disabled")
        if name == "unavailable":
            return unavailable
        return None

    unavailable = LocalSecretStoreProvider()
    monkeypatch.setattr(unavailable, "is_available", lambda: False)
    monkeypatch.setattr(secret_store, "load_secret_store", load)
    for name in ("missing", "refused", "unavailable"):
        with pytest.raises(LookupError, match=name):
            resolve_secret_store(name)
