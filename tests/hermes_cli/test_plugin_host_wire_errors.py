"""Errors crossing the plugin-host wire keep the builtin class callers catch."""

import json

import pytest

from agent.secret_scope import UnscopedSecretError
from hermes_cli.auth_constants import AuthError
from hermes_cli.plugin_host_wire import PluginHostError, error_payload, raise_remote
from hermes_cli.plugin_rpc import PluginClientRequestError
from hermes_sdk.services import HttpError, OAuthError
from hermes_sdk.terminal import EnvironmentConnectionError


def _roundtrip(exc: BaseException):
    raise_remote(json.loads(json.dumps(error_payload(exc))))


def test_a_value_error_subclass_is_still_a_value_error_on_the_other_side():
    try:
        json.loads("{not json")
    except json.JSONDecodeError as exc:
        original = exc
    with pytest.raises(ValueError, match="^JSONDecodeError: Expecting property name"):
        _roundtrip(original)


def test_an_exact_builtin_keeps_its_class():
    with pytest.raises(KeyError):
        _roundtrip(KeyError("k"))


def test_an_unmapped_error_is_a_plugin_host_error():
    class Custom(Exception):
        pass

    with pytest.raises(PluginHostError) as info:
        _roundtrip(Custom("x"))
    assert info.value.type_name == "Custom"


def test_a_runtime_error_subclass_stays_a_plugin_host_error_with_its_name():
    class TransportError(RuntimeError):
        pass

    with pytest.raises(PluginHostError) as info:
        _roundtrip(TransportError("down"))
    assert info.value.type_name == "TransportError"


def test_system_exit_is_not_mapped_to_a_builtin():
    with pytest.raises(PluginHostError):
        _roundtrip(SystemExit(3))


@pytest.mark.parametrize(("name", "base"), [("HttpError", TimeoutError), ("OAuthError", ValueError)])
def test_a_plugins_own_class_sharing_an_sdk_name_keeps_its_builtin_base(name, base):
    with pytest.raises(base, match=f"^{name}: slow$"):
        _roundtrip(type(name, (base,), {})("slow"))


def test_a_plugins_own_class_sharing_an_sdk_name_without_a_mapped_base_is_a_plugin_host_error():
    with pytest.raises(PluginHostError) as info:
        _roundtrip(type("HttpError", (Exception,), {})("down"))
    assert info.value.type_name == "HttpError"


@pytest.mark.parametrize("cls", [HttpError, OAuthError, PluginClientRequestError])
def test_a_hermes_error_keeps_its_class_and_reason(cls):
    for raised in (cls, type(cls.__name__, (cls,), {})):  # a plugin's refinement under the same name included
        with pytest.raises(cls) as info:
            _roundtrip(raised("no", reason="refused"))
        assert type(info.value) is cls and (str(info.value), info.value.reason) == ("no", "refused")


@pytest.mark.parametrize("cls", [EnvironmentConnectionError, type("BoxMissing", (EnvironmentConnectionError,), {})])
def test_a_connection_error_keeps_its_reason_and_retry_hint(cls):
    with pytest.raises(EnvironmentConnectionError) as info:
        _roundtrip(cls("box is down", retry_hint="Install box, then retry."))
    assert (info.value.reason, info.value.retry_hint) == ("box is down", "Install box, then retry.")


def test_a_plugins_own_connection_error_is_not_mistaken_for_the_core_one():
    with pytest.raises(PluginHostError) as info:
        _roundtrip(type("EnvironmentConnectionError", (Exception,), {})("down"))
    assert info.value.type_name == "EnvironmentConnectionError"


def test_an_unreadable_secret_keeps_its_class_and_what_it_names():
    for raised in (UnscopedSecretError, type("Refined", (UnscopedSecretError,), {})):
        original = raised("DEMO_API_KEY", "no scope installed")
        with pytest.raises(UnscopedSecretError) as info:
            _roundtrip(original)
        assert type(info.value) is UnscopedSecretError and str(info.value) == str(original)
        assert (info.value.secret_name, info.value.developer_detail) == ("DEMO_API_KEY", "no scope installed")
        assert info.value.__notes__ == ["no scope installed"]


def test_an_auth_error_keeps_what_the_credential_pool_reads():
    details = {"provider": "acme", "code": "gone", "relogin_required": True, "retry_after": 3.0, "retryable": False}
    for raised in (AuthError, type("Refined", (AuthError,), {})):
        with pytest.raises(AuthError) as info:
            _roundtrip(raised("no", **details))
        assert type(info.value) is AuthError and (str(info.value), vars(info.value)) == ("no", details)
    with pytest.raises(PluginHostError):
        _roundtrip(type("AuthError", (Exception,), {})("mine"))


def test_a_plugins_own_class_named_like_the_secret_error_is_a_plugin_host_error():
    with pytest.raises(PluginHostError) as info:
        _roundtrip(type("UnscopedSecretError", (RuntimeError,), {})("mine"))
    assert (info.value.type_name, info.value.remote_message) == ("UnscopedSecretError", "mine")
