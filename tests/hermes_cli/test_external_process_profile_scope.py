"""A provider-declared env name resolves from the profile that runs the turn, wherever it is read.

One backend serves several profiles. A served profile's ``.env`` is loaded in isolation into its
secret scope and never enters ``os.environ`` (which holds only the LAUNCH profile's values). Every
reader of a name a provider profile declares -- here the external-process launch overrides -- must
see that same isolated view; a bare ``os.getenv`` reader saw the launch profile instead, so the
served profile's override was invisible (field case: every turn failed with
``missing_external_process_cli``) and a launch-profile value leaked into a profile that never set it.

The names below are synthetic on purpose: the contract is about the read path, not any vendor's
variable.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import pytest

import agent.secret_scope as ss
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from providers.base import ProviderProfile

_COMMAND_VAR = "HERMES_SCOPE_TEST_COMMAND"
_ARGS_VAR = "HERMES_SCOPE_TEST_ARGS"
_SLUG = "scope-test-process"
_T = TypeVar("_T")


@pytest.fixture(autouse=True)
def _scope_test_provider(request):
    import hermes_cli.auth
    import providers
    from hermes_cli import auth_plugin_providers

    providers.register_provider(ProviderProfile(
        name=_SLUG, display_name="Scope test process", base_url=f"process://{_SLUG}",
        auth_type="external_process", process_command="scope-test-default",
        process_command_env_vars=(_COMMAND_VAR,), process_args_env_var=_ARGS_VAR))

    def _unregister():
        providers._REGISTRY.pop(_SLUG, None)
        providers._SOURCES.pop(_SLUG, None)
        providers._PROVIDER_LIST_CACHE = None
        hermes_cli.auth.PROVIDER_REGISTRY.pop(_SLUG, None)
        auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(_SLUG)

    request.addfinalizer(_unregister)


def _executable(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return str(path)


@pytest.fixture
def hermetic_host(tmp_path, monkeypatch):
    """No default command anywhere, and the launch env carries no override."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
    monkeypatch.delenv(_COMMAND_VAR, raising=False)
    monkeypatch.delenv(_ARGS_VAR, raising=False)
    import agent.anthropic_adapter as adapter

    monkeypatch.setattr(adapter, "find_claude_code_cli", lambda command=None: None)
    return tmp_path


def _in_served_profile(home: Path, env_text: str, read: Callable[[], _T]) -> _T:
    """Run *read* while *home* is the served profile: its ``.env`` only in its bound secret scope."""
    home.mkdir(parents=True, exist_ok=True)
    (home / ".env").write_text(env_text, encoding="utf-8")
    ss.set_multiplex_active(True)
    home_token = set_hermes_home_override(str(home))
    try:
        scope_token = ss.set_secret_scope(ss.build_profile_secret_scope(home), profile_home=str(home))
        try:
            return read()
        finally:
            ss.reset_secret_scope(scope_token)
    finally:
        reset_hermes_home_override(home_token)
        ss.set_multiplex_active(False)


def _launch_spec() -> tuple[str, list[str]]:
    from hermes_cli.auth import resolve_external_process_provider_credentials

    creds = resolve_external_process_provider_credentials(_SLUG)
    return creds["command"], creds["args"]


def _acp_client_fallback() -> tuple[str, list[str]]:
    from agent.acp_client import ACPClient

    class _Client(ACPClient):
        default_command = "scope-test-default"
        command_env_vars = (_COMMAND_VAR,)
        args_env_var = _ARGS_VAR

    client = _Client.__new__(_Client)
    return client._resolve_command(), client._resolve_args()


def _catalog_identity() -> tuple[str, list[str]]:
    from hermes_cli.models_process_fingerprint import process_catalog_identity

    _profile, parts = process_catalog_identity(_SLUG)
    command = next(p.split("=", 1)[1] for p in parts if p.startswith(f"{_COMMAND_VAR}="))
    args = next(p.split("=", 1)[1] for p in parts if p.startswith(f"{_ARGS_VAR}="))
    return command, args.split()


_READERS = pytest.mark.parametrize("read", [_launch_spec, _acp_client_fallback, _catalog_identity],
                                   ids=["launch-spec", "acp-client-fallback", "catalog-identity"])


@pytest.mark.platforms("posix")  # the exec bit is the POSIX layout
@_READERS
def test_every_reader_sees_the_served_profiles_isolated_env(hermetic_host, read: Callable[[], tuple[str, list[str]]]):
    launcher = _executable(hermetic_host / "bin" / "served-cli")

    command, args = _in_served_profile(hermetic_host / "profiles" / "served",
                                       f"{_COMMAND_VAR}={launcher}\n{_ARGS_VAR}=serve --verbose\n", read)

    assert (command, list(args)) == (launcher, ["serve", "--verbose"])


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("read", [_acp_client_fallback, _catalog_identity],
                         ids=["acp-client-fallback", "catalog-identity"])
def test_no_reader_borrows_the_launch_profiles_value(hermetic_host, monkeypatch, read: Callable[[], tuple[str, list[str]]]):
    monkeypatch.setenv(_COMMAND_VAR, _executable(hermetic_host / "launch-bin" / "launch-cli"))
    monkeypatch.setenv(_ARGS_VAR, "launch-only")

    command, args = _in_served_profile(hermetic_host / "profiles" / "other", "", read)

    assert "launch-cli" not in command and "launch-only" not in list(args)


@pytest.mark.platforms("posix")
def test_the_launch_spec_fails_closed_instead_of_borrowing(hermetic_host, monkeypatch):
    from hermes_cli.auth_constants import AuthError

    monkeypatch.setenv(_COMMAND_VAR, _executable(hermetic_host / "launch-bin" / "launch-cli"))

    with pytest.raises(AuthError) as excinfo:
        _in_served_profile(hermetic_host / "profiles" / "other", "", _launch_spec)
    assert excinfo.value.code == "missing_external_process_cli"
