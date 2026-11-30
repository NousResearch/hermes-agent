import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from hermes_cli.dashboard_auth import profile_access
from hermes_cli.dashboard_auth.base import Session
from hermes_cli.dashboard_auth.profile_access import Identity
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from hermes_constants import hermes_home_key


def only_own(identity, profile):
    if identity is None:
        return None
    return profile == identity.user_id


@pytest.fixture
def checker():
    profile_access.register_checker(only_own)
    yield only_own
    profile_access.unregister_checker(only_own)


@pytest.fixture
def as_alice():
    token = profile_access.bind_identity(Identity(user_id="alice", provider="test"))
    yield
    profile_access.reset_identity(token)


def test_no_checker_allows_everything():
    assert profile_access.is_allowed("anything")


def test_bound_identity_is_checked(checker, as_alice):
    assert profile_access.is_allowed("alice")
    assert not profile_access.is_allowed("bob")
    assert profile_access.filter_names(["alice", "bob"]) == ["alice"]
    with pytest.raises(HTTPException) as exc:
        profile_access.require("bob")
    assert exc.value.status_code == 403


def test_abstaining_checker_allows(checker):
    assert profile_access.is_allowed("bob")


def test_failing_checker_denies():
    def broken(identity, profile):
        raise RuntimeError("store down")

    profile_access.register_checker(broken)
    try:
        assert not profile_access.is_allowed("alice")
    finally:
        profile_access.unregister_checker(broken)


def test_ws_stamp_identity():
    assert profile_access.identity_from_ws_stamp(None) is None
    assert profile_access.identity_from_ws_stamp({"user_id": "u1", "provider": "p"}).user_id == "u1"


def test_login_gate_binds_the_session_for_the_request_only():
    from hermes_cli.dashboard_auth.middleware import _call_as

    seen = []

    async def call_next(_request):
        seen.append(profile_access.current_identity())
        return "response"

    session = Session("alice", "a@example.com", "Alice", "", "test", 0, "at", "rt")
    request = SimpleNamespace(state=SimpleNamespace())
    assert asyncio.run(_call_as(request, call_next, session)) == "response"
    assert request.state.session is session
    assert seen[0].user_id == "alice" and seen[0].email == "a@example.com"
    assert profile_access.current_identity() is None


def test_plugin_context_registers_from_the_launch_scope_only(tmp_path):
    manifest = PluginManifest(name="access", version="0.0.1", kind="backend")
    manager = PluginManager(scope_key=hermes_home_key())
    ctx = PluginContext(manifest=manifest, manager=manager)
    try:
        assert ctx.register_dashboard_profile_access("not callable") is None
        assert not profile_access.has_checkers()
        assert ctx.register_dashboard_profile_access(only_own) is not None
        manager.unload()  # a routine per-home teardown keeps the process-global checker
        assert profile_access.has_checkers()

        profile_manager = PluginManager(scope_key=hermes_home_key(Path(manager.scope_key) / "profiles" / "bot"))
        profile_ctx = PluginContext(manifest=manifest, manager=profile_manager)
        assert profile_ctx.register_dashboard_profile_access(lambda identity, profile: False) is None
    finally:
        profile_access.unregister_checker(only_own)
    assert not profile_access.has_checkers()


def test_named_and_unnamed_profiles_are_checked(monkeypatch, checker, as_alice):
    from hermes_cli import profiles as profiles_mod
    from hermes_cli import web_server_profiles
    from hermes_constants import get_default_hermes_root, reset_hermes_home_override, set_hermes_home_override

    monkeypatch.setattr(profiles_mod, "profile_exists", lambda name: True)
    with pytest.raises(HTTPException) as exc:
        web_server_profiles._resolve_profile_dir("bob")
    assert exc.value.status_code == 403
    assert "bob" in exc.value.detail and "alice" not in exc.value.detail

    with pytest.raises(HTTPException):  # the launch home is "default", which alice may not use
        web_server_profiles.require_current_profile_access()
    token = set_hermes_home_override(str(get_default_hermes_root() / "profiles" / "alice"))
    try:  # a task-local override is the request's effective profile
        web_server_profiles.require_current_profile_access()
    finally:
        reset_hermes_home_override(token)


def test_gateway_authority_refuses_a_denied_profile(checker, as_alice):
    from gateway.session_controls import AuthorityConnection
    from hermes_constants import get_default_hermes_root

    def connection(name):
        conn = object.__new__(AuthorityConnection)
        conn.authority = SimpleNamespace(profile_id=str(get_default_hermes_root() / "profiles" / name))
        return conn

    assert connection("alice")._profile_access_allowed()
    assert not connection("bob")._profile_access_allowed()
