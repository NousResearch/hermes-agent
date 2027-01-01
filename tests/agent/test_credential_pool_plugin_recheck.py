"""A signed-out login of an external-process provider that was signed in again outside Hermes rejoins rotation.

The failure this guards: a daily cron job on a profile whose only Claude Code login had gone signed out kept failing
"Every login in this profile's ... credential pool is signed out" after the login was fixed with ``claude auth login``,
until someone ran ``hermes auth reset`` by hand.
"""
from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import pytest

import agent.credential_pool_plugin as pool_plugin
import hermes_cli.auth
import hermes_cli.auth_plugin_providers
import providers
from agent.acp_client import ACPClient
from agent.credential_pool import load_pool
from hermes_cli.auth_constants import AuthError
from providers import ExternalProcess, ModelProvider
from tests.waiting import async_wait_until

PROVIDER = "test-recheck-logins"
CLI = ModelProvider(PROVIDER, ExternalProcess("synthetic-cli", client=lambda **options: ACPClient(base_url="acp://fake")))


@pytest.fixture
def profile(request, monkeypatch):
    """A registered external-process provider; each test sets its ``recheck_signed_out`` hook."""
    CLI.register()
    request.addfinalizer(lambda: (
        providers._REGISTRY.pop(PROVIDER, None),
        hermes_cli.auth.PROVIDER_REGISTRY.pop(PROVIDER, None),
        hermes_cli.auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(PROVIDER),
    ))
    monkeypatch.setattr(pool_plugin, "_LAST_RECHECK", {}, raising=False)
    return providers.get_provider_profile(PROVIDER)


def _signed_out_login(folder: Path) -> str:
    login = CLI.logins()
    row = login.add(f"dir:{folder}", label="main", kind="config_dir", login_dir=str(folder))
    login.sign_out(row.id, "login expired")
    return row.id


def _state() -> str:
    return CLI.logins().logins()[0].state


def test_a_login_signed_in_again_serves_every_waiting_resolution(profile, tmp_path, monkeypatch):
    """Two jobs start together: the second must not refuse while the first one's check is still running."""
    _signed_out_login(tmp_path)
    checking, second_loaded = threading.Event(), threading.Event()
    asked = []

    def signed_in(entry):
        asked.append(entry.access_token)
        checking.set()
        assert second_loaded.wait(10)
        return True

    monkeypatch.setattr(profile, "recheck_signed_out", signed_in, raising=False)

    def load(provider):
        pool = load_pool(provider)
        if threading.current_thread().name == "second":
            second_loaded.set()  # it holds a snapshot in which the login is still signed out
        return pool

    monkeypatch.setattr("agent.credential_pool.load_pool", load)
    served = {}

    def resolve():
        try:
            served[threading.current_thread().name] = pool_plugin.external_process_login(PROVIDER, mode="select").api_key
        except AuthError as exc:
            served[threading.current_thread().name] = exc.code

    first, second = (threading.Thread(target=resolve, name=name) for name in ("first", "second"))
    first.start()
    checking.wait(10)
    second.start()
    first.join(20)
    second.join(20)

    assert served == {"first": f"dir:{tmp_path}", "second": f"dir:{tmp_path}"}
    assert asked == [f"dir:{tmp_path}"]
    assert _state() != "signed_out"  # saved, so the next process serves it too


def test_a_login_still_signed_out_is_refused_and_checked_once_per_profile(profile, tmp_path, monkeypatch):
    """The check starts the CLI, so it is throttled; one profile's check never throttles another's same-id row, and
    a read-only lookup never runs it."""
    asked = []

    def broken_or_out(entry):
        asked.append(entry.id)
        if len(asked) == 1:
            raise RuntimeError("the CLI is not installed")
        return False

    monkeypatch.setattr(profile, "recheck_signed_out", broken_or_out, raising=False)
    monkeypatch.setattr("uuid.UUID.hex", property(lambda self: "abcdef" + "0" * 26))
    for name in ("default", "ops"):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / name))
        assert _signed_out_login(tmp_path / name) == "abcdef"
        assert pool_plugin.external_process_pool_key(PROVIDER) is None
        for _ in range(2):
            with pytest.raises(AuthError) as refused:
                pool_plugin.external_process_login(PROVIDER, mode="select")
            assert refused.value.code == "pool_signed_out"
        assert _state() == "signed_out"
    assert asked == ["abcdef", "abcdef"]


def test_a_lookup_on_the_event_loop_never_waits_for_the_check(profile, tmp_path, monkeypatch):
    """The gateway resolves logins on its loop: waiting there would freeze every chat. It refuses once, then serves."""
    _signed_out_login(tmp_path)
    release, checkers = threading.Event(), []

    def signed_in(entry):
        checkers.append(threading.current_thread())
        return release.wait(10)

    monkeypatch.setattr(profile, "recheck_signed_out", signed_in, raising=False)

    async def handler():
        with pytest.raises(AuthError):  # returns although the check cannot finish yet
            pool_plugin.external_process_login(PROVIDER, mode="select")
        assert not release.is_set()
        release.set()
        await async_wait_until(lambda: checkers and not checkers[0].is_alive(), timeout=10)
        return pool_plugin.external_process_login(PROVIDER, mode="select").api_key

    assert asyncio.run(asyncio.wait_for(handler(), 20)) == f"dir:{tmp_path}"
    assert checkers[0] is not threading.main_thread()
