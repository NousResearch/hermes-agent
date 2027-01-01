"""On a multi-profile gateway each served profile's own ``group_sessions_per_user`` /
``thread_sessions_per_user`` decides its sessions.

The runner and its one ``SessionStore`` hold the launch profile's GatewayConfig, and every reader of
these two settings read that. A served profile's ``group_sessions_per_user: false`` was therefore
ignored: its groups were still split per participant (``agent:<p>:<platform>:group:<chat>:<user>``),
its messages carried no ``[sender]`` label, and the adapters it built were seeded with the launch
profile's values.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agent.secret_scope import set_multiplex_active
from gateway.config import GatewayConfig, Platform, PlatformConfig, load_gateway_config
from gateway.run import GatewayRunner, _profile_runtime_scope
from gateway.session import SessionSource, session_isolation_kwargs
from hermes_cli.plugins import discover_plugins

ROOM = "room-1"


def _source(user_id, user_name, *, profile="secondary", thread_id=None, platform=Platform.DISCORD):
    return SessionSource(platform=platform, chat_id=ROOM, chat_type="group", user_id=user_id,
                         user_name=user_name, thread_id=thread_id, profile=profile)


def _runner(served: GatewayConfig, launch: GatewayConfig | None = None) -> GatewayRunner:
    # The launch profile keeps the defaults: groups isolated per participant, threads shared.
    runner = GatewayRunner(launch or GatewayConfig(multiplex_profiles=True))
    runner._profile_configs = {"secondary": served}  # what serving a profile stores
    return runner


def _labeled(runner, source, text="hi"):
    return runner._prefix_inbound_sender_context(SimpleNamespace(channel_context=None, attachment_note=None), source, text)


class TestServedProfileSessions:

    def test_a_shared_group_is_one_session_with_labeled_senders(self):
        runner = _runner(GatewayConfig(group_sessions_per_user=False))
        alice, bob = _source("u1", "Alice"), _source("u2", "Bob")
        assert {runner._session_key_for_source(s) for s in (alice, bob)} == {
            f"agent:secondary:discord:group:{ROOM}"}
        assert _labeled(runner, bob) == "[Bob] hi"

    def test_the_launch_profile_keeps_its_own_setting(self):
        runner = _runner(GatewayConfig(group_sessions_per_user=False))
        alice = _source("u1", "Alice", profile=None)
        assert runner._session_key_for_source(alice).endswith(f":{ROOM}:u1")
        assert _labeled(runner, alice) == "hi"

    def test_the_served_profiles_thread_setting_applies(self):
        runner = _runner(GatewayConfig(thread_sessions_per_user=True))
        assert runner._session_key_for_source(_source("u1", "Alice", thread_id="t1")).endswith(":t1:u1")

    def test_a_single_profile_gateway_reads_only_its_own_config(self):
        runner = _runner(GatewayConfig(group_sessions_per_user=False), launch=GatewayConfig())
        assert runner._session_key_for_source(_source("u1", "Alice")).endswith(f":{ROOM}:u1")


class TestServedProfileAdapters:
    """A secondary's adapters key sessions themselves (busy guard, batching) from ``extra``."""

    async def _start(self, monkeypatch, tmp_path, served, runner=None):
        if runner is None:
            runner = GatewayRunner.__new__(GatewayRunner)
            runner.config = GatewayConfig(multiplex_profiles=True)
            runner._profile_adapters = {}
            runner.adapters = {}
        monkeypatch.setattr("gateway.config.load_gateway_config", lambda **_: served)
        created = {}

        def fake_create(platform, platform_config):
            created[platform] = SimpleNamespace(token=platform_config.token, config=platform_config)
            return created[platform]

        monkeypatch.setattr(runner, "_create_adapter", fake_create)
        monkeypatch.setattr(runner, "_wire_adapter_handlers", lambda *a, **k: None)
        monkeypatch.setattr(runner, "_bind_voice_input_callback", lambda *a, **k: None)
        monkeypatch.setattr(runner, "_sync_voice_mode_state_to_adapter", lambda *a, **k: None)
        monkeypatch.setattr(runner, "_connect_initial_adapter_with_timeout", AsyncMock(return_value=True))
        await runner._start_one_profile_adapters("secondary", str(tmp_path / "secondary"), {})
        self.runner = runner
        return created[Platform.TELEGRAM].config.extra if created else None

    @pytest.mark.asyncio
    async def test_a_secondary_adapter_is_seeded_with_its_profiles_setting(self, monkeypatch, tmp_path):
        served = GatewayConfig(multiplex_profiles=True, group_sessions_per_user=False)
        served.platforms = {Platform.TELEGRAM: PlatformConfig(enabled=True, token="t")}
        extra = await self._start(monkeypatch, tmp_path, served)
        assert extra["group_sessions_per_user"] is False and extra["thread_sessions_per_user"] is False

    @pytest.mark.asyncio
    async def test_a_platform_level_value_still_wins(self, monkeypatch, tmp_path):
        served = GatewayConfig(multiplex_profiles=True, group_sessions_per_user=False)
        served.platforms = {Platform.TELEGRAM: PlatformConfig(
            enabled=True, token="t", extra={"group_sessions_per_user": True})}
        extra = await self._start(monkeypatch, tmp_path, served)
        assert extra["group_sessions_per_user"] is True

    @pytest.mark.asyncio
    async def test_an_edit_while_running_applies_from_the_next_start(self, monkeypatch, tmp_path):
        # The running adapters keep the values they were built with, so the session keys must too.
        served = GatewayConfig(multiplex_profiles=True, group_sessions_per_user=False)
        served.platforms = {Platform.TELEGRAM: PlatformConfig(enabled=True, token="t")}
        await self._start(monkeypatch, tmp_path, served)
        monkeypatch.setattr(self.runner, "_retire_stale_profile_platforms", AsyncMock())
        edited = GatewayConfig(multiplex_profiles=True, group_sessions_per_user=True)
        edited.platforms = {Platform.TELEGRAM: PlatformConfig(enabled=True, token="t")}
        await self._start(monkeypatch, tmp_path, edited, runner=self.runner)
        source = _source("u1", "Alice", platform=Platform.TELEGRAM)
        assert session_isolation_kwargs(self.runner.config, source, self.runner._served_profile_config)[
            "group_sessions_per_user"] is False


# ---------------------------------------------------------------------------
# Real config.yaml files: the secondary's top-level key reaches its sessions
# ---------------------------------------------------------------------------

@pytest.fixture
def homes(tmp_path, monkeypatch):
    discover_plugins()
    launch = tmp_path / "launch"
    secondary = launch / "profiles" / "secondary"
    secondary.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    yield launch, secondary
    set_multiplex_active(False)


@contextlib.contextmanager
def _secondary_scope(home):
    set_multiplex_active(True)
    try:
        with _profile_runtime_scope(home, prepared_secret_scope={}):
            yield
    finally:
        set_multiplex_active(False)


def test_the_secondary_config_yaml_reaches_its_session_keys(homes):
    launch, secondary = homes
    (launch / "config.yaml").write_text("gateway:\n  multiplex_profiles: true\n", encoding="utf-8")
    (secondary / "config.yaml").write_text("group_sessions_per_user: false\n", encoding="utf-8")
    launch_cfg = load_gateway_config()
    with _secondary_scope(secondary):
        served_cfg = load_gateway_config()
    runner = _runner(served_cfg, launch=launch_cfg)
    keys = {runner._session_key_for_source(_source(u, u)) for u in ("u1", "u2")}
    assert keys == {f"agent:secondary:discord:group:{ROOM}"}
