"""Phase 3: secondary-profile adapter registry + same-token conflict detection."""
import logging
import asyncio
import threading
import time
import types
from contextlib import contextmanager, suppress
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

import gateway.run as gateway_run
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.helpers import MessageDeduplicator
from gateway.run import GatewayRunner
from gateway.status import flush_runtime_status


class _FakeAdapter:
    def __init__(self, token=None, config=None):
        self.token = token
        self.config = config


class TestCredentialFingerprint:
    def test_none_without_token(self):
        assert GatewayRunner._adapter_credential_fingerprint(_FakeAdapter()) is None

    def test_claims_never_raise(self):
        """Unserve and a fatal teardown compute claims after the adapter left the map: a lone surrogate in a
        token, or a non-finite port int() cannot take, must not raise there. Valid tokens hash as before."""
        import hashlib

        valid, odd = _FakeAdapter("tok"), _FakeAdapter("tok\ud800")
        assert GatewayRunner._adapter_credential_fingerprint(valid) == hashlib.sha256(b"hermes-mux:tok").hexdigest()[:16]
        assert GatewayRunner._adapter_credential_fingerprint(odd)
        photon = types.SimpleNamespace(_sidecar_bind="0.0.0.0", _sidecar_port=float("inf"))
        assert GatewayRunner._adapter_listener_claim(Platform("photon"), photon) is None


    def test_reads_photon_project_secret(self):
        class _PhotonAdapter:
            def __init__(self, secret):
                self._project_secret = secret

        fp1 = GatewayRunner._adapter_credential_fingerprint(
            _PhotonAdapter("shared-project-secret")
        )
        fp2 = GatewayRunner._adapter_credential_fingerprint(
            _PhotonAdapter("shared-project-secret")
        )

        assert fp1 == fp2
        assert fp1 is not None
        assert "shared-project-secret" not in fp1

    def test_reads_feishu_app_id(self):
        """Feishu/Lark authenticates via app_id/app_secret, not a token.

        Without _app_id in the fingerprint attribute list, every Feishu
        adapter in a multiplexed gateway returns None here and the
        same-credential conflict check is silently skipped — N profiles
        spawn WebSocket clients against the same app, which evict each
        other in a 1000 bye loop until all go offline.
        """
        class _FeishuAdapter:
            def __init__(self):
                self._app_id = "cli_a1b2c3"
                self._app_secret = "top-secret"

        fp1 = GatewayRunner._adapter_credential_fingerprint(_FeishuAdapter())
        fp2 = GatewayRunner._adapter_credential_fingerprint(_FeishuAdapter())

        assert fp1 is not None
        assert fp1 == fp2  # same app -> same fingerprint -> conflict detected
        assert "cli_a1b2c3" not in fp1  # log-safe, never the raw credential

    def test_distinct_feishu_app_ids_distinct_fp(self):
        class _FeishuAdapter:
            def __init__(self, app_id):
                self._app_id = app_id
                self._app_secret = "s"

        fp_a = GatewayRunner._adapter_credential_fingerprint(_FeishuAdapter("app-A"))
        fp_b = GatewayRunner._adapter_credential_fingerprint(_FeishuAdapter("app-B"))

        assert fp_a is not None and fp_b is not None
        assert fp_a != fp_b

    @pytest.mark.parametrize("attr", ["_client_id", "_bot_id"])
    def test_reads_app_style_ids_teams_wecom(self, attr):
        """Teams (_client_id) and WeCom (_bot_id) are the same class as Feishu:
        id/secret pairs, no token — cloned profiles must collide."""
        a = types.SimpleNamespace(**{attr: "app-1"})
        b = types.SimpleNamespace(**{attr: "app-1"})
        c = types.SimpleNamespace(**{attr: "app-2"})
        fp = GatewayRunner._adapter_credential_fingerprint
        assert fp(a) is not None and fp(a) == fp(b)
        assert fp(a) != fp(c)
        assert "app-1" not in fp(a)

    def test_reads_config_token(self):
        """Adapters like Discord store token on `config`, not on self.

        Without the config-token fallback, every Discord adapter in a
        multiplexed gateway returns None here and the same-token conflict
        check is silently skipped — N adapters start polling the same bot
        token and race on every inbound message.
        """
        class _Config:
            token = "discord-bot-token"
        class _ConfigBackedAdapter:
            config = _Config()
        fp = GatewayRunner._adapter_credential_fingerprint(_ConfigBackedAdapter())
        assert fp is not None
        assert "discord-bot-token" not in fp
        assert len(fp) == 16

    def test_distinct_config_tokens_distinct_fp(self):
        class _CfgA:
            token = "tok-A"
        class _CfgB:
            token = "tok-B"
        class _A:
            config = _CfgA()
        class _B:
            config = _CfgB()
        a = GatewayRunner._adapter_credential_fingerprint(_A())
        b = GatewayRunner._adapter_credential_fingerprint(_B())
        assert a is not None and b is not None
        assert a != b

    def test_reads_adapter_declared_credential_identity(self):
        """Email-like adapters keep their credential under attribute names the guard never
        probes (_address/_password), so the adapter declares its exclusive resource via
        credential_identity; without it two profiles polled one mailbox with no refusal,
        doctor finding or status line (#134662)."""
        import uuid

        class _EmailLike:
            def __init__(self, address):
                self._address = address
                # the guard must key on the address, not the password
                self._password = uuid.uuid4().hex

            def credential_identity(self):
                return self._address

        fp1 = GatewayRunner._adapter_credential_fingerprint(
            _EmailLike("user@example.com")
        )
        fp2 = GatewayRunner._adapter_credential_fingerprint(
            _EmailLike("user@example.com")
        )
        fp_other = GatewayRunner._adapter_credential_fingerprint(
            _EmailLike("other@example.com")
        )

        assert fp1 is not None and fp1 == fp2  # same mailbox -> conflict detected
        assert fp1 != fp_other
        assert "user@example.com" not in fp1  # log-safe, never the raw identity
        assert GatewayRunner._adapter_credential_fingerprint(_EmailLike("  ")) is None

    def test_declared_identity_none_falls_back_to_probed_attributes(self):
        """A declared-but-empty identity must not mask a credential the probed names see."""

        class _TokenedWithIdentity:
            def __init__(self):
                self.token = "discord-bot-token"

            def credential_identity(self):
                return None

        fp = GatewayRunner._adapter_credential_fingerprint(_TokenedWithIdentity())
        assert fp is not None and "discord-bot-token" not in fp

    def test_real_email_adapter_declares_its_mailbox(self):
        """The real EmailAdapter against the guard: its mailbox is only visible through the
        credential_identity it now declares (#134662)."""
        import os
        import uuid
        from unittest.mock import patch

        from gateway.config import PlatformConfig
        from plugins.platforms.email.adapter import EmailAdapter

        with patch.dict(
            os.environ,
            {
                "EMAIL_ADDRESS": "user@example.com",
                "EMAIL_PASSWORD": uuid.uuid4().hex,
                "EMAIL_IMAP_HOST": "imap.example.com",
                "EMAIL_SMTP_HOST": "smtp.example.com",
            },
        ):
            fp1 = GatewayRunner._adapter_credential_fingerprint(
                EmailAdapter(PlatformConfig(enabled=True))
            )
            fp2 = GatewayRunner._adapter_credential_fingerprint(
                EmailAdapter(PlatformConfig(enabled=True))
            )

        assert fp1 is not None and fp1 == fp2
        assert "user@example.com" not in fp1

    def test_real_email_adapter_identity_is_case_insensitive(self):
        """User@X.com and user@x.com are one inbox — mail providers treat the domain
        (and in practice the local part) as case-insensitive — so their fingerprints
        must collide or two profiles double-poll the same mailbox (#134662)."""
        import os
        import uuid
        from unittest.mock import patch

        from gateway.config import PlatformConfig
        from plugins.platforms.email.adapter import EmailAdapter

        def _fp(address: str):
            with patch.dict(
                os.environ,
                {
                    "EMAIL_ADDRESS": address,
                    "EMAIL_PASSWORD": uuid.uuid4().hex,
                    "EMAIL_IMAP_HOST": "imap.example.com",
                    "EMAIL_SMTP_HOST": "smtp.example.com",
                },
            ):
                return GatewayRunner._adapter_credential_fingerprint(
                    EmailAdapter(PlatformConfig(enabled=True))
                )

        assert _fp("User@Example.Com") == _fp("user@example.com")


class TestProfileMessageHandler:
    @pytest.mark.asyncio
    async def test_stamps_profile_on_unstamped_source(self):
        runner = GatewayRunner.__new__(GatewayRunner)
        seen = {}

        async def _fake_handle(event):
            seen["profile"] = event.source.profile
            return "ok"

        runner._handle_message = _fake_handle
        handler = runner._make_profile_message_handler("coder")

        class _Src:
            profile = None

        class _Evt:
            source = _Src()

        result = await handler(_Evt())
        assert result == "ok"
        assert seen["profile"] == "coder"


class TestProfileRuntimeStatus:
    def test_base_adapter_uses_namespaced_platform_key(self, monkeypatch):
        from gateway.platforms.base import BasePlatformAdapter

        class _ConcreteAdapter(BasePlatformAdapter):
            async def connect(self):
                return True

            async def disconnect(self):
                return None

            async def send(self, *_args, **_kwargs):
                return None

            async def get_chat_info(self, *_args, **_kwargs):
                return None

        adapter = _ConcreteAdapter.__new__(_ConcreteAdapter)
        adapter.platform = Platform.DISCORD
        adapter._runtime_status_platform_key = "reviewer:discord"
        writes = []
        monkeypatch.setattr(
            "gateway.status.publish_runtime_status",
            lambda **kwargs: writes.append(kwargs),
        )

        adapter._write_runtime_status_safe("fatal", platform_state="fatal")

        assert writes == [
            {"platform": "reviewer:discord", "platform_state": "fatal"}
        ]


class _SecondaryRecoveryAdapter:
    platform = Platform.DISCORD

    def __init__(self, *, retryable=True):
        self.fatal_error_retryable = retryable
        self.fatal_error_code = "transport_stale" if retryable else "auth_failed"
        self.fatal_error_message = "Gateway transport stale"
        self.connected = False
        self.disconnected = False
        self._dedup = MessageDeduplicator()

    async def disconnect(self):
        self.disconnected = True

    def set_message_handler(self, handler):
        self.message_handler = handler

    def set_fatal_error_handler(self, handler):
        self.fatal_error_handler = handler

    def set_session_store(self, store):
        self.session_store = store

    def set_busy_session_handler(self, handler):
        self.busy_session_handler = handler

    def set_topic_recovery_fn(self, handler):
        self.topic_recovery_fn = handler

    def set_authorization_check(self, handler):
        self.authorization_check = handler

    def set_platform_event_handler(self, handler):
        self.platform_event_handler = handler


def _secondary_recovery_runner(*, running=True):
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(multiplex_profiles=True)
    runner._running = running
    runner.adapters = {}
    runner._profile_adapters = {}
    runner._profile_failed_platforms = {}
    runner._background_tasks = set()
    runner.session_store = object()
    runner._handle_active_session_busy_message = object()
    runner._recover_telegram_topic_thread_id = object()
    runner._busy_text_mode = "queue"
    runner._make_adapter_auth_check = lambda platform, profile_name=None: object()
    runner._adapter_disconnect_timeout_secs = lambda: 0
    runner._sync_voice_mode_state_to_adapter = lambda adapter: None
    runner._redeliver_failed_obligations_for_platform = AsyncMock(return_value=0)
    return runner


def _install_secondary_reconnect_context(
    monkeypatch, runner, adapter, scoped_homes=None, hydration_flags=None
):
    @contextmanager
    def fake_scope(profile_home, *, hydrate_secrets=True):
        if scoped_homes is not None:
            scoped_homes.append(Path(profile_home))
        if hydration_flags is not None:
            hydration_flags.append(hydrate_secrets)
        yield

    monkeypatch.setattr(gateway_run, "_profile_runtime_scope", fake_scope)
    monkeypatch.setattr(
        "hermes_cli.profiles.get_profile_dir", lambda name: Path("/profiles") / name
    )
    monkeypatch.setattr(
        "gateway.config.load_gateway_config",
        lambda: GatewayConfig(
            multiplex_profiles=True,
            platforms={
                Platform.DISCORD: PlatformConfig(
                    enabled=True, token="profile-token"
                )
            },
        ),
    )
    monkeypatch.setattr(runner, "_create_adapter", lambda platform, config: adapter)


def _stub_secondary_start(monkeypatch, runner):
    async def connect(adapter, platform):
        return True

    monkeypatch.setattr("hermes_cli.env_loader.hydrate_profile_secret_sources", lambda h: {})
    monkeypatch.setattr(gateway_run, "_load_gateway_config", dict)
    monkeypatch.setattr(runner, "_snapshot_profile_busy_modes", lambda *a, **k: None)
    monkeypatch.setattr("hermes_cli.plugins.discover_plugins", lambda: None)
    monkeypatch.setattr(runner, "_connect_initial_adapter_with_timeout", connect)


class TestSecondaryProfileFatalRecovery:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("entry", ["startup", "reconnect"])
    async def test_secondary_hydrates_secrets_off_the_event_loop(self, monkeypatch, entry):
        """#99519 class: both secondary entry points (initial start + reconnect)
        hydrate external secret sources in a worker thread, exactly once, and
        enter the runtime scope with hydration disabled."""
        runner = _secondary_recovery_runner()
        replacement = _SecondaryRecoveryAdapter()
        hydration_flags = []
        _install_secondary_reconnect_context(
            monkeypatch, runner, replacement, hydration_flags=hydration_flags
        )
        loop_thread_id = threading.get_ident()
        hydration_started = threading.Event()
        hydration_finished = threading.Event()
        hydration_thread_ids = []
        stop_ticker = asyncio.Event()
        ticks_during_hydration = 0

        def slow_hydrate(profile_home):
            hydration_thread_ids.append(threading.get_ident())
            hydration_started.set()
            time.sleep(0.05)
            hydration_finished.set()

        async def ticker():
            nonlocal ticks_during_hydration
            while not stop_ticker.is_set():
                if hydration_started.is_set() and not hydration_finished.is_set():
                    ticks_during_hydration += 1
                await asyncio.sleep(0)

        async def connect(adapter, platform, **_kwargs):
            assert adapter is replacement
            assert platform is Platform.DISCORD
            return True

        monkeypatch.setattr(
            "hermes_cli.env_loader.hydrate_profile_secret_sources", slow_hydrate
        )
        monkeypatch.setattr(runner, "_connect_adapter_with_timeout", connect)
        monkeypatch.setattr(runner, "_connect_initial_adapter_with_timeout", connect)
        monkeypatch.setattr(gateway_run, "_load_gateway_config", dict)
        monkeypatch.setattr(runner, "_snapshot_profile_busy_modes", lambda *a, **k: None)
        monkeypatch.setattr("hermes_cli.plugins.discover_plugins", lambda: None)
        if entry == "startup":
            coro = runner._start_one_profile_adapters(
                "reviewer", Path("/profiles/reviewer"), {}
            )
        else:
            coro = runner._run_secondary_profile_reconnect("reviewer", Platform.DISCORD)
        ticker_task = asyncio.create_task(ticker())
        work = asyncio.create_task(coro)
        try:
            assert await asyncio.to_thread(hydration_started.wait, 1.0)
            await work
        finally:
            stop_ticker.set()
            await ticker_task

        assert len(hydration_thread_ids) == 1
        assert hydration_thread_ids[0] != loop_thread_id
        assert ticks_during_hydration > 0
        assert hydration_flags and set(hydration_flags) == {False}
        assert runner._profile_adapters["reviewer"][Platform.DISCORD] is replacement

    @pytest.mark.asyncio
    async def test_secondary_initial_connect_syncs_voice_mode_state(self, monkeypatch):
        """#84872: a secondary bot gets its persisted /voice state at INITIAL
        connect, not only on reconnect."""
        runner = _secondary_recovery_runner()
        adapter = _SecondaryRecoveryAdapter()
        _install_secondary_reconnect_context(monkeypatch, runner, adapter)
        synced = []
        runner._sync_voice_mode_state_to_adapter = synced.append
        monkeypatch.setattr("hermes_cli.env_loader.hydrate_profile_secret_sources", lambda h: {})
        monkeypatch.setattr(gateway_run, "_load_gateway_config", dict)
        monkeypatch.setattr(runner, "_snapshot_profile_busy_modes", lambda *a, **k: None)
        monkeypatch.setattr("hermes_cli.plugins.discover_plugins", lambda: None)

        async def connect(a, platform):
            return True

        monkeypatch.setattr(runner, "_connect_initial_adapter_with_timeout", connect)
        assert await runner._start_one_profile_adapters("reviewer", Path("/profiles/reviewer"), {}) == 1
        assert synced == [adapter]

    @pytest.mark.asyncio
    async def test_retryable_secondary_fatal_reconnects_with_its_profile_scope(
        self, monkeypatch
    ):
        runner = _secondary_recovery_runner()
        stale = _SecondaryRecoveryAdapter()
        replacement = _SecondaryRecoveryAdapter()
        runner._profile_adapters["reviewer"] = {Platform.DISCORD: stale}
        scoped_homes: list[Path] = []
        _install_secondary_reconnect_context(
            monkeypatch, runner, replacement, scoped_homes
        )

        async def connect(adapter, platform, *, is_reconnect=False):
            assert adapter is replacement
            assert platform is Platform.DISCORD
            assert is_reconnect is True
            replacement.connected = True
            return True

        monkeypatch.setattr(runner, "_connect_adapter_with_timeout", connect)
        redelivery_homes = []

        async def redeliver(platform, *, profile=None):
            from hermes_constants import get_hermes_home

            redelivery_homes.append(Path(get_hermes_home()))
            return 0

        runner._redeliver_failed_obligations_for_platform.side_effect = redeliver
        await runner._handle_profile_adapter_fatal_error(
            "reviewer", Platform.DISCORD, stale
        )

        assert stale.disconnected is True
        assert Platform.DISCORD not in runner._profile_adapters["reviewer"]
        tasks = list(runner._background_tasks)
        assert len(tasks) == 1
        await tasks[0]
        assert runner._profile_adapters["reviewer"][Platform.DISCORD] is replacement
        runner._redeliver_failed_obligations_for_platform.assert_awaited_once_with(
            Platform.DISCORD, profile="reviewer"
        )
        assert scoped_homes
        assert all(path == Path("/profiles/reviewer") for path in scoped_homes)
        assert redelivery_homes
        assert all(path != Path("/profiles/reviewer") for path in redelivery_homes)


    @pytest.mark.asyncio
    async def test_dropped_bot_is_never_swapped_for_the_primary(self, monkeypatch):
        """A routed profile whose own bot dropped (disconnect pending, then no reconnect for a dead
        credential) is still that bot's owner: its notices must not resolve the primary bot."""
        from gateway.profile_routing import ProfileRoute
        runner = _secondary_recovery_runner()
        runner._adapter_disconnect_timeout_secs = lambda: 5
        primary = object()
        runner.adapters = {Platform.DISCORD: primary}
        runner.config.profile_routes = [ProfileRoute("r", "discord", "reviewer", chat_id="C1")]
        monkeypatch.setattr(gateway_run, "_multiplex_profile_homes",
                            lambda config: [("reviewer", Path("/profiles/reviewer"))])
        stale = _SecondaryRecoveryAdapter(retryable=False)
        _install_secondary_reconnect_context(monkeypatch, runner, stale)
        _stub_secondary_start(monkeypatch, runner)
        assert await runner._start_one_profile_adapters("reviewer", Path("/profiles/reviewer"), {}) == 1
        runner._profile_adapters["reviewer"][Platform.LOCAL] = object()
        disconnecting, release = asyncio.Event(), asyncio.Event()

        async def disconnect():
            disconnecting.set()
            await release.wait()

        stale.disconnect = disconnect
        handler = asyncio.create_task(
            runner._handle_profile_adapter_fatal_error("reviewer", Platform.DISCORD, stale))
        await asyncio.wait_for(disconnecting.wait(), 5)
        assert runner._adapters_for_profile("reviewer").get(Platform.DISCORD) is None
        release.set()
        await handler
        assert not runner._background_tasks
        assert runner._adapters_for_profile("reviewer").get(Platform.DISCORD) is None

    @pytest.mark.asyncio
    async def test_secondary_reconnect_keeps_inbound_dedup(self, monkeypatch):
        """A secondary profile's rebuilt adapter still drops an inbound ID the stale one admitted."""
        runner = _secondary_recovery_runner()
        stale, replacement = _SecondaryRecoveryAdapter(), _SecondaryRecoveryAdapter()
        runner._profile_adapters["reviewer"] = {Platform.DISCORD: stale}
        _install_secondary_reconnect_context(monkeypatch, runner, replacement)
        monkeypatch.setattr(runner, "_connect_adapter_with_timeout", AsyncMock(return_value=True))
        assert stale._dedup.is_duplicate("m1") is False

        await runner._handle_profile_adapter_fatal_error("reviewer", Platform.DISCORD, stale)
        await asyncio.gather(*runner._background_tasks)

        assert runner._profile_adapters["reviewer"][Platform.DISCORD] is replacement
        assert replacement._dedup.is_duplicate("m1") is True
        assert replacement._dedup.is_duplicate("m2") is False

    @pytest.mark.asyncio
    async def test_fatal_during_post_reconnect_replay_queues_a_new_reconnect(self, monkeypatch):
        """A reconnected secondary that dies while its reconnect still replays gets a new reconnect (#166987)."""
        runner = _secondary_recovery_runner()
        stale, first, second = (_SecondaryRecoveryAdapter() for _ in range(3))
        runner._profile_adapters["reviewer"] = {Platform.DISCORD: stale}
        _install_secondary_reconnect_context(monkeypatch, runner, first)
        builds = iter([first, second])
        monkeypatch.setattr(runner, "_create_adapter", lambda platform, config: next(builds))
        monkeypatch.setattr(runner, "_connect_adapter_with_timeout", AsyncMock(return_value=True))
        replaying, release = asyncio.Event(), asyncio.Event()

        async def redeliver(platform, *, profile=None):
            replaying.set()
            await release.wait()

        runner._redeliver_failed_obligations_for_platform.side_effect = redeliver
        await runner._handle_profile_adapter_fatal_error("reviewer", Platform.DISCORD, stale)
        await asyncio.wait_for(replaying.wait(), 5)
        await runner._handle_profile_adapter_fatal_error("reviewer", Platform.DISCORD, first)
        release.set()
        await asyncio.wait_for(asyncio.gather(*runner._background_tasks), 5)

        assert first.disconnected is True
        assert runner._profile_adapters["reviewer"].get(Platform.DISCORD) is second

    @pytest.mark.asyncio
    @pytest.mark.parametrize("connect_result", [True, False], ids=["success", "failure"])
    async def test_secondary_reconnect_does_not_publish_after_shutdown(
        self, monkeypatch, connect_result
    ):
        runner = _secondary_recovery_runner()
        runner._profile_failed_platforms["reviewer"] = {}
        replacement = _SecondaryRecoveryAdapter()
        _install_secondary_reconnect_context(monkeypatch, runner, replacement)
        connect_started = asyncio.Event()
        release_connect = asyncio.Event()

        async def connect(adapter, platform, *, is_reconnect=False):
            connect_started.set()
            await release_connect.wait()
            return connect_result

        monkeypatch.setattr(runner, "_connect_adapter_with_timeout", connect)
        task = asyncio.create_task(
            runner._run_secondary_profile_reconnect("reviewer", Platform.DISCORD)
        )
        runner._profile_failed_platforms["reviewer"][Platform.DISCORD] = task
        await connect_started.wait()
        runner._running = False
        release_connect.set()
        await asyncio.wait_for(task, timeout=0.2)

        assert runner._profile_adapters == {}
        assert replacement.disconnected is True
        assert runner._profile_failed_platforms == {}


class TestSecondaryStartupFailureRecovery:
    """Cold-start connect failures must reach the same reconnect slot as
    mid-run fatals — one unlucky connect window must not kill the platform
    for the life of the process."""

    @pytest.mark.asyncio
    async def test_retryable_initial_failure_schedules_reconnect(
        self, monkeypatch
    ):
        runner = _secondary_recovery_runner()
        failed = _SecondaryRecoveryAdapter()
        replacement = _SecondaryRecoveryAdapter()
        scoped_homes: list[Path] = []
        _install_secondary_reconnect_context(
            monkeypatch, runner, replacement, scoped_homes
        )

        # Startup creates `failed`; the reconnect runner creates `replacement`.
        created = [failed, replacement]
        monkeypatch.setattr(
            runner, "_create_adapter", lambda platform, config: created.pop(0)
        )

        async def fail_initial_connect(adapter, platform):
            return False

        monkeypatch.setattr(
            runner, "_connect_initial_adapter_with_timeout", fail_initial_connect
        )

        async def reconnect_ok(adapter, platform, *, is_reconnect=False):
            assert is_reconnect is True
            assert adapter is replacement
            return True

        monkeypatch.setattr(runner, "_connect_adapter_with_timeout", reconnect_ok)

        connected = await runner._start_one_profile_adapters(
            "reviewer", "/tmp/reviewer", {}
        )

        assert connected == 0
        assert failed.disconnected is True
        assert Platform.DISCORD not in runner._profile_adapters.get(
            "reviewer", {}
        )
        bridge = list(runner._background_tasks)
        assert len(bridge) == 1
        # Drive the bridge to completion; it hands off (immediately when the
        # gateway is already running) to the regular reconnect task, which
        # publishes the replacement and clears its own slot.
        await asyncio.wait_for(bridge[0], timeout=0.5)
        # The reconnect runner hops to a worker thread for secret hydration,
        # so wait on a deadline rather than a fixed number of loop turns.
        deadline = time.monotonic() + 1.0
        while (
            runner._profile_adapters.get("reviewer", {}).get(Platform.DISCORD)
            is not replacement
            and time.monotonic() < deadline
        ):
            await asyncio.sleep(0.005)
        assert (
            runner._profile_adapters["reviewer"][Platform.DISCORD] is replacement
        )
        assert Platform.DISCORD not in runner._profile_failed_platforms.get(
            "reviewer", {}
        )
        # Reconnect must have re-entered the profile's own runtime scope.
        assert Path("/profiles/reviewer") in scoped_homes
        assert all(
            path in (Path("/tmp/reviewer"), Path("/profiles/reviewer"))
            for path in scoped_homes
        )

    @pytest.mark.asyncio
    async def test_raising_initial_connect_schedules_reconnect(
        self, monkeypatch
    ):
        runner = _secondary_recovery_runner()
        failed = _SecondaryRecoveryAdapter()
        replacement = _SecondaryRecoveryAdapter()
        _install_secondary_reconnect_context(monkeypatch, runner, replacement)

        created = [failed, replacement]
        monkeypatch.setattr(
            runner, "_create_adapter", lambda platform, config: created.pop(0)
        )

        async def explode(adapter, platform):
            raise TimeoutError("initial connect budget exhausted")

        monkeypatch.setattr(runner, "_connect_initial_adapter_with_timeout", explode)

        async def reconnect_ok(adapter, platform, *, is_reconnect=False):
            return True

        monkeypatch.setattr(runner, "_connect_adapter_with_timeout", reconnect_ok)

        connected = await runner._start_one_profile_adapters(
            "reviewer", "/tmp/reviewer", {}
        )

        assert connected == 0
        assert failed.disconnected is True
        bridge = list(runner._background_tasks)
        assert len(bridge) == 1
        await asyncio.wait_for(bridge[0], timeout=0.5)
        # The reconnect runner hops to a worker thread for secret hydration,
        # so wait on a deadline rather than a fixed number of loop turns.
        deadline = time.monotonic() + 1.0
        while (
            runner._profile_adapters.get("reviewer", {}).get(Platform.DISCORD)
            is not replacement
            and time.monotonic() < deadline
        ):
            await asyncio.sleep(0.005)
        assert (
            runner._profile_adapters["reviewer"][Platform.DISCORD] is replacement
        )
        assert Platform.DISCORD not in runner._profile_failed_platforms.get(
            "reviewer", {}
        )

    @pytest.mark.asyncio
    async def test_non_retryable_initial_failure_does_not_schedule(
        self, monkeypatch
    ):
        runner = _secondary_recovery_runner()
        failed = _SecondaryRecoveryAdapter(retryable=False)
        _install_secondary_reconnect_context(
            monkeypatch, runner, _SecondaryRecoveryAdapter()
        )
        monkeypatch.setattr(runner, "_create_adapter", lambda platform, config: failed)

        async def fail_initial_connect(adapter, platform):
            return False

        monkeypatch.setattr(
            runner, "_connect_initial_adapter_with_timeout", fail_initial_connect
        )

        connected = await runner._start_one_profile_adapters(
            "reviewer", "/tmp/reviewer", {}
        )

        assert connected == 0
        assert failed.disconnected is True
        assert runner._background_tasks == set()
        assert runner._profile_failed_platforms == {}

    @pytest.mark.asyncio
    async def test_token_lock_initial_failure_parks_fatal_not_retried(
        self, monkeypatch
    ):
        """Salvage of #83183 claim 2: a secondary whose token is held by a live
        foreign gateway (``{scope}_lock``, emitted retryable by
        ``_acquire_platform_lock``) is an ownership conflict — park it fatal
        like ``duplicate_credential`` instead of retry-storming the token."""
        runner = _secondary_recovery_runner()
        failed = _SecondaryRecoveryAdapter()
        failed.fatal_error_code = "discord-bot-token_lock"
        failed.fatal_error_message = "Discord bot token already in use (PID 4242)."
        _install_secondary_reconnect_context(
            monkeypatch, runner, _SecondaryRecoveryAdapter()
        )
        monkeypatch.setattr(runner, "_create_adapter", lambda platform, config: failed)
        statuses = []
        monkeypatch.setattr(
            runner,
            "_update_platform_runtime_status",
            lambda key, **kw: statuses.append((key, kw)),
        )

        async def fail_initial_connect(adapter, platform):
            return False

        monkeypatch.setattr(
            runner, "_connect_initial_adapter_with_timeout", fail_initial_connect
        )

        connected = await runner._start_one_profile_adapters(
            "reviewer", "/tmp/reviewer", {}
        )

        assert connected == 0
        assert failed.disconnected is True
        assert runner._background_tasks == set()
        assert runner._profile_failed_platforms == {}
        assert statuses == [
            (
                "reviewer:discord",
                {
                    "platform_state": "fatal",
                    "error_code": "discord-bot-token_lock",
                    "error_message": failed.fatal_error_message,
                },
            )
        ]

    @pytest.mark.asyncio
    async def test_token_lock_held_by_own_predecessor_stays_queued(self, monkeypatch, tmp_path, caplog):
        """#131875: after a restart the old gateway of the SAME home may still hold a secondary's
        bot-token lock while it drains. That holder exits on its own, so the real lock path's
        conflict keeps the secondary queued for reconnect instead of parking it fatal for good,
        and startup does not exit 78 over a primary conflict while that retry is pending."""
        from gateway.platforms.base import BasePlatformAdapter

        class _LockedDiscord(BasePlatformAdapter):
            def __init__(self):
                super().__init__(PlatformConfig(enabled=True, token="profile-token"), Platform.DISCORD)

            async def connect(self, *, is_reconnect: bool = False) -> bool:
                return self._acquire_platform_lock("discord-bot-token", "profile-token", "Discord bot token")

            async def disconnect(self) -> None:
                self._mark_disconnected()

            async def send(self, chat_id, content, reply_to=None, metadata=None):
                raise NotImplementedError

            async def get_chat_info(self, chat_id):
                return {"id": chat_id}

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setattr("gateway.status.acquire_scoped_lock", lambda scope, identity, metadata=None: (
            False, {"pid": 4242, "start_time": 1, "hermes_home": str(tmp_path), "profile": "reviewer"}))
        runner = _secondary_recovery_runner()
        failed = _LockedDiscord()
        _install_secondary_reconnect_context(monkeypatch, runner, _SecondaryRecoveryAdapter())
        monkeypatch.setattr(runner, "_create_adapter", lambda platform, config: failed)
        statuses = []
        monkeypatch.setattr(runner, "_update_platform_runtime_status", lambda key, **kw: statuses.append((key, kw)))

        async def initial_connect(adapter, platform):
            return await adapter.connect()

        monkeypatch.setattr(runner, "_connect_initial_adapter_with_timeout", initial_connect)

        connected = await runner._start_one_profile_adapters("reviewer", str(tmp_path / "reviewer"), {})

        assert connected == 0
        assert failed.fatal_error_code == "discord-bot-token_lock"
        assert not any(kw.get("platform_state") == "fatal" for _key, kw in statuses)
        bridge = list(runner._background_tasks)
        assert len(bridge) == 1
        # Even when the primary's own platform lost to a FOREIGN holder (the exit-78 case), the
        # queued secondary keeps the gateway up so the bridge can hand off once it runs.
        runner._startup_ownership_conflict = True
        assert runner._start_handle_no_connections(0, 2, [], ["telegram: held by 'other'"]) is False
        assert getattr(runner, "_exit_code", None) is None
        assert "while secondary-profile platforms retry" in caplog.text
        bridge[0].cancel()
        with suppress(asyncio.CancelledError):
            await bridge[0]

    @pytest.mark.asyncio
    async def test_handoff_failure_is_logged_not_raised(self, monkeypatch, caplog):
        """If the scheduler raises at bridge handoff, the parked task must not
        die as an unretrieved-task exception — the failure surfaces in the log."""
        runner = _secondary_recovery_runner()
        failed = _SecondaryRecoveryAdapter()
        _install_secondary_reconnect_context(
            monkeypatch, runner, _SecondaryRecoveryAdapter()
        )
        monkeypatch.setattr(runner, "_create_adapter", lambda platform, config: failed)

        async def fail_initial_connect(adapter, platform):
            return False

        monkeypatch.setattr(
            runner, "_connect_initial_adapter_with_timeout", fail_initial_connect
        )

        def explode_at_handoff(profile_name, platform, adapter):
            raise RuntimeError("scheduler exploded during handoff")

        monkeypatch.setattr(
            runner, "_schedule_secondary_profile_reconnect", explode_at_handoff
        )

        with caplog.at_level(logging.ERROR, logger="gateway.run"):
            connected = await runner._start_one_profile_adapters(
                "reviewer", "/tmp/reviewer", {}
            )
            bridge = list(runner._background_tasks)
            assert len(bridge) == 1
            # Awaiting completes cleanly: the guard swallows the handoff
            # failure instead of letting it escape as an unretrieved-task
            # exception at GC time.
            await asyncio.wait_for(bridge[0], timeout=0.5)

        assert connected == 0
        assert failed.disconnected is True
        assert any(
            record.levelno == logging.ERROR
            and "secondary-startup-reconnect handoff failed" in record.getMessage()
            for record in caplog.records
        )
        # Nothing was scheduled and no slot leaked behind the failed handoff.
        assert Platform.DISCORD not in runner._profile_adapters.get("reviewer", {})
        assert runner._profile_failed_platforms == {}


class TestSecondaryProfileConfigHandling:
    """Secondary config errors degrade only when the profile is safe to skip."""


    @pytest.mark.asyncio
    async def test_secondary_port_binders_run_in_shared_listener_mode(self, monkeypatch):
        """A secondary's inbound-port platforms are NOT refused: they are built without a port and
        served at /p/<profile>/ by the default's listener; api_server/webhook (already mirrored
        there) are skipped, never a second instance."""
        from gateway.config import GatewayConfig, Platform, PlatformConfig

        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config = GatewayConfig(multiplex_profiles=True)
        runner._profile_adapters = {}
        # The default's listener the docstring's /p/<profile>/ hangs off (none: see
        # test_multiplex_secondary_needs_listener.py).
        runner.adapters = {Platform.API_SERVER: object()}

        reviewer_cfg = GatewayConfig(multiplex_profiles=True)
        reviewer_cfg.platforms = {
            Platform.SMS: PlatformConfig(enabled=True, extra={"webhook_port": 8080}),
            Platform.WEBHOOK: PlatformConfig(enabled=True, extra={"port": 8644}),
            Platform.TELEGRAM: PlatformConfig(enabled=True, token="t"),
        }
        monkeypatch.setattr("gateway.config.load_gateway_config", lambda: reviewer_cfg)
        created = {}

        def fake_create(platform, platform_config):
            created[platform] = _FakeAdapter(token=platform_config.token or None)
            created[platform].config = platform_config
            return created[platform]

        monkeypatch.setattr(runner, "_create_adapter", fake_create)
        monkeypatch.setattr(runner, "_wire_adapter_handlers", lambda *a, **k: None)
        monkeypatch.setattr(runner, "_bind_voice_input_callback", lambda *a, **k: None)
        monkeypatch.setattr(runner, "_sync_voice_mode_state_to_adapter", lambda *a, **k: None)
        monkeypatch.setattr(runner, "_connect_initial_adapter_with_timeout", AsyncMock(return_value=True))

        connected = await runner._start_one_profile_adapters("reviewer", "/tmp/x", {})

        assert connected == 2
        assert set(created) == {Platform.SMS, Platform.TELEGRAM}  # webhook is a default-listener mirror
        assert created[Platform.SMS]._shared_listener_profile == "reviewer"
        assert getattr(created[Platform.TELEGRAM], "_shared_listener_profile", None) is None

    def test_configured_secondary_adapter_namespaces_runtime_status(self):
        runner = _secondary_recovery_runner()
        adapter = _SecondaryRecoveryAdapter()

        runner._configure_profile_adapter(adapter, "reviewer", Platform.DISCORD)

        assert adapter._runtime_status_platform_key == "reviewer:discord"

    @pytest.mark.asyncio
    async def test_duplicate_credential_is_persisted_as_profile_fatal(
        self, monkeypatch
    ):
        runner = _secondary_recovery_runner()
        config = GatewayConfig(
            multiplex_profiles=True,
            platforms={
                Platform.DISCORD: PlatformConfig(
                    enabled=True, token="shared-discord-token"
                )
            },
        )
        adapter = _SecondaryRecoveryAdapter()
        adapter.config = config.platforms[Platform.DISCORD]
        writes = []

        monkeypatch.setattr("gateway.config.load_gateway_config", lambda: config)
        monkeypatch.setattr(runner, "_create_adapter", lambda _p, _c: adapter)
        monkeypatch.setattr(
            runner,
            "_update_platform_runtime_status",
            lambda platform, **kwargs: writes.append((platform, kwargs)),
        )
        claim = runner._adapter_credential_claim(Platform.DISCORD, adapter)

        connected = await runner._start_one_profile_adapters(
            "reviewer", "/tmp/reviewer", {claim: "default"}
        )

        assert connected == 0
        assert writes == [
            (
                "reviewer:discord",
                {
                    "platform_state": "fatal",
                    "error_code": "duplicate_credential",
                    "error_message": (
                        "Profile 'default' and 'reviewer' both configure discord "
                        "with the same credential. Give each profile its own "
                        "discord credential."
                    ),
                },
            )
        ]

    @pytest.mark.asyncio
    async def test_duplicate_listener_is_persisted_without_public_bind_details(
        self, monkeypatch
    ):
        class _ListenerAdapter(_SecondaryRecoveryAdapter):
            _sidecar_bind = "127.0.0.1"
            _sidecar_port = 8789

        runner = _secondary_recovery_runner()
        platform = Platform("photon")
        config = GatewayConfig(
            multiplex_profiles=True,
            platforms={platform: PlatformConfig(enabled=True)},
        )
        adapter = _ListenerAdapter()
        adapter.platform = platform
        adapter.config = config.platforms[platform]
        writes = []

        monkeypatch.setattr("gateway.config.load_gateway_config", lambda: config)
        monkeypatch.setattr(runner, "_create_adapter", lambda _p, _c: adapter)
        monkeypatch.setattr(
            runner,
            "_update_platform_runtime_status",
            lambda key, **kwargs: writes.append((key, kwargs)),
        )
        claim = runner._adapter_listener_claim(platform, adapter)

        connected = await runner._start_one_profile_adapters(
            "reviewer", "/tmp/reviewer", {claim: "default"}
        )

        assert connected == 0
        assert writes[0][0] == "reviewer:photon"
        assert writes[0][1]["error_code"] == "duplicate_listener"
        assert "127.0.0.1" not in writes[0][1]["error_message"]
        assert "8789" not in writes[0][1]["error_message"]

    @pytest.mark.asyncio
    async def test_multiplexer_skips_bad_profile_and_continues(self, monkeypatch, caplog):
        from pathlib import Path
        from gateway.config import GatewayConfig

        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config = GatewayConfig(multiplex_profiles=True)
        runner.adapters = {}
        runner._profile_adapters = {}
        runner.pairing_stores = {
            "default": MagicMock(),
            "bad": MagicMock(),
            "good": MagicMock(),
        }
        runner.pairing_store = runner.pairing_stores["default"]

        async def fake_start_one(profile_name, profile_home, claimed, batch):
            if profile_name == "bad":
                raise RuntimeError("bad profile blew up at startup")
            runner._profile_adapters[profile_name] = {}

        def fake_profiles_to_serve(multiplex, **kw):
            assert multiplex is True
            return [
                ("default", Path("/tmp/default")),
                ("bad", Path("/tmp/bad")),
                ("good", Path("/tmp/good")),
            ]

        monkeypatch.setattr(
            "hermes_cli.profiles.profiles_to_serve",
            fake_profiles_to_serve,
        )
        monkeypatch.setattr(
            "hermes_cli.profiles.get_active_profile_name",
            lambda: "default",
        )
        monkeypatch.setattr(runner, "_prepare_one_profile_adapters", fake_start_one)
        status = {}
        monkeypatch.setattr(
            "gateway.status.publish_runtime_status",
            lambda **kwargs: status.update(kwargs),
        )

        caplog.set_level(logging.WARNING, logger="gateway.run")
        connected = await runner._start_secondary_profile_adapters()

        assert connected == 0
        assert status["served_profiles"] == ["default", "bad", "good"]
        assert "good" in runner._profile_adapters
        assert "bad" not in runner._profile_adapters
        assert "Failed to start adapters for profile 'bad'" in caplog.text

    @pytest.mark.asyncio
    async def test_single_profile_start_clears_inherited_served_profiles(self, monkeypatch, tmp_path):
        """Runtime-status publication re-stamps the previous writer's record in place, so a multiplexer's
        ``served_profiles`` survived into a later single-profile run and every `hermes -p X` surface
        kept treating X as served (exit 78 on start, "running via multiplexer" on status)."""
        import json
        from gateway.status import read_runtime_status

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        (tmp_path / "gateway_state.json").write_text(json.dumps(
            {"pid": 1, "gateway_state": "stopped", "served_profiles": ["default", "coder"]}))
        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config = GatewayConfig(multiplex_profiles=False)

        assert await runner._start_secondary_profile_adapters() == 0
        flush_runtime_status()
        assert read_runtime_status(tmp_path / "gateway_state.json")["served_profiles"] == []

    @pytest.mark.asyncio
    async def test_multiplexer_propagates_security_config_error(self, monkeypatch):
        from pathlib import Path
        from gateway.config import GatewayConfig
        from gateway.run import MultiplexConfigError

        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config = GatewayConfig(multiplex_profiles=True)
        runner.adapters = {}
        runner._profile_adapters = {}

        async def fake_start_one(profile_name, profile_home, claimed, batch):
            raise MultiplexConfigError(
                f"Profile '{profile_name}' enables open policy without allow-all opt-in"
            )

        monkeypatch.setattr(
            "hermes_cli.profiles.profiles_to_serve",
            lambda multiplex, **kw: [
                ("default", Path("/tmp/default")),
                ("unsafe", Path("/tmp/unsafe")),
            ],
        )
        monkeypatch.setattr(
            "hermes_cli.profiles.get_active_profile_name",
            lambda: "default",
        )
        monkeypatch.setattr(runner, "_prepare_one_profile_adapters", fake_start_one)

        with pytest.raises(MultiplexConfigError, match="open policy"):
            await runner._start_secondary_profile_adapters()


    @pytest.mark.asyncio
    async def test_secondary_distinct_photon_credentials_distinct_ports_connect(
        self, monkeypatch
    ):
        """Multiplexing remains supported when Photon sidecars cannot collide."""
        from gateway.config import GatewayConfig, Platform, PlatformConfig

        class _PhotonAdapter:
            def __init__(self, secret, port):
                self._project_secret = secret
                self._sidecar_bind = "127.0.0.1"
                self._sidecar_port = port
                self.platform = Platform("photon")
                self.connected = False
                self.disconnected = False
                self.config = PlatformConfig(enabled=True)

            def __getattr__(self, name):
                if name.startswith("set_"):
                    return lambda *args, **kwargs: None
                raise AttributeError(name)

            async def disconnect(self):
                self.disconnected = True

        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config = GatewayConfig(multiplex_profiles=True)
        runner._profile_adapters = {}
        runner.session_store = None
        runner._busy_text_mode = "queue"

        photon = Platform("photon")
        reviewer_cfg = GatewayConfig(multiplex_profiles=True)
        reviewer_cfg.platforms = {photon: PlatformConfig(enabled=True)}
        primary = _PhotonAdapter("primary-secret", 8789)
        secondary = _PhotonAdapter("different-secret", 8790)
        claimed = {
            GatewayRunner._adapter_listener_claim(photon, primary): "default"
        }

        async def _connect(adapter, platform, **_kw):
            adapter.connected = True
            return True

        monkeypatch.setattr("gateway.config.load_gateway_config", lambda: reviewer_cfg)
        monkeypatch.setattr(runner, "_create_adapter", lambda p, c: secondary)
        monkeypatch.setattr(runner, "_connect_adapter_with_timeout", _connect)
        monkeypatch.setattr(
            runner, "_make_adapter_auth_check", lambda p, **kwargs: None
        )

        connected = await runner._start_one_profile_adapters(
            "reviewer", "/tmp/x", claimed
        )

        assert connected == 1
        assert secondary.connected is True
        assert secondary.disconnected is False
        assert runner._profile_adapters["reviewer"][photon] is secondary

    @pytest.mark.asyncio
    async def test_failed_photon_connect_releases_listener_for_later_profile(
        self, monkeypatch
    ):
        """A failed sidecar must not reserve an endpoint it never owned."""
        from gateway.config import GatewayConfig, Platform, PlatformConfig

        class _PhotonAdapter:
            def __init__(self, secret, should_connect):
                self._project_secret = secret
                self._sidecar_bind = "127.0.0.1"
                self._sidecar_port = 8789
                self.platform = Platform("photon")
                self.should_connect = should_connect
                self.disconnected = False
                self.config = PlatformConfig(enabled=True)

            def __getattr__(self, name):
                if name.startswith("set_"):
                    return lambda *args, **kwargs: None
                raise AttributeError(name)

            async def disconnect(self):
                self.disconnected = True

        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config = GatewayConfig(multiplex_profiles=True)
        runner._profile_adapters = {}
        runner.session_store = None
        runner._busy_text_mode = "queue"

        photon = Platform("photon")
        profile_cfg = GatewayConfig(multiplex_profiles=True)
        profile_cfg.platforms = {photon: PlatformConfig(enabled=True)}
        failed = _PhotonAdapter("failed-secret", False)
        later = _PhotonAdapter("later-secret", True)
        adapters = iter((failed, later))
        claimed = {}

        async def _connect(adapter, platform, **_kw):
            return adapter.should_connect

        monkeypatch.setattr("gateway.config.load_gateway_config", lambda: profile_cfg)
        monkeypatch.setattr(runner, "_create_adapter", lambda p, c: next(adapters))
        monkeypatch.setattr(runner, "_connect_adapter_with_timeout", _connect)
        monkeypatch.setattr(
            runner, "_make_adapter_auth_check", lambda p, **kwargs: None
        )

        first = await runner._start_one_profile_adapters("broken", "/tmp/x", claimed)
        second = await runner._start_one_profile_adapters("later", "/tmp/y", claimed)

        assert first == 0
        assert failed.disconnected is True
        assert second == 1
        assert runner._profile_adapters["later"][photon] is later

    @pytest.mark.asyncio
    @pytest.mark.parametrize("paired", [False, True])
    async def test_secondary_profile_adapter_start_skips_whatsapp(self, monkeypatch, tmp_path, paired):
        """Only paired secondaries start a profile-local WhatsApp adapter."""
        runner = _secondary_recovery_runner()
        direct = _SecondaryRecoveryAdapter()
        _real_profile_scope = gateway_run._profile_runtime_scope
        _install_secondary_reconnect_context(monkeypatch, runner, direct)
        monkeypatch.setattr(gateway_run, "_profile_runtime_scope", _real_profile_scope)
        home = tmp_path / "secondary"
        session = home / "platforms/whatsapp/session"
        session.mkdir(parents=True)
        if paired:
            (session / "creds.json").write_text("{}")
        statuses = []
        monkeypatch.setattr(runner, "_update_platform_runtime_status", lambda *a, **kw: statuses.append((a, kw)))
        monkeypatch.setattr(
            "gateway.config.load_gateway_config",
            lambda: GatewayConfig(
                multiplex_profiles=True,
                platforms={
                    Platform.WHATSAPP: PlatformConfig(enabled=True),
                    Platform.DISCORD: PlatformConfig(enabled=True, token="profile-token"),
                },
            ),
        )
        factory_calls = []

        def _create_adapter(platform, config):
            factory_calls.append(platform)
            if platform is Platform.WHATSAPP:
                from plugins.platforms.whatsapp.adapter import WhatsAppAdapter
                wa = WhatsAppAdapter(config)
                assert wa._session_path == session
                return wa
            return direct

        async def _connect(adapter, platform):
            return True

        monkeypatch.setattr(runner, "_create_adapter", _create_adapter)
        monkeypatch.setattr(runner, "_connect_initial_adapter_with_timeout", _connect)

        monkeypatch.setattr(runner, "_configure_profile_adapter", lambda *a: None)
        connected = await runner._start_one_profile_adapters("clientbot", home, {})

        assert connected == (2 if paired else 1)
        assert factory_calls == ([Platform.WHATSAPP, Platform.DISCORD] if paired else [Platform.DISCORD])
        if not paired:
            assert statuses[-1][1]["error_code"] == "whatsapp_unpaired"
            assert "hermes -p clientbot whatsapp" in statuses[-1][1]["error_message"]


class TestSecondaryProfileHookRegistration:
    """A secondary profile's own `hooks:` block must register on ITS
    plugin manager, not just the root/default profile's (#92672).

    Startup only calls agent.shell_hooks/outbound_webhooks
    register_from_config() once, against the root config, before any
    profile scope exists. Without a matching call inside
    _start_one_profile_adapters, a secondary profile's config.yaml
    `hooks:` block (shell hooks and outbound webhooks) never registers.
    """

    @pytest.mark.asyncio
    async def test_registers_shell_hooks_and_webhooks_for_secondary_profile(
        self, monkeypatch
    ):
        runner = _secondary_recovery_runner()
        config = GatewayConfig(multiplex_profiles=True, platforms={})
        monkeypatch.setattr("gateway.config.load_gateway_config", lambda: config)

        profile_cfg = {
            "hooks": {
                "pre_tool_call": [
                    {"matcher": "write_file", "command": "~/.hermes/deny.sh"}
                ],
                "outbound": [
                    {"url": "http://127.0.0.1:9000/hook", "events": ["on_session_end"]}
                ],
            }
        }
        monkeypatch.setattr("hermes_cli.config.load_config", lambda: profile_cfg)

        seen = []
        monkeypatch.setattr(
            "agent.shell_hooks.register_from_config",
            lambda cfg, **kwargs: seen.append(("shell", cfg)) or [],
        )
        monkeypatch.setattr(
            "agent.outbound_webhooks.register_from_config",
            lambda cfg: seen.append(("webhook", cfg)) or [],
        )

        await runner._start_one_profile_adapters("second", "/tmp/second", {})

        assert ("shell", profile_cfg) in seen
        assert ("webhook", profile_cfg) in seen


class TestTransportTraitsAcrossProfiles:
    """A transport trait describes the adapter, not a profile: an entry loaded only in one profile's scope
    answers from every scope (the launch profile wiring a secondary's adapter, a turn routed elsewhere)."""

    def test_an_entry_loaded_only_in_a_secondary_answers_from_the_launch_scope(self, tmp_path):
        from gateway.config import platform_binds_port
        from gateway.platform_registry import PlatformEntry, platform_registry, registered_trait
        from hermes_constants import hermes_home_key

        secondary = tmp_path / "profiles" / "reviewer"
        secondary.mkdir(parents=True)
        platform_registry.register(PlatformEntry(
            name="modebinder", label="Mode binder", adapter_factory=lambda cfg: None, check_fn=lambda: True,
            binds_port_fn=lambda extra: extra.get("connection_mode") == "webhook", thread_reply_anchor=True),
            scope=hermes_home_key(secondary))
        try:
            assert platform_binds_port("modebinder", {"connection_mode": "webhook"}) is True
            assert registered_trait("modebinder", "thread_reply_anchor", False) is True
        finally:
            platform_registry.unregister("modebinder", scope=hermes_home_key(secondary))

    def test_each_secondary_reads_its_own_profiles_binds_port_rule(self, monkeypatch):
        """Two profiles load different builds of one platform plugin: one binds a port, the other does not.
        Startup and reconnect wire each secondary's adapter from the launch scope, so the port rule is the
        OWNING profile's entry, never whichever other profile loaded the name first."""
        from types import SimpleNamespace

        from gateway.platform_registry import PlatformEntry, platform_registry
        from hermes_cli.profiles import get_profile_dir
        from hermes_constants import hermes_home_key, reset_hermes_home_override, set_hermes_home_override

        homes = {name: get_profile_dir(name) for name in ("binder", "outbound")}
        for name, home in homes.items():
            home.mkdir(parents=True, exist_ok=True)
            platform_registry.register(PlatformEntry(
                name="forkbinder", label="Fork binder", adapter_factory=lambda cfg: None, check_fn=lambda: True,
                binds_port_fn=lambda extra, binds=(name == "binder"): binds), scope=hermes_home_key(home))
        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config = GatewayConfig(multiplex_profiles=True)
        monkeypatch.setattr(runner, "_wire_adapter_handlers", lambda *a, **k: None, raising=False)
        monkeypatch.setattr(runner, "_bind_voice_input_callback", lambda *a, **k: None, raising=False)
        for maker in ("_make_profile_message_handler", "_make_profile_fatal_error_handler",
                      "_make_profile_busy_session_handler", "_make_adapter_auth_check",
                      "_make_profile_platform_event_handler"):
            monkeypatch.setattr(runner, maker, lambda *a, **k: None, raising=False)
        token = set_hermes_home_override(str(homes["binder"]))
        platform = Platform("forkbinder")
        reset_hermes_home_override(token)
        try:
            for owner in ("outbound", "binder", "outbound"):
                adapter = SimpleNamespace(config=SimpleNamespace(extra={}))
                runner._configure_profile_adapter(adapter, owner, platform)
                assert getattr(adapter, "_shared_listener_profile", None) == (owner if owner == "binder" else None)
        finally:
            for home in homes.values():
                platform_registry.unregister("forkbinder", scope=hermes_home_key(home))

    def test_a_raising_binds_port_fn_reads_as_no_port(self):
        from gateway.config import platform_binds_port
        from gateway.platform_registry import PlatformEntry, platform_registry

        def broken(extra):
            raise RuntimeError("plugin bug")

        platform_registry.register(PlatformEntry(
            name="brokenbinder", label="Broken", adapter_factory=lambda cfg: None, check_fn=lambda: True,
            binds_port_fn=broken))
        try:
            assert platform_binds_port("brokenbinder", {"connection_mode": "webhook"}) is False
        finally:
            platform_registry.unregister("brokenbinder")


class TestPluginPortBindingConditional:
    """A plugin platform that binds a port only in one connection mode declares it on its PlatformEntry
    (``binds_port_fn``); core keeps no per-name table (#52563's websocket-vs-webhook rule)."""

    def test_binds_port_fn_decides_per_config(self):
        from gateway.config import platform_binds_port
        from gateway.platform_registry import PlatformEntry, platform_registry

        def webhook_only(extra):
            return str(extra.get("connection_mode", "websocket")) == "webhook"

        platform_registry.register(PlatformEntry(
            name="modebinder", label="Mode binder", adapter_factory=lambda cfg: None, check_fn=lambda: True,
            binds_port_fn=webhook_only))
        try:
            assert platform_binds_port("modebinder", {"connection_mode": "webhook"}) is True
            assert platform_binds_port("modebinder", {"connection_mode": "websocket"}) is False
            assert platform_binds_port("modebinder", None) is False
            assert platform_binds_port("unregistered-platform", {"connection_mode": "webhook"}) is False
            assert platform_binds_port("sms", None) is True  # core's own port-binders need no entry
        finally:
            platform_registry.unregister("modebinder")


class TestSecondarySkipsCredentiallessPlatforms:
    """#84079 — multiplex must not build adapters for platforms a profile
    has no credential for.

    The shared config.yaml enables a platform once; under multiplex every
    secondary profile reloads it inside its own secret scope, so a profile
    whose scope lacks the platform credential resolves ``enabled=True`` with
    an empty token. Constructing an adapter anyway treats every profile as
    configured for the platform — one inbound message fans out across all of
    them. These tests lock the credential gate on the secondary startup path
    (the primary path got the same gate in #64674; the reconnect path shares
    the helper). Also reported independently in #72313.
    """

    def _make_runner(self, monkeypatch, profile_cfg):
        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config = GatewayConfig(multiplex_profiles=True)
        runner._profile_adapters = {}
        runner.adapters = {}
        created = []

        def fake_create(platform, platform_config):
            created.append((platform, platform_config))
            return _FakeAdapter(token=platform_config.token or None)

        monkeypatch.setattr("gateway.config.load_gateway_config", lambda: profile_cfg)
        monkeypatch.setattr(runner, "_create_adapter", fake_create)
        monkeypatch.setattr(runner, "_configure_profile_adapter", lambda *a, **k: None)
        monkeypatch.setattr(
            runner,
            "_connect_initial_adapter_with_timeout",
            AsyncMock(return_value=True),
        )
        return runner, created

    @pytest.mark.asyncio
    async def test_credentialless_platform_builds_no_adapter(self, monkeypatch, tmp_path):
        """Enabled-in-YAML but no credential in the profile scope -> no adapter."""
        from gateway.config import GatewayConfig, Platform, PlatformConfig

        profile_cfg = GatewayConfig(multiplex_profiles=True)
        profile_cfg.platforms = {
            # Shared config.yaml enables Slack; profile-b's .env has no
            # SLACK_BOT_TOKEN, so its scoped load resolves token="" but
            # keeps enabled=True (#84079).
            Platform.SLACK: PlatformConfig(enabled=True, token=""),
            Platform.TELEGRAM: PlatformConfig(enabled=True, token="telegram-token-b"),
        }
        runner, created = self._make_runner(monkeypatch, profile_cfg)

        connected = await runner._start_one_profile_adapters("profile-b", tmp_path, {})

        # Only Telegram (which profile-b has its own credential for) gets an
        # adapter; Slack is skipped instead of fanning out a turn per profile.
        assert [p for p, _ in created] == [Platform.TELEGRAM]
        assert connected == 1
        assert Platform.TELEGRAM in runner._profile_adapters["profile-b"]
        assert Platform.SLACK not in runner._profile_adapters["profile-b"]

    @pytest.mark.asyncio
    async def test_profile_with_own_credential_still_connects(self, monkeypatch, tmp_path):
        """A profile that defines its own credential keeps its adapter."""
        from gateway.config import GatewayConfig, Platform, PlatformConfig

        profile_cfg = GatewayConfig(multiplex_profiles=True)
        profile_cfg.platforms = {
            Platform.SLACK: PlatformConfig(enabled=True, token="slack-token-b"),
        }
        runner, created = self._make_runner(monkeypatch, profile_cfg)

        connected = await runner._start_one_profile_adapters("profile-b", tmp_path, {})

        assert connected == 1
        assert created == [(Platform.SLACK, profile_cfg.platforms[Platform.SLACK])]
        assert Platform.SLACK in runner._profile_adapters["profile-b"]
