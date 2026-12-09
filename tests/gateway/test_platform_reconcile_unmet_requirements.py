"""A configured plugin platform whose requirements are unmet at boot starts live once they are met.

The requirements can turn met through state neither ``config.yaml`` nor ``.env`` holds (a pairing file
the plugin writes). Boot recorded the build print of the attempt that built nothing, and the reconcile
compared only config and ``.env``: the launch profile saw no change and the platform stayed down until
the gateway restarted. Named profiles never recorded such an attempt, so they started it live.
"""
import asyncio
from pathlib import Path

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.run_platform_reconcile import BuildPrint, plan_platform_changes

_NAME = "pairchat"


class _PairChatAdapter:
    """Stand-in adapter: connects at once, records each build and connect."""

    def __init__(self, config, log):
        from gateway.platforms.base import BasePlatformAdapter, SendResult

        class _Adapter(BasePlatformAdapter):
            async def connect(self, *, is_reconnect=False):
                log.append("connect")
                self._mark_connected()
                return True

            async def disconnect(self):
                log.append("disconnect")
                self._mark_disconnected()

            async def send(self, chat_id, content, reply_to=None, metadata=None):
                return SendResult(success=True, message_id="1")

            async def get_chat_info(self, chat_id):
                return {"name": chat_id, "type": "dm"}

        log.append("build")
        self.adapter = _Adapter(config=config, platform=Platform(_NAME))


@pytest.fixture
def paired_gateway(tmp_path, monkeypatch):
    """A standalone launch profile configuring ``pairchat`` (no token, no ``.env`` key) whose plugin's
    requirements are met only once ``pairing.json`` exists, as the mobile connector's push platform."""
    from gateway.platform_registry import PlatformEntry, platform_registry

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(
        "gateway:\n  multiplex_profiles: false\n"
        f"platforms:\n  {_NAME}:\n    enabled: true\n    extra:\n      active_seconds: 60\n", encoding="utf-8")
    (home / ".env").write_text("", encoding="utf-8")
    log: list[str] = []
    probes: list[bool] = []

    def _check():
        met = (home / "pairing.json").exists()
        probes.append(met)
        return met

    platform_registry.register(PlatformEntry(
        name=_NAME, label="Pair Chat", adapter_factory=lambda cfg: _PairChatAdapter(cfg, log).adapter,
        check_fn=_check, source="plugin"))
    try:
        yield home, log, probes
    finally:
        platform_registry.unregister(_NAME)


def _boot(home):
    """Boot's real per-platform prepare/connect path, then the reconcile baseline the watcher takes."""
    from gateway.config import load_gateway_config
    from gateway.run import GatewayRunner
    from gateway.run_platform_reconcile import _credential_print

    runner = GatewayRunner(load_gateway_config())
    platform = Platform(_NAME)
    assert platform in runner.config.platforms

    async def _start():
        aborted, _count, _skipped, pending = await runner._start_prefilter_platforms()
        assert not aborted
        raw = await runner._start_connect_pending(pending)
        await runner._start_aggregate_connect_results(raw or [], [], [])
        await runner._note_boot_platform_signature()

    asyncio.run(_start())
    runner._primary_credential_print = _credential_print(home)  # no credential change: no plugin recovery
    runner._running = True
    return runner, platform


def _reconcile(runner):
    return asyncio.run(runner.reconcile_profile_platforms(None, reason="control-socket"))


def test_a_platform_unready_at_boot_starts_live_once_its_requirements_are_met(paired_gateway):
    home, log, _probes = paired_gateway
    runner, platform = _boot(home)
    assert platform not in runner.adapters and log == []  # requirements unmet: nothing built at boot
    assert platform not in (runner._failed_platforms or {})

    # The pairing writes its own state file; config.yaml and .env stay untouched.
    (home / "pairing.json").write_text('{"device": "phone"}\n', encoding="utf-8")
    answer = _reconcile(runner)
    assert answer["applied"] is True and answer["started"] == [_NAME], answer
    assert answer["platforms"][_NAME] == "connected", answer
    assert platform in runner.adapters and log == ["build", "connect"]

    # Built and running: the next reconcile changes nothing.
    answer = _reconcile(runner)
    assert answer["changed"] is False and answer["platforms"][_NAME] == "connected", answer
    assert log == ["build", "connect"]


def test_a_platform_whose_requirements_stay_unmet_is_not_retried_on_every_reconcile(paired_gateway):
    home, log, _probes = paired_gateway
    runner, platform = _boot(home)
    attempts: list = []
    create = runner._create_adapter_off_loop_deps

    async def _counted(p, cfg):
        attempts.append(p)
        return await create(p, cfg)

    runner._create_adapter_off_loop_deps = _counted
    for _ in range(3):
        answer = _reconcile(runner)
        assert answer["applied"] is True and answer["changed"] is False and answer["started"] == [], answer
    # Each reconcile only reads the passive probe; it never re-attempts the build.
    assert attempts == [] and platform not in runner.adapters and log == []


def test_a_platform_ready_but_unbuildable_is_not_retried_on_every_reconcile(paired_gateway, monkeypatch):
    """Requirements met but the adapter still not built (its config fails validation): unchanged inputs
    are no reason to try again, so reconciles stay a no-op until the config changes."""
    from gateway.platform_registry import platform_registry

    home, log, _probes = paired_gateway
    (home / "pairing.json").write_text("{}\n", encoding="utf-8")
    entry = platform_registry.get(_NAME)
    builds: list[str] = []
    monkeypatch.setattr(entry, "validate_config", lambda cfg: builds.append("validate") or False)
    runner, platform = _boot(home)
    assert platform not in runner.adapters and builds == ["validate"]
    for _ in range(3):
        answer = _reconcile(runner)
        assert answer["changed"] is False and answer["started"] == [], answer
    assert builds == ["validate"] and log == []


def test_readiness_turning_met_starts_only_an_attempt_that_built_nothing():
    unready, ready, built = BuildPrint("c", "e", False), BuildPrint("c", "e", True), BuildPrint("c", "e")
    platform = Platform.WEBHOOK
    # Unmet at the last attempt, met now, nothing running: started.
    assert plan_platform_changes({platform: ready}, {platform: unready}, set()).start == (platform,)
    # Still unmet: nothing to do (no spin on every reconcile).
    assert not plan_platform_changes({platform: unready}, {platform: unready}, set())
    # Met, attempted, still nothing built (connect/build failed on unchanged inputs): nothing to do.
    assert not plan_platform_changes({platform: ready}, {platform: ready}, set())
    # A built adapter's probe no longer decides: a probe that flaps never restarts it.
    assert not plan_platform_changes({platform: unready}, {platform: built}, {platform})
    assert not plan_platform_changes({platform: ready}, {platform: built}, {platform})
    assert ready.built() == built and built.built() is built


def test_a_named_profile_records_the_print_of_a_built_adapter_without_its_probe():
    """Parity: a named profile records only what it built, without readiness, so the same flip that
    starts it live never restarts what already runs there."""
    from gateway.run_platform_reconcile import GatewayPlatformReconcileMixin

    holder = GatewayPlatformReconcileMixin()
    holder._note_secondary_build("b", Platform.WEBHOOK, BuildPrint("c", "e", True))
    assert holder._profile_build_prints == {"b": {Platform.WEBHOOK: BuildPrint("c", "e")}}
    # A platform it never built is not in ``built``: the apply that finds it ready starts it.
    plan = plan_platform_changes({Platform.WEBHOOK: BuildPrint("c", "e", True)}, {}, set())
    assert plan.start == (Platform.WEBHOOK,)


def test_build_print_reads_the_registered_entry_requirements(paired_gateway):
    from gateway.run_platform_reconcile import platform_build_print

    home, _log, _probes = paired_gateway
    platform, config = Platform(_NAME), PlatformConfig(enabled=True, extra={"active_seconds": 60})
    before = platform_build_print(platform, config, home)
    assert before.ready is False
    (home / "pairing.json").write_text("{}\n", encoding="utf-8")
    after = platform_build_print(platform, config, home)
    assert after.ready is True and before.differs(after) and not after.differs(before)
    assert platform_build_print(platform, config, None).ready is None  # config-only print: not taken
    assert Path(home / ".env").read_text(encoding="utf-8") == ""


def test_multiplex_primary_build_print_scopes_home_and_secrets(tmp_path, monkeypatch):
    """Under multiplex (including a gateway launched from a named profile), ``_primary_build_print``
    and ``_read_primary_platforms`` evaluate ``check_fn`` inside the default profile's runtime scope
    so ``get_hermes_home()`` and ``get_secret()`` read the default profile, not the launch profile."""
    from agent.secret_scope import get_secret
    from gateway.config import GatewayConfig
    from gateway.platform_registry import PlatformEntry, platform_registry
    from gateway.run import GatewayRunner
    from hermes_constants import get_hermes_home

    root = tmp_path / "root"
    work = root / "profiles" / "work"
    for d in (root, work):
        d.mkdir(parents=True)
        (d / "config.yaml").write_text(f"platforms:\n  {_NAME}:\n    enabled: true\n", encoding="utf-8")
        (d / ".env").write_text("", encoding="utf-8")

    monkeypatch.setenv("HERMES_HOME", str(work))
    monkeypatch.setenv("HERMES_DEFAULT_HOME", str(root))
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    monkeypatch.setattr("gateway.run_platform_reconcile.load_platform_config_strict",
                        lambda: GatewayConfig(platforms={Platform(_NAME): PlatformConfig(enabled=True)}))

    seen: list[tuple[str, str]] = []

    def check_fn():
        home = get_hermes_home()
        tok = get_secret("PAIRCHAT_SECRET", "")
        seen.append((str(home), tok))
        return (home / "pairing.json").exists() and tok == "ok-secret"

    platform_registry.register(PlatformEntry(
        name=_NAME, label="Pair Chat", adapter_factory=lambda cfg: None,
        check_fn=check_fn, source="plugin",
    ))
    try:
        runner = GatewayRunner(GatewayConfig(platforms={Platform(_NAME): PlatformConfig(enabled=True)},
                                             multiplex_profiles=True))
        platform = Platform(_NAME)
        cfg = PlatformConfig(enabled=True)

        # Before pairing.json + secret exist in default root: ready is False, evaluated under root.
        bp_before = runner._primary_build_print(platform, cfg)
        assert bp_before.ready is False
        assert seen[-1] == (str(root), "")

        # Populate default root (work remains empty) and read via _read_primary_platforms.
        (root / "pairing.json").write_text("{}\n", encoding="utf-8")
        (root / ".env").write_text("PAIRCHAT_SECRET=ok-secret\n", encoding="utf-8")
        _fresh, prints, _blocked, _installed = runner._read_primary_platforms(root, [])
        assert prints[platform][1].ready is True
        assert bp_before.differs(prints[platform][1])
        assert seen[-1] == (str(root), "ok-secret")
    finally:
        platform_registry.unregister(_NAME)

