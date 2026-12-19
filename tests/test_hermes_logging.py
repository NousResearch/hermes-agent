"""Tests for hermes_logging — centralized logging setup."""
import errno
import importlib.util
import io
import logging
import os
import stat
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

import hermes_logging
# Use whatever RotatingFileHandler class hermes_logging actually resolved so
# the autouse fixture's isinstance checks (which strip rotating handlers
# between tests) match the real handlers on every platform. hermes_logging
# aliases concurrent-log-handler's ConcurrentRotatingFileHandler on Windows
# (the #44873 fix) but keeps stdlib RotatingFileHandler on POSIX, so importing
# the name from the module under test keeps the two in lockstep.
from hermes_logging import RotatingFileHandler


@pytest.fixture(autouse=True)
def _reset_logging_state():
    """Reset the module-level sentinel and clean up root logger handlers
    added by setup_logging() so tests don't leak state.

    Under a shared-process run, other test modules may have called
    setup_logging() in the same process, leaving RotatingFileHandlers on the
    root logger.  We strip ALL RotatingFileHandlers before each test so the
    count assertions are stable regardless of test ordering.
    """
    hermes_logging._logging_initialized = False
    # File handlers now live behind the async QueueListener, not on the root
    # logger; tear down any leaked from other tests in this process.
    hermes_logging._reset_queued_handlers()
    root = logging.getLogger()
    prev_root_level = root.level
    root.setLevel(logging.NOTSET)
    # Snapshot the remaining (non-file) handlers so we can strip whatever the
    # test adds.
    pre_existing = list(root.handlers)
    # Ensure the record factory is installed (it's idempotent).
    hermes_logging._install_session_record_factory()
    yield
    # Restore — tear down async file logging + remove handlers added by the test.
    hermes_logging._reset_queued_handlers()
    for h in list(root.handlers):
        if h not in pre_existing:
            root.removeHandler(h)
            h.close()
    root.setLevel(prev_root_level)
    hermes_logging._logging_initialized = False
    hermes_logging.clear_session_context()


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    """Provide an isolated HERMES_HOME for logging tests.

    Uses the same tmp_path as the autouse _isolate_hermes_home from conftest,
    reading it back from the env var to avoid double-mkdir conflicts.
    """
    home = Path(os.environ["HERMES_HOME"])
    return home


@pytest.fixture
def liveness_clock(monkeypatch):
    """Drive the router's liveness-check clock so tests can cross the recheck interval
    without sleeping. Returns ``advance()``, which jumps past the interval."""
    now = [1000.0]
    monkeypatch.setattr(hermes_logging, "_monotonic", lambda: now[0])

    def advance():
        now[0] += hermes_logging._PROFILE_LIVENESS_RECHECK_S

    return advance


@pytest.mark.parametrize("mode,component", [("cli", None), ("gateway", "gateway.log"), ("gui", "gui.log")])
@pytest.mark.parametrize("configured,explicit,minimum", [(None, None, logging.INFO), ("DEBUG", "WARNING", logging.WARNING), ("DEBUG", None, logging.DEBUG)])
def test_repeated_setup_routes_records_once(hermes_home, mode, component, configured, explicit, minimum):
    if configured:
        (hermes_home / "config.yaml").write_text(f"logging:\n  level: {configured}\n", encoding="utf-8")
    for _ in range(2):
        assert hermes_logging.setup_logging(hermes_home=hermes_home, mode=mode, log_level=explicit) == hermes_home / "logs"
    hermes_logging.set_session_context("routing-session")
    sources = ["tools.terminal_tool", "agent.context_compressor", "gateway.run",
               "plugins.platforms.telegram.adapter", "hermes_cli.web_server", "tui_gateway.ws"]
    for index, source in enumerate(sources):
        for level in (logging.DEBUG, logging.INFO, logging.WARNING):
            logging.getLogger(source).log(level, "routing-witness-%s-%s", index, level)
    hermes_logging.flush_log_queue()
    outputs = {path.name: path.read_text(encoding="utf-8-sig") for path in (hermes_home / "logs").glob("*.log")}
    assert set(outputs) == {"agent.log", "errors.log"} | ({component} if component else set())
    for filename, content in outputs.items():
        for index, source in enumerate(sources):
            for level in (logging.DEBUG, logging.INFO, logging.WARNING):
                accepted = {
                    "agent.log": level >= minimum,
                    "errors.log": level >= logging.WARNING,
                    "gateway.log": index in (2, 3) and level >= max(logging.INFO, minimum),
                    "gui.log": index in (4, 5) and level >= max(logging.INFO, minimum),
                }[filename]
                witness = f"routing-witness-{index}-{level}"
                assert content.count(witness) == int(accepted), (mode, filename, witness, content)
        assert "[routing-session]" in content


class TestSetupLogging:
    def test_profile_routing_follows_context_home(self, hermes_home, tmp_path):
        """Desktop multiplex cron records are written to their owning profile."""
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        profile_home = tmp_path / "profile-b"
        profile_home.mkdir()
        hermes_logging.setup_logging(hermes_home=hermes_home)
        assert hermes_logging.enable_profile_log_routing(
            [hermes_home, profile_home]
        ) is True

        logger = logging.getLogger("cron.scheduler.profile-routing-test")
        token = set_hermes_home_override(profile_home)
        try:
            logger.info("profile-routed cron record")
        finally:
            reset_hermes_home_override(token)
        hermes_logging.flush_log_queue()

        assert "profile-routed cron record" in (
            profile_home / "logs" / "agent.log"
        ).read_text(encoding="utf-8-sig")
        default_log = hermes_home / "logs" / "agent.log"
        assert not default_log.exists() or "profile-routed cron record" not in default_log.read_text(encoding="utf-8-sig")

    def test_log_calls_do_not_resolve_the_home_on_the_calling_thread(self, hermes_home, monkeypatch):
        """The record factory runs on the caller's thread for every log call, the gateway's event
        loop included, so a burst of warnings must not cost a realpath per record (#150687)."""
        hermes_logging.setup_logging(hermes_home=hermes_home)
        caller = threading.get_ident()
        resolved = []
        real_resolve = Path.resolve

        def spying_resolve(path, *args, **kwargs):
            if threading.get_ident() == caller:  # the listener thread blocks nobody
                resolved.append(path)
            return real_resolve(path, *args, **kwargs)

        monkeypatch.setattr(Path, "resolve", spying_resolve)
        logger = logging.getLogger("gateway.record-home-burst-test")
        logger.warning("first record of the burst")
        after_first = len(resolved)
        for index in range(50):
            logger.warning("burst record %d", index)

        assert len(resolved) == after_first, (
            f"{len(resolved) - after_first} extra Path.resolve calls on the calling thread across 50 log calls")

    def test_a_profile_reached_through_a_link_still_gets_its_own_records(self, hermes_home, tmp_path):
        """Records carry the home as the context spelled it and the router resolves it, so each
        record lands with its owning profile however that home is spelled, and a switch back and
        forth between profiles does not stick to the previous one (#97489)."""
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        profile_a = tmp_path / "profile-a"
        profile_b = tmp_path / "profile-b"
        profile_a.mkdir()
        profile_b.mkdir()
        link_to_a = tmp_path / "link-to-a"
        try:
            link_to_a.symlink_to(profile_a, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("this platform or account cannot create symlinks")
        hermes_logging.setup_logging(hermes_home=hermes_home)
        assert hermes_logging.enable_profile_log_routing([hermes_home, profile_a, profile_b]) is True

        logger = logging.getLogger("cron.scheduler.linked-profile-test")
        for home, message in ((link_to_a, "first a record"), (profile_b, "only b record"), (link_to_a, "second a record")):
            token = set_hermes_home_override(home)
            try:
                logger.info(message)
            finally:
                reset_hermes_home_override(token)
        hermes_logging.flush_log_queue()

        log_a = (profile_a / "logs" / "agent.log").read_text(encoding="utf-8-sig")
        log_b = (profile_b / "logs" / "agent.log").read_text(encoding="utf-8-sig")
        assert "first a record" in log_a and "second a record" in log_a and "only b record" not in log_a
        assert "only b record" in log_b and "first a record" not in log_b and "second a record" not in log_b

    @pytest.mark.parametrize("launch_redacts, routed_opt_out, routed_redacted", [
        (False, None, True),      # the launch profile opted out, the routed one did not
        (True, "env", False),     # the routed profile opted out in its own .env
        (True, "config", False),  # the routed profile opted out in its config
    ], ids=["launch-opt-out", "routed-env-opt-out", "routed-config-opt-out"])
    def test_routed_records_follow_their_own_profiles_redaction_policy(
            self, hermes_home, tmp_path, monkeypatch, launch_redacts, routed_opt_out, routed_redacted):
        """The listener thread formats every record after its profile scope is gone, so a routed profile's own
        agent.log was redacted by the LAUNCH profile's policy: raw credentials if only the launch opted out."""
        from agent import redact
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        monkeypatch.setattr(redact, "_REDACT_ENABLED", launch_redacts)
        monkeypatch.setattr(redact, "_ENV_POLICY_BY_HOME", {})
        monkeypatch.setattr(redact, "_CONFIG_POLICY_BY_HOME", {})
        routed = tmp_path / "profile-b"
        routed.mkdir()
        if routed_opt_out == "config":
            (routed / "config.yaml").write_text("security:\n  redact_secrets: false\n", encoding="utf-8")
        elif routed_opt_out == "env":
            (routed / ".env").write_text("HERMES_REDACT_SECRETS=false\n", encoding="utf-8")
        hermes_logging.setup_logging(hermes_home=hermes_home)
        assert hermes_logging.enable_profile_log_routing([hermes_home, routed]) is True
        routed_secret = "sk-proj-ROUTEDPROFILE" + "b" * 24
        launch_secret = "sk-proj-LAUNCHPROFILE" + "a" * 24

        logger = logging.getLogger("gateway.redaction-routing-test")
        token = set_hermes_home_override(routed)
        try:
            logger.warning("provider rejected key %s", routed_secret)
        finally:
            reset_hermes_home_override(token)
        logger.warning("launch key %s", launch_secret)
        hermes_logging.flush_log_queue()

        assert (routed_secret not in (routed / "logs" / "agent.log").read_text()) is routed_redacted
        assert (launch_secret not in (hermes_home / "logs" / "agent.log").read_text()) is launch_redacts

    def test_release_profile_log_handlers_closes_only_deleted_profile(self, hermes_home, tmp_path):
        """Profile deletion releases its routed log files without disturbing another profile."""
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        deleted_home = tmp_path / "profile-deleted"
        other_home = tmp_path / "profile-other"
        deleted_home.mkdir()
        other_home.mkdir()
        hermes_logging.setup_logging(hermes_home=hermes_home)
        assert hermes_logging.enable_profile_log_routing(
            [hermes_home, deleted_home, other_home]
        ) is True

        logger = logging.getLogger("agent.profile-delete-log-release")
        token = set_hermes_home_override(deleted_home)
        try:
            logger.warning("deleted profile log handles")
        finally:
            reset_hermes_home_override(token)
        token = set_hermes_home_override(other_home)
        try:
            logger.warning("other profile log handles")
        finally:
            reset_hermes_home_override(token)
        hermes_logging.flush_log_queue()

        routers = [
            handler for handler in hermes_logging._queued_file_handlers
            if isinstance(handler, hermes_logging._ProfileRoutingFileHandler)
        ]
        assert len(routers) == 2  # agent.log and errors.log
        assert all(deleted_home.resolve() in handler._profile_handlers for handler in routers)
        assert all(other_home.resolve() in handler._profile_handlers for handler in routers)

        assert hermes_logging.release_profile_log_handlers(deleted_home) == 2

        assert all(deleted_home.resolve() not in handler._profile_handlers for handler in routers)
        assert all(deleted_home.resolve() not in handler._profile_homes for handler in routers)
        assert all(other_home.resolve() in handler._profile_handlers for handler in routers)
        assert "other profile log handles" in (other_home / "logs" / "agent.log").read_text()
        assert "other profile log handles" in (other_home / "logs" / "errors.log").read_text()

    def test_a_second_home_routes_instead_of_stacking_an_unfiltered_handler(self, hermes_home, tmp_path):
        """A dashboard or serve backend builds agents for several profiles in ONE process, and each
        one calls setup_logging for its own home. The second home must get a router — a bare file
        handler beside the first home's would receive every profile's records."""
        from logging.handlers import RotatingFileHandler

        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        profile_home = tmp_path / "profile-b"
        profile_home.mkdir()
        hermes_logging.setup_logging(hermes_home=hermes_home)
        hermes_logging.setup_logging(hermes_home=profile_home)

        assert not [h for h in hermes_logging._queued_file_handlers if isinstance(h, RotatingFileHandler)], (
            "the second home must not add an unfiltered file handler")

        logger = logging.getLogger("agent.conversation_loop.second-home-test")
        token = set_hermes_home_override(profile_home)
        try:
            logger.info("turn of profile b")
        finally:
            reset_hermes_home_override(token)
        logger.info("turn of the launch profile")
        hermes_logging.flush_log_queue()

        a_log = (hermes_home / "logs" / "agent.log").read_text()
        b_log = (profile_home / "logs" / "agent.log").read_text()
        assert "turn of profile b" in b_log and "turn of profile b" not in a_log
        assert "turn of the launch profile" in a_log and "turn of the launch profile" not in b_log

    def test_setup_for_an_already_routed_home_adds_no_duplicate_writer(self, hermes_home, tmp_path):
        """Routing already on (multiplexed gateway, Desktop cron ticker): a profile's agent starting
        up must not add a second writer for its home on top of the router."""
        from logging.handlers import RotatingFileHandler

        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        profile_home = tmp_path / "profile-b"
        profile_home.mkdir()
        hermes_logging.setup_logging(hermes_home=hermes_home)
        assert hermes_logging.enable_profile_log_routing([hermes_home, profile_home]) is True
        hermes_logging.setup_logging(hermes_home=profile_home)

        assert not [h for h in hermes_logging._queued_file_handlers if isinstance(h, RotatingFileHandler)]
        token = set_hermes_home_override(profile_home)
        try:
            logging.getLogger("agent.conversation_loop.routed-home-test").info("once please")
        finally:
            reset_hermes_home_override(token)
        hermes_logging.flush_log_queue()

        assert (profile_home / "logs" / "agent.log").read_text().count("once please") == 1
        assert "once please" not in (hermes_home / "logs" / "agent.log").read_text()

    def test_a_component_log_added_after_routing_is_routed_too(self, hermes_home, tmp_path):
        """setup_logging(mode="gateway") for an already-known home AFTER a second home turned
        routing on: gateway.log must be a routed writer, not a bare handler taking every home."""
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        profile_home = tmp_path / "profile-b"
        profile_home.mkdir()
        hermes_logging.setup_logging(hermes_home=hermes_home)
        hermes_logging.setup_logging(hermes_home=profile_home)
        hermes_logging.setup_logging(hermes_home=hermes_home, mode="gateway")

        logger = logging.getLogger("gateway.run.routed-component-test")
        token = set_hermes_home_override(profile_home)
        try:
            logger.info("gw-b")
        finally:
            reset_hermes_home_override(token)
        logger.info("gw-a")
        hermes_logging.flush_log_queue()

        a_log = (hermes_home / "logs" / "gateway.log").read_text()
        assert "gw-a" in a_log and "gw-b" not in a_log
        assert "gw-b" in (profile_home / "logs" / "gateway.log").read_text()

    def test_profile_routing_falls_back_when_profile_home_deleted(
        self, hermes_home, tmp_path, capsys
    ):
        """A profile deleted underneath a long-lived dashboard must not loop.

        ``_profile_homes`` is a startup snapshot, so a ``hermes profile delete``
        leaves the routing set naming a home whose directory no longer exists.
        Records for that home must fall back to the default home instead of
        retrying (and stderr-spamming) the vanished logs/ path on every record
        (#103777).
        """
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        profile_home = tmp_path / "profile-deleted"
        profile_home.mkdir()
        hermes_logging.setup_logging(hermes_home=hermes_home)
        assert hermes_logging.enable_profile_log_routing(
            [hermes_home, profile_home]
        ) is True

        logger = logging.getLogger("cron.scheduler.profile-routing-deleted-test")
        # The default home's agent.log must exist before the fallback assertion
        # can mean anything (lazy-opening handlers may not have created it yet).
        logger.info("routing fallback default-home probe record")
        hermes_logging.flush_log_queue()
        default_log = hermes_home / "logs" / "agent.log"
        assert "default-home probe record" in default_log.read_text()

        token = set_hermes_home_override(profile_home)
        try:
            logger.info("profile-routed record before deletion")
        finally:
            reset_hermes_home_override(token)
        hermes_logging.flush_log_queue()
        assert "record before deletion" in (
            profile_home / "logs" / "agent.log"
        ).read_text()

        # `hermes profile delete` removes the home while the dashboard process
        # (and its static routing snapshot) keeps running.
        import shutil

        shutil.rmtree(profile_home)

        token = set_hermes_home_override(profile_home)
        try:
            logger.info("profile-routed record after deletion")
        finally:
            reset_hermes_home_override(token)
        hermes_logging.flush_log_queue()

        assert "record after deletion" in default_log.read_text()
        # The deleted profile's directory must not be resurrected on disk.
        assert not profile_home.exists()
        # No "--- Logging error ---" FileNotFoundError loop on stderr.
        assert "FileNotFoundError" not in capsys.readouterr().err

    @pytest.mark.parametrize("removal", ["tombstone", "rmtree", "logs-only"])
    def test_out_of_band_profile_delete_releases_routed_handler(
        self, hermes_home, capsys, liveness_clock, removal
    ):
        """A CLI delete tombstones then removes the home behind a running serve: the router must
        stop writing there on either signal alone and close the stale file, like an in-process
        delete. The rmtree case has no tombstone so it exercises the missing-dir branch; logs-only
        removes just logs/ of a live profile, whose records must still land somewhere."""
        import shutil

        from hermes_constants import (
            mark_named_profile_deleted, reset_hermes_home_override, set_hermes_home_override,
        )

        profile_home = (hermes_home / "profiles" / "worker").resolve()
        profile_home.mkdir(parents=True)
        hermes_logging.setup_logging(hermes_home=hermes_home)
        assert hermes_logging.enable_profile_log_routing([hermes_home, profile_home]) is True
        logger = logging.getLogger("cron.scheduler.out-of-band-delete-test")

        def emit(message):
            token = set_hermes_home_override(profile_home)
            try:
                logger.warning(message)
            finally:
                reset_hermes_home_override(token)
            hermes_logging.flush_log_queue()

        emit("before delete")
        routed = [h._profile_handlers[profile_home] for h in hermes_logging._queued_file_handlers
                  if isinstance(h, hermes_logging._ProfileRoutingFileHandler)]
        assert routed
        if removal == "tombstone":
            mark_named_profile_deleted(profile_home)
            liveness_clock()  # a tombstone alone is seen on the next interval check
        elif removal == "rmtree":
            shutil.rmtree(profile_home)  # caught by the write itself, inside the interval
        else:
            shutil.rmtree(profile_home / "logs")
        capsys.readouterr()
        for i in range(3):
            emit(f"after delete {i}")

        assert "Logging error" not in capsys.readouterr().err
        assert all(h.stream is None or h.stream.closed for h in routed), "stale profile log fd kept open"
        default_log = (hermes_home / "logs" / "agent.log").read_text(encoding="utf-8-sig")
        assert all(f"after delete {i}" in default_log for i in range(3))
        profile_log = profile_home / "logs" / "agent.log"
        assert not profile_log.exists() or "after delete" not in profile_log.read_text(encoding="utf-8-sig")

    @pytest.mark.parametrize("stream_closed_after_write", [False, True], ids=["kept-open", "closed-per-write"])
    def test_live_profile_liveness_checked_at_most_once_per_interval(
        self, hermes_home, liveness_clock, monkeypatch, stream_closed_after_write
    ):
        """A live routed profile must not pay the delete check (two stats) on every record.

        ``closed-per-write`` is how concurrent-log-handler behaves on Windows: the stream is
        closed after every write, which must not read as a skipped write.
        """
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        if stream_closed_after_write:
            real_emit = hermes_logging._ManagedRotatingFileHandler.emit

            def emit_then_close(handler, record):
                real_emit(handler, record)
                if handler.stream is not None:
                    handler.stream.close()
                    handler.stream = None

            monkeypatch.setattr(hermes_logging._ManagedRotatingFileHandler, "emit", emit_then_close)

        profile_home = (hermes_home / "profiles" / "worker").resolve()
        profile_home.mkdir(parents=True)
        hermes_logging.setup_logging(hermes_home=hermes_home)
        assert hermes_logging.enable_profile_log_routing([hermes_home, profile_home]) is True
        logger = logging.getLogger("cron.scheduler.liveness-rate-limit-test")
        calls = []
        real = hermes_logging.named_profile_is_deleted

        def counting(home):
            calls.append(home)
            return real(home)

        def emit_many(n):
            token = set_hermes_home_override(profile_home)
            try:
                for i in range(n):
                    logger.warning("live %d", i)
            finally:
                reset_hermes_home_override(token)
            hermes_logging.flush_log_queue()

        with patch.object(hermes_logging, "named_profile_is_deleted", counting):
            emit_many(5)
            first = len(calls)
            liveness_clock()
            emit_many(5)
        routers = sum(isinstance(h, hermes_logging._ProfileRoutingFileHandler)
                      for h in hermes_logging._queued_file_handlers)
        assert routers and first == routers, "first sighting checks once per router, then rate-limits"
        assert len(calls) == 2 * routers
        assert "live 4" in (profile_home / "logs" / "agent.log").read_text(encoding="utf-8-sig")

    def test_explicit_params_override_config(self, hermes_home):
        """Explicit function params take precedence over config.yaml."""
        import hermes_yaml as yaml
        config = {"logging": {"level": "DEBUG"}}
        (hermes_home / "config.yaml").write_text(yaml.safe_dump(config))

        hermes_logging.setup_logging(hermes_home=hermes_home, log_level="WARNING")

        agent_handlers = [
            h for h in hermes_logging._queued_file_handlers
            if isinstance(h, RotatingFileHandler)
            and "agent.log" in getattr(h, "baseFilename", "")
        ]
        assert agent_handlers[0].level == logging.WARNING





class TestSetupVerboseLogging:
    """setup_verbose_logging() adds a DEBUG-level console handler."""

    def test_adds_stream_handler(self, hermes_home):
        hermes_logging.setup_logging(hermes_home=hermes_home)
        hermes_logging.setup_verbose_logging()

        root = logging.getLogger()
        verbose_handlers = [
            h for h in root.handlers
            if isinstance(h, logging.StreamHandler)
            and not isinstance(h, RotatingFileHandler)
            and getattr(h, "_hermes_verbose", False)
        ]
        assert len(verbose_handlers) == 1
        assert verbose_handlers[0].level == logging.DEBUG



class TestAddRotatingHandler:
    """_add_rotating_handler() is idempotent and creates the directory."""


    def test_no_duplicate_for_same_path(self, tmp_path):
        log_path = tmp_path / "test.log"
        formatter = logging.Formatter("%(message)s")

        hermes_logging._add_rotating_handler(
            log_path,
            level=logging.INFO, max_bytes=1024, backup_count=1,
            formatter=formatter,
        )
        hermes_logging._add_rotating_handler(
            log_path,
            level=logging.INFO, max_bytes=1024, backup_count=1,
            formatter=formatter,
        )

        rotating_handlers = [
            h for h in hermes_logging._queued_file_handlers
            if isinstance(h, RotatingFileHandler)
        ]
        assert len(rotating_handlers) == 1
        # Clean up


    @pytest.mark.platforms("linux")
    def test_managed_mode_initial_open_sets_group_writable(self, tmp_path):
        log_path = tmp_path / "managed-open.log"
        formatter = logging.Formatter("%(message)s")

        old_umask = os.umask(0o022)
        try:
            with patch("hermes_cli.config.is_managed", return_value=True):
                hermes_logging._add_rotating_handler(
                    log_path,
                    level=logging.INFO, max_bytes=1024, backup_count=1,
                    formatter=formatter,
                )
        finally:
            os.umask(old_umask)

        assert log_path.exists()
        assert stat.S_IMODE(log_path.stat().st_mode) == 0o660



class TestWindowsConcurrentLogLockTimeout:
    """Windows concurrent-log-handler lock timeouts stay inside logging."""

    def _make_logger_and_handler(self, log_path: Path):
        logger = logging.getLogger(f"_test_concurrent_lock_timeout_{log_path.stem}")
        logger.handlers.clear()
        logger.propagate = False
        logger.setLevel(logging.INFO)

        handler = hermes_logging._ManagedRotatingFileHandler(
            str(log_path), maxBytes=1, backupCount=1, encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        return logger, handler

    @pytest.mark.platforms("windows")
    def test_helper_only_matches_windows_concurrent_lock_timeout(self):
        # Windows-only: concurrent-log-handler (and therefore its cross-process
        # lock timeout) is only installed on Windows — faking sys.platform
        # exercised the string check without the handler that raises it.
        assert hermes_logging._is_windows_concurrent_log_lock_timeout(
            RuntimeError("Cannot acquire lock after 20 attempts")
        )
        assert not hermes_logging._is_windows_concurrent_log_lock_timeout(
            RuntimeError("some other logging failure")
        )

    @pytest.mark.platforms("linux")
    def test_helper_never_matches_off_windows(self):
        # On POSIX the suppression must stay inert: stdlib RotatingFileHandler
        # is in use, so this RuntimeError text is never a CLH lock timeout.
        assert not hermes_logging._is_windows_concurrent_log_lock_timeout(
            RuntimeError("Cannot acquire lock after 20 attempts")
        )

    @pytest.mark.platforms("windows")
    def test_lock_timeout_routed_to_handle_error_is_suppressed(self, tmp_path, capsys):
        """Mirror CLH's real control flow.

        ``concurrent-log-handler``'s ``emit()`` wraps its whole body in
        ``try/except Exception: self.handleError(record)``, so the lock
        RuntimeError raised in ``_do_lock()`` is caught *inside* CLH and routed
        to ``handleError`` with the exception live in ``sys.exc_info()``.  We
        invoke ``handleError`` the same way CLH would and assert no traceback
        reaches stderr (the slash-worker surface) — but the suppression must
        still surface once through the logging system, not stay a black hole.

        Windows-only: the suppression is keyed on the real host, and only on
        Windows is the base handler CLH at all — the fake platform gave us the
        branch without the handler that raises."""
        logger, handler = self._make_logger_and_handler(tmp_path / "agent.log")
        record = logger.makeRecord(
            logger.name, logging.INFO, __file__, 0, "force rollover", (), None,
        )
        captured_warnings: list[logging.LogRecord] = []

        class _Capture(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                captured_warnings.append(record)

        listener = _Capture()
        logging.getLogger("hermes_logging").addHandler(listener)
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(hermes_logging, "_windows_lock_timeout_warned", False)
        try:
            try:
                raise RuntimeError("Cannot acquire lock after 20 attempts")
            except RuntimeError:
                handler.handleError(record)
            try:
                raise RuntimeError("Cannot acquire lock after 20 attempts")
            except RuntimeError:
                handler.handleError(record)

            captured = capsys.readouterr()
            assert "Cannot acquire lock after 20 attempts" not in captured.err
            assert "--- Logging error ---" not in captured.err
            # One-shot warning: the second suppressed emit must not re-warn.
            assert len(captured_warnings) == 1
            assert "concurrent-log-handler" in captured_warnings[0].getMessage()
        finally:
            monkeypatch.undo()
            logging.getLogger("hermes_logging").removeHandler(listener)
            logger.removeHandler(handler)
            handler.close()

    def test_lock_timeout_warning_is_one_shot(self, caplog):
        """The suppressed-timeout warning is exactly-once per process.

        Every emit after the first CLH lock failure raises the same
        RuntimeError, so warn-once is what keeps errors.log from being spammed
        as badly as the stderr noise the suppression replaces."""
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(hermes_logging, "_windows_lock_timeout_warned", False)
        try:
            with caplog.at_level(logging.WARNING, logger="hermes_logging"):
                hermes_logging._warn_windows_lock_timeout_once()
                hermes_logging._warn_windows_lock_timeout_once()
        finally:
            monkeypatch.undo()
        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(warnings) == 1
        assert "concurrent-log-handler" in warnings[0].getMessage()

    @pytest.fixture
    def fresh_logging(self):
        def load():
            spec = importlib.util.spec_from_file_location(
                "_hermes_logging_import_test", hermes_logging.__file__,
            )
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
        return load

    @pytest.mark.platforms("windows")
    def test_fresh_import_selects_working_concurrent_handler(self, tmp_path, fresh_logging):
        """Native locking must work at import, before the handler class is defined."""
        from concurrent_log_handler import ConcurrentRotatingFileHandler

        module = fresh_logging()
        assert module.RotatingFileHandler is ConcurrentRotatingFileHandler
        assert module._WINDOWS_CLH_FALLBACK is False
        assert module._WINDOWS_CLH_FALLBACK_REASON == ""

        log_path = tmp_path / "agent.log"
        handler = module._new_file_handler(
            log_path, level=logging.INFO, max_bytes=1, backup_count=1,
            formatter=logging.Formatter("%(message)s"),
        )
        try:
            for message in ("before rollover", "after rollover"):
                handler.handle(logging.LogRecord("test", logging.INFO, "", 0, message, (), None))
            handler.flush()
            assert log_path.read_text(encoding="utf-8-sig").splitlines() == ["after rollover"]
            assert (tmp_path / "agent.log.1").read_text(encoding="utf-8-sig").splitlines() == ["before rollover"]
        finally:
            handler.close()

    @pytest.mark.platforms("windows")
    def test_fresh_import_retains_lock_failure_and_writes_without_rollover(
        self, tmp_path, monkeypatch, fresh_logging,
    ):
        """A post-import platform fake misses both handler selection and fallback resets."""
        import portalocker
        from logging.handlers import RotatingFileHandler as StdlibRotatingFileHandler

        failure = ImportError("pywintypes is required for Win32Locker but not found")

        def fail_lock(stream, flags):
            raise failure

        monkeypatch.setattr(portalocker, "lock", fail_lock)
        module = fresh_logging()
        assert module.RotatingFileHandler is StdlibRotatingFileHandler
        assert module._WINDOWS_CLH_FALLBACK is True
        assert module._WINDOWS_CLH_FALLBACK_REASON == repr(failure)

        log_path = tmp_path / "agent.log"
        handler = module._new_file_handler(
            log_path, level=logging.INFO, max_bytes=1, backup_count=1,
            formatter=logging.Formatter("%(message)s"),
        )
        try:
            assert handler.maxBytes == 0
            assert handler.backupCount == 0
            for message in ("first message", "second message"):
                handler.handle(logging.LogRecord("test", logging.INFO, "", 0, message, (), None))
            handler.flush()
            assert log_path.read_text(encoding="utf-8-sig").splitlines() == ["first message", "second message"]
            assert not list(tmp_path.glob("agent.log.*"))
        finally:
            handler.close()



class TestReadLoggingConfig:
    """_read_logging_config() reads from config.yaml."""

    def test_returns_none_when_no_config(self, hermes_home):
        level, max_size, backup = hermes_logging._read_logging_config()
        assert level is None
        assert max_size is None
        assert backup is None

    def test_reads_logging_section(self, hermes_home):
        import hermes_yaml as yaml
        config = {"logging": {"level": "DEBUG", "max_size_mb": 10, "backup_count": 5}}
        (hermes_home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

        level, max_size, backup = hermes_logging._read_logging_config()
        assert level == "DEBUG"
        assert max_size == 10
        assert backup == 5



class TestExternalRotationRecovery:
    """_ManagedRotatingFileHandler recovers from external rotation.

    External rotation = anything that renames, unlinks, or replaces the
    log file without going through ``doRollover()``: logrotate, manual
    ``mv``, another process rotating under us, or a transient ``rm``.
    Before this fix the open file descriptor stayed pinned to the old
    inode forever, so every subsequent write went to the rotated backup
    instead of the file the operator expects to read.
    """

    def _make_handler(self, log_path: Path) -> hermes_logging._ManagedRotatingFileHandler:
        handler = hermes_logging._ManagedRotatingFileHandler(
            str(log_path), maxBytes=10 * 1024 * 1024, backupCount=3,
            encoding="utf-8",
        )
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter("%(message)s"))
        return handler

    def _emit(self, handler: logging.Handler, msg: str) -> None:
        record = logging.LogRecord(
            name="gateway.run", level=logging.INFO, pathname="", lineno=0,
            msg=msg, args=(), exc_info=None,
        )
        # Match the record factory that hermes_logging installs at import time.
        record.session_tag = ""
        handler.emit(record)
        hermes_logging.flush_log_queue()

    def test_recovers_after_external_rename(self, tmp_path):
        """logrotate-style external rename: ``mv gateway.log gateway.log.1``.

        Handler's fd was pinned to the renamed inode; new writes used to
        go to ``gateway.log.1`` forever.  After fix, the handler reopens
        ``gateway.log`` at the original path.
        """
        log_path = tmp_path / "gateway.log"
        rotated = tmp_path / "gateway.log.1"
        handler = self._make_handler(log_path)
        try:
            self._emit(handler, "before rotation")
            assert log_path.read_text(encoding="utf-8-sig") == "before rotation\n"

            # External rotation (NOT via handler.doRollover()).
            os.rename(log_path, rotated)
            assert not log_path.exists()

            self._emit(handler, "after rotation")

            # The new write should land in a freshly recreated gateway.log,
            # not appended to the rotated backup.
            assert log_path.exists(), "handler did not recreate gateway.log"
            assert log_path.read_text(encoding="utf-8-sig") == "after rotation\n"
            assert rotated.read_text(encoding="utf-8-sig") == "before rotation\n"
        finally:
            handler.close()


    def test_external_truncate_does_not_force_reopen(self, tmp_path):
        """``: > gateway.log`` keeps the same inode — no reopen needed.

        Truncation in place preserves the inode, so subsequent writes
        continue to the same file descriptor.  We assert the post-truncate
        content reflects the truncate (size shrinks) and then grows with
        new writes — i.e. the handler correctly does NOT detect this as
        an inode change.
        """
        log_path = tmp_path / "gateway.log"
        handler = self._make_handler(log_path)
        try:
            self._emit(handler, "AAAA" * 32)
            assert log_path.stat().st_size > 0

            with open(log_path, "w", encoding="utf-8"):
                pass  # truncate to zero
            assert log_path.stat().st_size == 0

            self._emit(handler, "after truncate")
            assert log_path.read_text(encoding="utf-8-sig") == "after truncate\n"
        finally:
            handler.close()


    def test_gateway_log_attached_after_external_rotation_then_re_setup(
        self, hermes_home,
    ):
        """End-to-end Allen-reproduction: gateway.log gets externally rotated,
        ``setup_logging(mode='gateway')`` is re-called, the handler keeps
        working.

        Reproduces Allen's symptom (gateway.log frozen mid-write, all gateway
        records leaking to agent.log) when something external rotates the
        file between setup_logging() calls.
        """
        hermes_logging.setup_logging(hermes_home=hermes_home, mode="gateway")
        gw_path = hermes_home / "logs" / "gateway.log"
        rotated = hermes_home / "logs" / "gateway.log.1"

        logging.getLogger("gateway.run").info("line BEFORE rotation")
        hermes_logging.flush_log_queue()
        assert "BEFORE rotation" in gw_path.read_text(encoding="utf-8-sig")

        # External actor renames the file out from under us.
        os.rename(gw_path, rotated)
        assert not gw_path.exists()

        # Caller (or some restart path) re-enters setup_logging.  This used
        # to silently no-op due to the per-path dedup check, leaving the
        # stale fd in place.
        hermes_logging.setup_logging(hermes_home=hermes_home, mode="gateway")

        logging.getLogger("gateway.run").info("line AFTER rotation")
        hermes_logging.flush_log_queue()

        # The new record must reach the live gateway.log, not the rotated
        # backup.  Allen's logs had everything past the rotation point
        # going into agent.log only, never gateway.log.
        assert gw_path.exists(), "gateway.log was never recreated"
        assert "AFTER rotation" in gw_path.read_text(encoding="utf-8-sig")
        assert "AFTER rotation" not in rotated.read_text(encoding="utf-8-sig")


def test_eio_from_file_handler_names_the_path_once_then_recovers(tmp_path, capsys):
    """A failing log destination is named once (no per-record traceback) and writes resume
    once the file is reachable again."""

    class _SickStream(io.TextIOBase):
        def writable(self):
            return True

        def write(self, *_a):
            raise OSError(5, "Input/output error")

        seek = tell = flush = write

    path = tmp_path / "agent.log"
    handler = hermes_logging._ManagedRotatingFileHandler(
        str(path), maxBytes=1024, backupCount=1, encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter("%(message)s"))
    try:
        handler.stream.close()
        handler.stream = _SickStream()
        for i in range(5):
            handler.handle(logging.LogRecord("t", logging.INFO, __file__, 0, f"sick {i}", (), None))
        err = capsys.readouterr().err
        assert "--- Logging error ---" not in err
        assert err.count(str(path)) == 1 and "Input/output error" in err

        # Stream dropped, so the next emit reopens the real file and logging resumes.
        handler.handle(logging.LogRecord("t", logging.INFO, __file__, 0, "recovered", (), None))
        assert "recovered" in path.read_text(encoding="utf-8")
    finally:
        handler.close()


@pytest.mark.parametrize("code", [errno.EIO, errno.ENOSPC])
def test_eio_after_successful_reopen_still_names_the_path_once(code, tmp_path, capsys):
    """The reported case: open() succeeds but every write/seek/flush raises EIO. Reopening must
    not re-arm the notice, or a stuck device prints the path once per record. A full disk is the
    same condition: a traceback per record buried the one line that named the cause."""

    class _SickStream(io.TextIOBase):
        def writable(self):
            return True

        def write(self, *_a):
            raise OSError(code, os.strerror(code))

        seek = tell = flush = write

    path = tmp_path / "agent.log"
    handler = hermes_logging._ManagedRotatingFileHandler(
        str(path), maxBytes=1024, backupCount=1, encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter("%(message)s"))
    try:
        handler._builtin_open = lambda *_a, **_kw: _SickStream()
        handler.stream.close()
        handler.stream = _SickStream()
        for i in range(25):
            handler.handle(logging.LogRecord("t", logging.INFO, __file__, 0, f"sick {i}", (), None))
        err = capsys.readouterr().err
        assert "--- Logging error ---" not in err
        assert err.count(str(path)) == 1
    finally:
        handler.close()


class _SickDiskStream(io.TextIOBase):
    """A stream whose every write/seek/flush reports a full disk, like a device out of space."""

    def writable(self):
        return True

    def write(self, *_a):
        from persistence.core.errors import DiskFull
        raise DiskFull("database or disk is full")

    seek = tell = flush = write


def test_disk_full_error_pauses_the_stream_once_instead_of_a_traceback_per_record(tmp_path, capsys):
    """The contract's ``DiskFull`` (not just a raw ``OSError``) is the same "every write fails"
    condition: the path is named once, the stale stream is dropped, and a recovered disk resumes
    writes instead of printing a traceback for each queued record."""
    from persistence.core.errors import DiskFull

    assert hermes_logging._is_unavailable_log_stream(DiskFull("database or disk is full"))
    assert hermes_logging._is_unavailable_log_stream(OSError(errno.EDQUOT, "quota exceeded"))
    assert not hermes_logging._is_unavailable_log_stream(OSError(errno.EAGAIN, "try again"))

    path = tmp_path / "agent.log"
    handler = hermes_logging._ManagedRotatingFileHandler(
        str(path), maxBytes=1024, backupCount=1, encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter("%(message)s"))
    try:
        handler.stream.close()
        handler.stream = _SickDiskStream()
        for i in range(10):
            handler.handle(logging.LogRecord("t", logging.INFO, __file__, 0, f"full {i}", (), None))
        err = capsys.readouterr().err
        assert "--- Logging error ---" not in err
        assert err.count(str(path)) == 1
        assert "disk is full" in err.lower()

        # The full stream was dropped, so the next record reopens the real file: recovery, not a
        # permanently silent log.
        handler.handle(logging.LogRecord("t", logging.INFO, __file__, 0, "recovered", (), None))
        assert "recovered" in path.read_text(encoding="utf-8")
    finally:
        handler.close()


def test_bounded_log_queue_drops_the_oldest_record_without_blocking_or_raising():
    """A storm (or a wedged listener) must cost records, never the emitting thread's progress or
    unbounded memory: the fixed-capacity queue accepts the newest record and discards the stalest."""
    queue = hermes_logging._BoundedLogQueue(maxsize=2)
    before = hermes_logging.dropped_log_record_count()

    for i in range(5):
        queue.put_nowait(f"record-{i}")  # never blocks, never raises

    assert queue.qsize() == 2
    assert [queue.get_nowait(), queue.get_nowait()] == ["record-3", "record-4"]
    assert hermes_logging.dropped_log_record_count() - before == 3


def test_bounded_log_queue_never_evicts_the_listener_sentinel():
    """Capacity must never cost the shutdown sentinel: a full queue still takes it, and the records
    that follow evict around it. Evicting (or refusing) it would leave ``QueueListener.stop()``
    joining a worker that never sees its sentinel — a hung shutdown on a full queue."""
    from logging.handlers import QueueListener

    sentinel = QueueListener._sentinel
    assert sentinel is hermes_logging._LISTENER_SENTINEL, "the queue must guard the stdlib's sentinel"
    queue = hermes_logging._BoundedLogQueue(maxsize=2)
    queue.put_nowait("record-0")
    queue.put_nowait("record-1")
    queue.put_nowait(sentinel)

    assert queue.qsize() == 3, "the sentinel was dropped (or displaced a record) at capacity"
    for i in range(2, 8):
        queue.put_nowait(f"record-{i}")  # the storm arrives after the sentinel, as at shutdown
        queued = list(queue.queue)
        assert sentinel in queued, f"record-{i} evicted the sentinel"
        assert queued.count(sentinel) == 1
        assert queue.qsize() == 3

    assert list(queue.queue)[1:] == ["record-6", "record-7"]


def test_bounded_log_queue_stop_joins_after_the_sentinel_lands_on_a_full_queue():
    """The regression the queue exists for: the sentinel is enqueued on a full queue and a storm
    follows it, as when logs keep arriving while shutdown starts. A real ``QueueListener`` must read
    it first — an evicted sentinel would leave its ``stop()`` joining a worker that never ends."""
    from logging.handlers import QueueListener

    class _RecordingHandler(logging.Handler):
        def __init__(self):
            super().__init__()
            self.records = []

        def emit(self, record):
            self.records.append(record)

    queue = hermes_logging._BoundedLogQueue(maxsize=2)
    queue.put_nowait("record-0")
    queue.put_nowait("record-1")
    queue.put_nowait(QueueListener._sentinel)
    for i in range(2, 8):
        queue.put_nowait(f"record-{i}")  # the storm arrives after the shutdown began

    handler = _RecordingHandler()
    listener = QueueListener(queue, handler)
    listener.start()
    stopper = threading.Thread(target=listener.stop, name="stopper", daemon=True)
    stopper.start()
    stopper.join(5.0)

    assert not stopper.is_alive(), "QueueListener.stop() hung on a sentinel the full queue lost"
    assert handler.records == [], "the listener consumed a record ahead of the shutdown sentinel"


class TestSafeStderr:
    """Tests for _safe_stderr() — Unicode tolerance on Windows console."""


    def test_wraps_non_utf8_stderr(self, monkeypatch):
        """On non-UTF-8 systems (e.g. Windows cp949), wraps stderr with UTF-8."""
        import io

        class FakeStderr:
            """Simulates a Windows stderr with legacy encoding."""
            encoding = "cp949"
            buffer = io.BytesIO()

            def write(self, s):
                pass

            def flush(self):
                pass

        fake = FakeStderr()
        monkeypatch.setattr(sys, "stderr", fake)
        result = hermes_logging._safe_stderr()
        # Should be a TextIOWrapper, not the original FakeStderr
        assert isinstance(result, io.TextIOWrapper)
        assert result.encoding == "utf-8"
        assert result.errors == "replace"
        handler = logging.StreamHandler(result)
        handler.handle(logging.LogRecord("unicode", logging.INFO, "", 0, "Session — 日本", (), None))
        handler.flush()
        assert fake.buffer.getvalue() == "Session — 日本\n".encode()



class TestLineBufferPipedStdout:
    """A piped stdout is line-buffered so headless log streams track the
    agent loop incrementally (#92281); a TTY stdout is left alone."""

    def _fake_stdout(self, isatty: bool):
        from unittest.mock import MagicMock

        stream = MagicMock()
        stream.isatty.return_value = isatty
        stream.reconfigure = MagicMock()
        return stream

    def test_tty_none_or_reconfigure_less_stdout_left_alone(self, monkeypatch):
        from types import SimpleNamespace

        tty = self._fake_stdout(isatty=True)
        monkeypatch.setattr(sys, "stdout", tty)
        hermes_logging._line_buffer_piped_stdout()
        tty.reconfigure.assert_not_called()

        monkeypatch.setattr(sys, "stdout", None)
        hermes_logging._line_buffer_piped_stdout()  # must not raise
        # A stream without reconfigure() (e.g. a print-redirect shim).
        monkeypatch.setattr(sys, "stdout", SimpleNamespace(isatty=lambda: False))
        hermes_logging._line_buffer_piped_stdout()

    def test_setup_logging_applies_it_to_piped_stdout(self, tmp_path, monkeypatch):
        stream = self._fake_stdout(isatty=False)
        monkeypatch.setattr(sys, "stdout", stream)
        hermes_logging.setup_logging(hermes_home=tmp_path, force=True)
        # setup_logging runs per AIAgent build: a second call must not re-flush/reconfigure.
        hermes_logging.setup_logging(hermes_home=tmp_path, force=True)
        stream.reconfigure.assert_called_once_with(line_buffering=True)


class TestRolloverPreservesLogOwnership:
    """#120151: the stdlib rollover opens a fresh ``agent.log`` owned by the rotating process; a root
    gateway sharing a profile's log with a worker on another uid must hand the new file back."""

    @staticmethod
    def _rolled_handler(log_path: Path):
        log_path.write_text("seed\n", encoding="utf-8")
        os.chmod(log_path, 0o640)
        handler = hermes_logging._ManagedRotatingFileHandler(
            str(log_path), maxBytes=1, backupCount=1, encoding="utf-8")
        try:
            handler.doRollover()
        finally:
            handler.close()

    @pytest.mark.platforms("linux", "macos")
    def test_rollover_hands_the_new_file_back_to_the_previous_owner(self, tmp_path, monkeypatch):
        log_path = tmp_path / "agent.log"
        chowned = []
        monkeypatch.setattr(os, "geteuid", lambda: 0)
        monkeypatch.setattr(os, "chown", lambda path, uid, gid: chowned.append((path, uid, gid)))
        # The owner handed back is whatever the PREVIOUS file carried, which on macOS/BSD
        # inherits the directory's group (tmp dirs are gid 0 there), not the process gid.
        log_path.write_text("seed\n", encoding="utf-8")
        before = os.stat(log_path)
        self._rolled_handler(log_path)
        assert chowned == [(str(log_path), before.st_uid, before.st_gid)]
        assert stat.S_IMODE(os.stat(log_path).st_mode) == 0o640

    @pytest.mark.platforms("linux", "macos")
    def test_rollover_survives_a_refused_chown(self, tmp_path, monkeypatch):
        """A log that cannot be chowned is still a working log: never raise out of a rollover."""
        log_path = tmp_path / "agent.log"
        monkeypatch.setattr(os, "geteuid", lambda: 0)

        def _refuse(*_args):
            raise OSError("operation not permitted")
        monkeypatch.setattr(os, "chown", _refuse)
        self._rolled_handler(log_path)
        assert log_path.exists()


def test_profile_router_never_holds_its_lock_while_taking_the_logging_module_lock(hermes_home, monkeypatch):
    """T23: uvicorn's ``dictConfig`` holds ``logging._lock`` and, in ``logging.shutdown``, waits on
    every handler's lock. The QueueListener thread routing a record to a not-yet-opened profile
    home built that home's file handler (``Handler.__init__`` takes ``logging._lock``) while
    ``Handler.handle`` held the router's lock: a lock-order deadlock that hung
    ``test_runtime_listener_supervision`` on CI. The router must take the module lock with no
    lock of its own held."""
    profile = hermes_home / "profiles" / "t23"
    (profile / "logs").mkdir(parents=True)
    hermes_home.joinpath("logs").mkdir(exist_ok=True)
    existing = RotatingFileHandler(str(hermes_home / "logs" / "agent.log"), encoding="utf-8")
    router = hermes_logging._ProfileRoutingFileHandler(existing, [profile])
    existing.close()
    building, real_new = threading.Event(), hermes_logging._new_file_handler

    def new_file_handler(*args, **kwargs):
        building.set()
        return real_new(*args, **kwargs)

    monkeypatch.setattr(hermes_logging, "_new_file_handler", new_file_handler)
    record = logging.LogRecord("t23", logging.ERROR, __file__, 1, "routed", None, None)
    record.hermes_home = str(profile)
    listener = threading.Thread(target=router.handle, args=(record,), daemon=True)
    with logging._lock:  # dictConfig's configure() holds this across _clearExistingHandlers()
        listener.start()
        assert building.wait(5)
        # logging.shutdown -> h.acquire(): must not wait on a listener blocked on our module lock.
        acquired = router.lock.acquire(timeout=2)
        if acquired:
            router.lock.release()
    listener.join(5)
    try:
        assert acquired, "router held its lock while waiting on logging._lock (dictConfig deadlock)"
        assert not listener.is_alive()
        assert "routed" in (profile / "logs" / "agent.log").read_text(encoding="utf-8")
    finally:
        router.close()


@pytest.mark.parametrize("closed_at", ["after_pick", "before_publish"])
def test_profile_router_close_is_never_undone_by_a_record_in_flight(hermes_home, monkeypatch, closed_at):
    """T23 follow-up: with no router lock across ``emit``, ``logging.shutdown`` (uvicorn's
    ``dictConfig``) can close the router and its per-home handler while a routed record is in
    flight. ``after_pick``: the record picked the per-home handler, then it was closed; a
    ``RotatingFileHandler`` in append mode reopens on emit, so the closed file came back (on
    Windows its lock then stays held and the profile's logs/ cannot be removed). ``before_publish``:
    the record built a new home's handler, and its ``setdefault`` landed in the closed router (a
    leaked fd). Real handlers; only the interleaving is forced."""
    profile = hermes_home / "profiles" / "t23b"
    (profile / "logs").mkdir(parents=True)
    hermes_home.joinpath("logs").mkdir(exist_ok=True)
    existing = RotatingFileHandler(str(hermes_home / "logs" / "agent.log"), encoding="utf-8")
    router = hermes_logging._ProfileRoutingFileHandler(existing, [profile])
    existing.close()
    profile_log = profile / "logs" / "agent.log"
    built = []
    if closed_at == "after_pick":
        router._handler_for_home(profile)  # the home's handler is open before the record arrives
        real_pick = router._handler_for_home

        def pick_then_shutdown(home):
            handler = real_pick(home)
            router.close()  # logging.shutdown runs between the pick and the write
            profile_log.unlink()
            return handler

        monkeypatch.setattr(router, "_handler_for_home", pick_then_shutdown)
    else:
        real_new = hermes_logging._new_file_handler

        def build_then_shutdown(*args, **kwargs):
            handler = real_new(*args, **kwargs)
            built.append(handler)
            if len(built) == 1:  # the routed home's build; a later default-home build is not raced
                router.close()  # logging.shutdown runs between the build and the publish
                profile_log.unlink()
            return handler

        monkeypatch.setattr(hermes_logging, "_new_file_handler", build_then_shutdown)
    record = logging.LogRecord("t23", logging.ERROR, __file__, 1, "in flight", None, None)
    record.hermes_home = str(profile)
    router.handle(record)
    assert not profile_log.exists(), "a closed per-home log file was reopened"
    assert router._profile_handlers == {}
    assert all(handler.stream is None for handler in built), "a handler built after close leaked its fd"


def test_router_never_builds_a_child_handler_under_a_lock_logging_shutdown_takes(hermes_home, monkeypatch):
    """CI run 39131422357 hung: the listener thread held the router's handler lock while building a
    child handler (which takes ``logging._lock``), while dictConfig held ``logging._lock`` inside
    ``logging.shutdown`` and waited on the router's lock. Both sides must finish."""
    profile_home = (hermes_home / "profiles" / "lockorder").resolve()
    (profile_home / "logs").mkdir(parents=True)
    (hermes_home / "logs").mkdir(exist_ok=True)
    existing = RotatingFileHandler(str(hermes_home / "logs" / "agent.log"), encoding="utf-8")
    router = hermes_logging._ProfileRoutingFileHandler(existing, [profile_home])
    existing.close()

    building, go = threading.Event(), threading.Event()
    real_new_file_handler = hermes_logging._new_file_handler

    def paused_new_file_handler(*args, **kwargs):
        building.set()
        go.wait(5)
        return real_new_file_handler(*args, **kwargs)  # Handler.__init__ takes logging._lock

    monkeypatch.setattr(hermes_logging, "_new_file_handler", paused_new_file_handler)
    record = logging.LogRecord("lockorder", logging.WARNING, __file__, 1, "routed", None, None)
    record.hermes_home = str(profile_home)
    holding_module_lock, emitter_released = threading.Event(), threading.Event()
    shutdown_got_router_lock = []

    def shutdown_like_dictconfig():
        # dictConfig.configure holds logging._lock -> _clearExistingHandlers -> logging.shutdown,
        # whose per-handler step is h.acquire(). Bounded here so a regression fails instead of
        # wedging the process (a real shutdown would block forever while holding logging._lock).
        with logging._lock:
            holding_module_lock.set()
            emitter_released.wait(5)
            got = router.lock.acquire(timeout=5)
            shutdown_got_router_lock.append(got)
            if got:
                try:
                    router.flush()
                    router.close()
                finally:
                    router.release()

    emitter = threading.Thread(target=router.handle, args=(record,), daemon=True)
    emitter.start()
    assert building.wait(5)
    clearer = threading.Thread(target=shutdown_like_dictconfig, daemon=True)
    clearer.start()
    assert holding_module_lock.wait(5)
    go.set()  # the emitter now heads for logging._lock, which the clearer holds
    emitter_released.set()
    clearer.join(10)
    emitter.join(10)
    for child in list(router._profile_handlers.values()):
        child.close()
    assert not clearer.is_alive() and not emitter.is_alive()
    assert shutdown_got_router_lock == [True], (
        "lock-order inversion: logging.shutdown (under logging._lock) could not take the router's "
        "lock while the router built a child handler (which needs logging._lock)")


def test_quiet_noisy_loggers_covers_httpx2():
    """mcp SDK >= 2.0 rides on ``httpx2``, whose INFO request lines interpolate the
    full URL (query credentials included) — it must be pinned at WARNING like httpx
    (issue #133713)."""
    hermes_logging._quiet_noisy_loggers()
    assert logging.getLogger("httpx2").level == logging.WARNING


@pytest.mark.asyncio
async def test_aiohttp_access_line_never_writes_a_query_credential_to_disk(hermes_home):
    """The listener serving multiplexed profiles logs every request target with aiohttp's default
    access logger, so a webhook's query-string auth (BlueBubbles ``?password=``) reached agent.log
    despite the adapter's own ``access_log=None`` (#143550)."""
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    hermes_logging.setup_logging(hermes_home=hermes_home)
    secret = "s3cr3t" + "P4ss" + "w0rd"
    app = web.Application()
    app.router.add_post("/p/work/bluebubbles-webhook", lambda _req: web.Response(text="ok"))
    async with TestClient(TestServer(app)) as client:
        resp = await client.post(f"/p/work/bluebubbles-webhook?password={secret}&event=new-message")
        assert resp.status == 200
    hermes_logging.flush_log_queue()

    log = (hermes_home / "logs" / "agent.log").read_text(encoding="utf-8-sig")
    assert "/p/work/bluebubbles-webhook?password=***&event=new-message" in log
    assert secret not in log


def test_strict_url_pass_covers_absolute_urls_on_every_log_line():
    """A log file is a persistence sink (#133713): an absolute URL's credential params are masked on
    every logger, not only aiohttp's access line (whose relative request target keeps its own pass)."""
    from agent.redact import RedactingFormatter

    fmt = RedactingFormatter("%(message)s")
    line = "open https://example.com/magic?token=abcdef123456 to continue"
    for name in ("aiohttp.access", "gateway.run"):
        formatted = fmt.format(logging.LogRecord(name, logging.INFO, __file__, 1, line, None, None))
        assert formatted == "open https://example.com/magic?token=*** to continue", name
