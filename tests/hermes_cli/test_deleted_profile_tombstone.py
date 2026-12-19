"""Deleted named profiles must stay gone until explicitly recreated.

A live serve/logging process can mkdir ``profiles/<name>/logs`` after
``hermes profile delete`` removes the tree. That empty shell then
reappears in ``hermes profile list`` and Desktop Bot Mode. These tests
lock the tombstone + no-mkdir contract without depending on Desktop.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from unittest.mock import patch

import pytest

from cron.cancellation import request_cancel
from cron.job_args import _validate_cron_script_path
from cron.scheduler_delivery import BOT_CHAT_PLATFORM, cron_delivery_targets
from hermes_cli.config import ensure_hermes_home
from hermes_cli.profiles import (
    backfill_profile_envs,
    create_profile,
    delete_profile,
    list_profile_names,
    list_profiles,
    profile_exists,
    profiles_to_serve,
    resolve_profile_env,
    set_active_profile,
)
from hermes_constants import (
    named_profile_home,
    reset_hermes_home_override,
    set_hermes_home_override,
)
from hermes_logging import setup_logging
from tests.fixtures.dead_profile_home import stale_writer_shell


@pytest.fixture()
def profile_env(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    default_home = tmp_path / ".hermes"
    default_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(default_home))
    return tmp_path


def _named_homes(tmp_path: Path) -> list[str]:
    return [info.name for info in list_profiles() if not info.is_default]


def _delete(name: str) -> None:
    with patch("hermes_cli.profiles._cleanup_gateway_service"), patch(
        "hermes_cli.profiles._stop_profile_backends"
    ):
        delete_profile(name, yes=True)


class TestDeletedProfileTombstone:
    def test_delete_then_logging_setup_does_not_recreate_home(self, profile_env, monkeypatch):
        profile_dir = create_profile("worker", no_alias=True, no_skills=True)
        with patch("hermes_cli.profiles._cleanup_gateway_service"), patch(
            "hermes_cli.profiles._stop_profile_backends"
        ):
            delete_profile("worker", yes=True)

        assert not profile_dir.exists()
        assert "worker" not in _named_homes(profile_env)

        monkeypatch.setenv("HERMES_HOME", str(profile_dir))
        with pytest.raises(FileNotFoundError, match="Named profile home does not exist"):
            setup_logging(hermes_home=profile_dir, force=True)

        assert not profile_dir.exists()
        monkeypatch.setenv("HERMES_HOME", str(profile_env / ".hermes"))
        assert "worker" not in _named_homes(profile_env)

    def test_late_reasoning_caps_save_does_not_recreate_deleted_home(self, profile_env):
        """A daemon retaining a deleted profile context must not recreate its cache tree."""
        from hermes_cli import models_reasoning_caps

        profile_dir = create_profile("worker", no_alias=True, no_skills=True)
        _delete("worker")

        token = set_hermes_home_override(profile_dir)
        try:
            models_reasoning_caps._save_reasoning_caps_disk(
                "https://example.test/v1/models",
                {"example/model": {"supports_reasoning": True}},
            )
        finally:
            reset_hermes_home_override(token)

        assert not profile_dir.exists()

    def test_plugin_data_write_after_a_real_delete_does_not_recreate_home(self, profile_env):
        """A session still bound to the profile writes plugin data after ``profile delete``."""
        from plugins.plugin_storage import plugin_data_dir

        profile_dir = create_profile("worker", no_alias=True, no_skills=True)
        token = set_hermes_home_override(profile_dir)
        try:
            plugin_data_dir("probe")
            _delete("worker")
            with pytest.raises(FileNotFoundError, match="Named profile home does not exist"):
                plugin_data_dir("probe")
        finally:
            reset_hermes_home_override(token)

        assert not profile_dir.exists()
        assert "worker" not in _named_homes(profile_env)

    def test_lease_writers_after_a_real_delete_do_not_recreate_home(self, profile_env):
        """A session lease and a Bot Chat wait pin the home before ``profile delete`` and touch it after (#97347)."""
        from bots.live_delivery import cancel_queued_delivery
        from hermes_cli.active_sessions import active_session_registry_snapshot, try_acquire_active_session

        profile_dir = create_profile("worker", no_alias=True, no_skills=True)
        lease, refusal = try_acquire_active_session(
            session_id="s1", surface="cli", config={}, registry_home=profile_dir)
        assert refusal is None
        _delete("worker")

        lease.release()  # the registry went with the profile, so the lease is released, not retried forever
        assert lease.released
        for late_write in (
            lambda: active_session_registry_snapshot(profile_dir),
            lambda: cancel_queued_delivery(profile_dir, "a" * 32, error="gone", reason="gone"),
        ):
            with contextlib.suppress(FileNotFoundError):  # a refusal is fine; recreating the home is not
                late_write()
            assert not profile_dir.exists()
        assert "worker" not in _named_homes(profile_env)

    def test_cron_writes_after_a_real_delete_stay_out_of_a_leftover_shell(self, profile_env):
        """A shell left under the tombstone (a failed rmtree, an older writer) is not ticked or written into."""
        from cron import jobs
        from cron.scheduler_provider import _existing_profile_homes

        profile_dir = create_profile("worker", no_alias=True, no_skills=True)
        _delete("worker")
        profile_dir.mkdir()

        assert _existing_profile_homes([("worker", profile_dir)]) == []
        with jobs.use_cron_store(profile_dir):
            jobs.record_ticker_heartbeat()  # best-effort: swallows its write failure
        assert list(profile_dir.iterdir()) == []

    # A cancel request raises; the script validator answers with an error string, as for any bad path.
    @pytest.mark.parametrize("late_write", [
        pytest.param(lambda: str(pytest.raises(FileNotFoundError, request_cancel, "e" * 32).value), id="cancel-marker"),
        pytest.param(lambda: _validate_cron_script_path("probe.sh"), id="scripts-dir"),
    ])
    def test_cron_writers_refuse_a_leftover_shell(self, profile_env, late_write):
        profile_dir = create_profile("worker", no_alias=True, no_skills=True)
        _delete("worker")
        profile_dir.mkdir()

        token = set_hermes_home_override(profile_dir)
        try:
            refusal = late_write()
        finally:
            reset_hermes_home_override(token)
        assert "Named profile home does not exist" in refusal
        assert list(profile_dir.iterdir()) == []

    def test_atomic_cache_write_allows_live_profile_home(self, profile_env):
        from hermes_cli.models import _write_json_cache

        profile_dir = create_profile("worker", no_alias=True, no_skills=True)
        cache_path = profile_dir / "cache" / "models.json"

        _write_json_cache(cache_path, {"cached": True})

        assert cache_path.read_text(encoding="utf-8") == '{\n  "cached": true\n}'

    def test_atomic_cache_write_allows_unrelated_profiles_path(self, tmp_path):
        from hermes_cli.models import _write_json_cache

        cache_path = tmp_path / "custom" / "profiles" / "cache" / "models.json"

        _write_json_cache(cache_path, {"cached": True})

        assert cache_path.read_text(encoding="utf-8") == '{\n  "cached": true\n}'

    def test_empty_shell_after_delete_is_not_listed_or_served(self, profile_env):
        profile_dir = create_profile("worker", no_alias=True, no_skills=True)
        with patch("hermes_cli.profiles._cleanup_gateway_service"), patch(
            "hermes_cli.profiles._stop_profile_backends"
        ):
            delete_profile("worker", yes=True)

        stale_writer_shell(profile_dir)  # what a pre-guard stale mkdir left: the directory itself
        (profile_dir / "state.db").write_bytes(b"")

        assert "worker" not in _named_homes(profile_env)
        served = [name for name, _ in profiles_to_serve(True)]
        assert "worker" not in served
        # The name-only hot path (cron Bot Chat targets, kanban profile hints)
        # honors the same tombstone: a recreated shell must not resurface as a
        # `bot-chat:worker` delivery target.
        assert "worker" not in list_profile_names()
        assert f"{BOT_CHAT_PLATFORM}:worker" not in [t["id"] for t in cron_delivery_targets()]

    def test_tombstoned_home_is_not_bootstrapped(self, profile_env, monkeypatch):
        profile_dir = create_profile("worker", no_alias=True, no_skills=True)
        with patch("hermes_cli.profiles._cleanup_gateway_service"), patch(
            "hermes_cli.profiles._stop_profile_backends"
        ):
            delete_profile("worker", yes=True)
        stale_writer_shell(profile_dir)

        monkeypatch.setenv("HERMES_HOME", str(profile_dir))
        with pytest.raises(FileNotFoundError, match="Named profile home does not exist"):
            ensure_hermes_home()
        assert not (profile_dir / "sessions").exists()

    def test_create_after_delete_clears_tombstone(self, profile_env):
        create_profile("worker", no_alias=True, no_skills=True)
        with patch("hermes_cli.profiles._cleanup_gateway_service"), patch(
            "hermes_cli.profiles._stop_profile_backends"
        ):
            delete_profile("worker", yes=True)

        recreated = create_profile("worker", no_alias=True, no_skills=True)
        assert recreated.is_dir()
        assert "worker" in _named_homes(profile_env)

    def test_delete_releases_this_process_session_db(self, profile_env):
        from persistence_assembly import close_all_stores, open_persistence, profile_scope
        from tests.fixtures.storage_holder import raw_holder

        profile_dir = create_profile("worker", no_alias=True, no_skills=True)
        try:
            with open_persistence(profile_scope(home=profile_dir)) as store:
                held = raw_holder(store)
                assert held._conn is not None
                _delete("worker")
                assert held._conn is None
            recreated = create_profile("worker", no_alias=True, no_skills=True)
            with open_persistence(profile_scope(home=recreated)) as store:
                assert raw_holder(store)._conn is not None
        finally:
            close_all_stores()

    def test_profile_exists_is_false_for_tombstoned_shell(self, profile_env):
        profile_dir = create_profile("worker", no_alias=True, no_skills=True)
        assert profile_exists("worker") is True
        _delete("worker")
        stale_writer_shell(profile_dir)

        assert profile_exists("worker") is False
        with pytest.raises(FileNotFoundError, match="does not exist"):
            set_active_profile("worker")
        with pytest.raises(FileNotFoundError, match="does not exist"):
            resolve_profile_env("worker")

    def test_backfill_skips_tombstoned_directory(self, profile_env):
        profile_dir = create_profile("worker", no_alias=True, no_skills=True)
        _delete("worker")
        stale_writer_shell(profile_dir)
        (profile_env / ".hermes" / ".env").write_text(
            "OPENROUTER_API_KEY=root-key\n", encoding="utf-8"
        )

        backfilled = backfill_profile_envs(quiet=True)

        assert "worker" not in backfilled
        assert not (profile_dir / ".env").exists()

    def test_marker_less_shell_is_not_a_profile(self, profile_env):
        """A ``profiles/<name>`` dir with no identity file (a pre-tombstone ghost shell left by a
        cron ticker, or a stray infrastructure dir) is not listed, served, or seeded with the
        default install's ``.env`` — that seeding is what legitimised ghosts on ``hermes update``
        (#95188 path D, #94823, #99392). ``profile create`` may take the name back."""
        default_env = profile_env / ".hermes" / ".env"
        default_env.write_text("OPENAI_API_KEY=sk-real\n", encoding="utf-8")
        shell = profile_env / ".hermes" / "profiles" / "ghost"
        (shell / "cron").mkdir(parents=True)
        (shell / "cron" / "ticker_heartbeat").write_text("1\n", encoding="utf-8")
        legacy = profile_env / ".hermes" / "profiles" / "legacy"
        legacy.mkdir()
        (legacy / "state.db").write_bytes(b"")

        assert backfill_profile_envs(quiet=True) == ["legacy"]
        assert not (shell / ".env").exists()
        assert _named_homes(profile_env) == ["legacy"]
        assert [name for name, _ in profiles_to_serve(True)] == ["default", "legacy"]
        # ``hermes --profile ghost serve`` (a stale Desktop boot target) must not start a backend
        # in the shell — its ensure_hermes_home() would rebuild the full profile tree.
        assert not profile_exists("ghost")
        with pytest.raises(FileNotFoundError):
            resolve_profile_env("ghost")
        assert Path(resolve_profile_env("legacy")) == legacy

        # A live marker-less dir may still hold user files: ``profile create`` must fail closed,
        # naming the stray dir, and leave every byte in place (never rmtree a non-tombstoned dir).
        (shell / "skills" / "my-skill").mkdir(parents=True)
        (shell / "skills" / "my-skill" / "SKILL.md").write_text("# mine\n", encoding="utf-8")
        with pytest.raises(FileExistsError, match=str(shell)):
            create_profile("ghost", no_alias=True, no_skills=True)
        assert (shell / "skills" / "my-skill" / "SKILL.md").exists()
        assert "ghost" not in _named_homes(profile_env)

    def test_dangling_symlink_marker_is_still_identity(self, profile_env):
        """A profile whose only marker is a dangling symlinked ``config.yaml`` (clone/migration
        leftover) stays resolvable: ``is_file()`` follows links and would make it invisible."""
        legacy = profile_env / ".hermes" / "profiles" / "legacy"
        legacy.mkdir(parents=True)
        (legacy / "config.yaml").symlink_to(profile_env / "gone" / "config.yaml")
        assert profile_exists("legacy")
        assert Path(resolve_profile_env("legacy")) == legacy

    def test_create_after_delete_replaces_empty_shell(self, profile_env):
        profile_dir = create_profile("worker", no_alias=True, no_skills=True)
        _delete("worker")
        stale_writer_shell(profile_dir)
        (profile_dir / "logs").mkdir()

        recreated = create_profile("worker", no_alias=True, no_skills=True)
        assert recreated.is_dir()
        assert "worker" in _named_homes(profile_env)

    @pytest.mark.parametrize("leftover", ["config.yaml", ".env"])
    def test_create_after_delete_refuses_when_identity_files_remain(
        self, profile_env, leftover
    ):
        profile_dir = create_profile("worker", no_alias=True, no_skills=True)
        _delete("worker")
        stale_writer_shell(profile_dir)
        leftover_path = profile_dir / leftover
        leftover_path.write_text("keep-me\n", encoding="utf-8")

        # Tombstoned + identity = a delete that did not finish: name it and the retry (#141466).
        with pytest.raises(FileExistsError, match="Deletion of profile .worker. did not finish"):
            create_profile("worker", no_alias=True, no_skills=True)

        assert leftover_path.read_text(encoding="utf-8") == "keep-me\n"
        assert leftover_path.exists()


class TestNamedProfileHome:
    def test_logs_under_named_profile_resolve_to_profile_home(self, tmp_path):
        # tmp_path acts as a real Hermes home (Docker/custom layout): it
        # carries a home marker file, so profiles/ under it is canonical.
        (tmp_path / "config.yaml").write_text("{}\n", encoding="utf-8")
        worker = tmp_path / "profiles" / "worker"
        assert named_profile_home(worker / "logs") == worker
        assert named_profile_home(worker) == worker

    def test_dot_hermes_layout_resolves_without_markers(self, tmp_path):
        worker = tmp_path / ".hermes" / "profiles" / "worker"
        assert named_profile_home(worker / "logs") == worker
        assert named_profile_home(worker) == worker

    def test_default_home_with_profiles_in_path_is_not_named(self, tmp_path):
        default_home = tmp_path / "foo" / "profiles" / "notahome" / ".hermes"
        assert named_profile_home(default_home) is None
        assert named_profile_home(default_home / "logs") is None

    def test_unrelated_profiles_dir_is_not_named(self, tmp_path):
        # Review point 1 regression: a custom home like
        # /srv/profiles/buildcache must NOT be treated as a named profile —
        # its parent is not a Hermes home, so logging must keep mkdir-ing.
        custom_home = tmp_path / "srv" / "profiles" / "buildcache"
        assert named_profile_home(custom_home) is None
        assert named_profile_home(custom_home / "logs") is None

    def test_unrelated_profiles_dir_still_mkdirs(self, tmp_path):
        from hermes_constants import mkdir_under_hermes_home

        custom_home = tmp_path / "srv" / "profiles" / "buildcache"
        log_dir = mkdir_under_hermes_home(custom_home / "logs")
        assert log_dir.is_dir()

    def test_setup_logging_under_unrelated_profiles_dir_succeeds(self, tmp_path):
        # End-to-end shape of the point-1 regression: setup_logging on a
        # non-profile custom home whose path contains a 'profiles' segment
        # must create the log dir instead of raising FileNotFoundError.
        custom_home = tmp_path / "srv" / "profiles" / "buildcache"
        custom_home.mkdir(parents=True)
        log_dir = setup_logging(hermes_home=custom_home, force=True)
        assert log_dir == custom_home / "logs"
        assert log_dir.is_dir()

    def test_tombstone_dir_marks_profiles_root(self, tmp_path):
        # A profiles/.deleted directory is only ever created by
        # `hermes profile delete` — its presence alone anchors recognition,
        # so tombstones are honored even when root markers are missing.
        profiles_dir = tmp_path / "opt" / "profiles"
        (profiles_dir / ".deleted").mkdir(parents=True)
        worker = profiles_dir / "worker"
        assert named_profile_home(worker / "logs") == worker


class TestMkdirBoundaryNeverRecreatesNamedHome:
    @staticmethod
    def _after_liveness_check(monkeypatch, action, site=None):
        """Run *action* right after the first liveness check, or the first one *site* makes."""
        import sys

        import hermes_constants

        real = hermes_constants.assert_named_profile_home_live
        fired = []

        def check_then_act(path):
            home = real(path)
            if not fired and site in (None, sys._getframe(1).f_code.co_name):
                fired.append((path, home))
                action()
            return home

        monkeypatch.setattr(hermes_constants, "assert_named_profile_home_live", check_then_act)
        return fired

    def test_config_save_after_a_rename_leaves_no_duplicate_under_the_old_name(self, profile_env, monkeypatch):
        from hermes_cli.profiles import rename_profile
        from hermes_constants import named_profile_is_live
        from utils.files import atomic_roundtrip_yaml_save

        old = create_profile("before", no_alias=True, no_skills=True)
        for name in ("_cleanup_gateway_service", "_maybe_unregister_gateway_service", "_stop_bot_desktop",
                     "_maybe_register_gateway_service"):
            monkeypatch.setattr(f"hermes_cli.profiles.{name}", lambda *_a, **_k: None)
        monkeypatch.setattr("hermes_cli.profiles.check_alias_collision", lambda _name: "skip")
        fired = self._after_liveness_check(monkeypatch, lambda: rename_profile("before", "after"))

        with pytest.raises(FileNotFoundError):
            atomic_roundtrip_yaml_save(old / "config.yaml", {"model": {"default": "late-writer"}})

        assert fired and not old.exists() and not named_profile_is_live(old)
        assert _named_homes(profile_env) == ["after"]

    def test_nested_write_after_a_delete_does_not_recreate_the_home(self, profile_env, monkeypatch):
        from hermes_constants import mkdir_under_hermes_home

        profile_dir = create_profile("worker", no_alias=True, no_skills=True)
        fired = self._after_liveness_check(monkeypatch, lambda: _delete("worker"))

        with pytest.raises(FileNotFoundError):
            mkdir_under_hermes_home(profile_dir / "cache" / "deep")

        assert fired and not profile_dir.exists()
        assert "worker" not in _named_homes(profile_env)

    @pytest.mark.parametrize("move", ("rename", "delete"))
    @pytest.mark.parametrize("site", (
        pytest.param(None, id="first-check"),
        # The move lands after mkdir_under_hermes_home classified the home as live, so only its own
        # missing-home branch keeps the old name from coming back with a SOUL.md.
        pytest.param("mkdir_under_hermes_home", id="boundary-check"),
    ))
    def test_home_initialization_after_a_move_does_not_recreate_the_home(self, profile_env, monkeypatch, site, move):
        from hermes_cli import config
        from hermes_cli.config_home import HomeInitializationError
        from hermes_cli.profiles import rename_profile
        from hermes_constants import named_profile_is_live

        old = create_profile("before", no_alias=True, no_skills=True)
        for name in ("_cleanup_gateway_service", "_maybe_unregister_gateway_service", "_stop_bot_desktop",
                     "_maybe_register_gateway_service"):
            monkeypatch.setattr(f"hermes_cli.profiles.{name}", lambda *_a, **_k: None)
        monkeypatch.setattr("hermes_cli.profiles.check_alias_collision", lambda _name: "skip")
        monkeypatch.setattr(config, "get_hermes_home", lambda: old)
        config._HERMES_HOME_ENSURED.difference_update({str(old), str(old.resolve())})
        action = (lambda: rename_profile("before", "after")) if move == "rename" else (lambda: _delete("before"))
        fired = self._after_liveness_check(monkeypatch, action, site=site)

        with pytest.raises(HomeInitializationError):
            config.ensure_hermes_home()

        assert fired == [(old, old)]
        assert not old.exists() and not named_profile_is_live(old)
        assert _named_homes(profile_env) == (["after"] if move == "rename" else [])
        if move == "rename":
            assert named_profile_is_live(old.with_name("after"))

    def test_custom_root_losing_its_marker_mid_call_does_not_recreate_the_home(self, tmp_path, monkeypatch):
        from hermes_constants import mkdir_under_hermes_home

        root = tmp_path / "custom"
        home = root / "profiles" / "worker"
        home.mkdir(parents=True)
        (root / "config.yaml").write_text("x", encoding="utf-8")

        def delete_marker_and_home():
            (root / "config.yaml").unlink()
            home.rmdir()

        fired = self._after_liveness_check(monkeypatch, delete_marker_and_home)
        with pytest.raises(FileNotFoundError):
            mkdir_under_hermes_home(home / "logs")
        assert fired and not home.exists()

    def test_regular_file_at_named_home_is_not_a_successful_mkdir(self, profile_env):
        from hermes_constants import mkdir_under_hermes_home

        home = create_profile("worker", no_alias=True, no_skills=True)
        home.rename(home.with_name("moved"))
        home.write_text("not a directory", encoding="utf-8")
        with pytest.raises(FileExistsError):
            mkdir_under_hermes_home(home)
        assert home.read_text(encoding="utf-8") == "not a directory"

    def test_live_named_home_creates_only_below_it(self, profile_env, monkeypatch):
        from hermes_constants import mkdir_under_hermes_home

        profile_dir = create_profile("worker", no_alias=True, no_skills=True)
        before = sorted(p.name for p in profile_dir.iterdir())
        assert mkdir_under_hermes_home(profile_dir) == profile_dir
        assert sorted(p.name for p in profile_dir.iterdir()) == before

        deep = profile_dir / "a" / "b" / "c"
        assert mkdir_under_hermes_home(deep) == deep and deep.is_dir()

        monkeypatch.chdir(profile_env / ".hermes")
        relative = Path("profiles") / "worker" / "rel" / "d"
        assert mkdir_under_hermes_home(relative) == relative and (profile_dir / "rel" / "d").is_dir()

    def test_default_home_still_creates_missing_parents(self, profile_env):
        from hermes_constants import mkdir_under_hermes_home

        nested = profile_env / ".hermes" / "x" / "y"
        assert mkdir_under_hermes_home(nested) == nested and nested.is_dir()


class TestMkdirBoundaryElevatedGrantSelection:
    @pytest.fixture()
    def granted(self, monkeypatch):
        import hermes_dir_acl

        calls = []
        monkeypatch.setattr(hermes_dir_acl, "process_is_elevated", lambda: True)
        monkeypatch.setattr(hermes_dir_acl, "_granted", set())
        monkeypatch.setattr(hermes_dir_acl, "grant_user_access", lambda p, **_k: calls.append(Path(p)) or True)
        return calls

    @staticmethod
    def _forget_creation(granted):
        import hermes_dir_acl

        granted.clear()
        hermes_dir_acl._granted.clear()

    def test_the_home_as_target_is_repaired_once_and_never_created(self, profile_env, granted, monkeypatch):
        from hermes_constants import mkdir_under_hermes_home

        home = create_profile("worker", no_alias=True, no_skills=True)
        self._forget_creation(granted)
        assert mkdir_under_hermes_home(home) == home and mkdir_under_hermes_home(home) == home
        assert granted == [home]

        fired = TestMkdirBoundaryNeverRecreatesNamedHome._after_liveness_check(monkeypatch, lambda: _delete("worker"))
        mkdir_under_hermes_home(home)
        assert fired and not home.exists() and granted == [home]

    def test_existing_ancestors_are_not_granted_on_the_way_to_the_leaf(self, profile_env, granted):
        from hermes_constants import mkdir_under_hermes_home

        home = create_profile("worker", no_alias=True, no_skills=True)
        (home / "cache" / "media").mkdir(parents=True)
        self._forget_creation(granted)

        mkdir_under_hermes_home(home / "cache" / "media" / "new" / "leaf")
        assert granted == [home / "cache" / "media" / "new", home / "cache" / "media" / "new" / "leaf"]
        mkdir_under_hermes_home(home / "cache" / "media")
        mkdir_under_hermes_home(home / "cache" / "media")
        assert granted[2:] == [home / "cache" / "media"]

    def test_dotdot_through_a_missing_dir_never_repairs_the_home_tree(self, profile_env, granted):
        from hermes_constants import mkdir_under_hermes_home

        home = create_profile("worker", no_alias=True, no_skills=True)
        self._forget_creation(granted)

        target = home / "missing" / ".." / "dest"
        assert mkdir_under_hermes_home(target).is_dir()
        assert granted == [home / "missing", target]

    @pytest.mark.parametrize("racer", ["dir", "file"])
    def test_a_leaf_created_after_its_parent_still_goes_through_mkdir(self, profile_env, granted, monkeypatch, racer):
        import hermes_constants
        from hermes_constants import mkdir_under_hermes_home

        home = create_profile("worker", no_alias=True, no_skills=True)
        self._forget_creation(granted)
        leaf = home / "new" / "leaf"
        real = hermes_constants._mkdir_below_home

        def parent_then_race(h, path):
            real(h, path)
            if path == leaf.parent:
                leaf.mkdir() if racer == "dir" else leaf.write_text("x", encoding="utf-8")

        monkeypatch.setattr(hermes_constants, "_mkdir_below_home", parent_then_race)
        if racer == "file":
            with pytest.raises(FileExistsError):
                mkdir_under_hermes_home(leaf)
        else:
            mkdir_under_hermes_home(leaf)
            assert granted == [leaf.parent, leaf]

    def test_dotdot_after_a_symlink_follows_the_link_like_mkdir(self, profile_env):
        from hermes_constants import mkdir_under_hermes_home

        home = create_profile("worker", no_alias=True, no_skills=True)
        (profile_env / "outside" / "inner").mkdir(parents=True)
        (home / "link").symlink_to(profile_env / "outside" / "inner", target_is_directory=True)
        target = home / "link" / ".." / "dest"
        assert mkdir_under_hermes_home(target).is_dir()
        assert (profile_env / "outside" / "dest").is_dir() and not (home / "dest").exists()

    def test_default_home_grant_selection_is_unchanged(self, profile_env, granted):
        from hermes_constants import mkdir_under_hermes_home

        root = profile_env / ".hermes"
        mkdir_under_hermes_home(root / "x" / "y")
        assert granted == [root / "x", root / "x" / "y"]
