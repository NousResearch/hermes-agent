"""When a saved copy of the user's browser profile may be deleted, and what a deletion cut short leaves behind.

What a site stored in a copy exists nowhere else, so one still wanted must survive; one the user turned off must go.
"""
import os
from pathlib import Path

import pytest

from tests.tools._real_profile_fixtures import auth_db, real_profile_env


@pytest.fixture
def bc():
    import hermes_cli.browser_connect as module
    return module


@pytest.fixture
def env(bc, tmp_path, monkeypatch):
    return real_profile_env(bc, tmp_path, monkeypatch)


class TestCopiesAreDeletedOnlyWhenUnwanted:
    def test_a_partly_deleted_copy_does_not_pass_for_complete(self, env, bc, monkeypatch):
        env.choose(real_profile_pin="Default")
        env.rp.real_profile_cdp()
        monkeypatch.setattr(bc.shutil, "rmtree", lambda *_a, **_k: None)  # stops before the files go
        env.choose(real_profile_pin="Profile 2")
        env.rp.real_profile_cdp()

        assert not (env.store / "chrome@Default" / bc._SNAPSHOT_DONE_MARKER).exists()

    def test_repair_before_cleanup_keeps_the_copy(self, env, bc, monkeypatch):
        data = env.store / "chrome" / "Default" / "site-data"
        data.parent.mkdir(parents=True)
        data.write_text("kept")
        (env.store.parent / "config.yaml").write_text("browser: [")
        cleanup = env.rp._consent_revoked

        def repair_then_cleanup():
            env.choose(real_profile_pin="Default")
            return cleanup()

        monkeypatch.setattr(env.rp, "_consent_revoked", repair_then_cleanup)
        with pytest.raises(bc.RealProfileSettingsChanged):
            env.rp.real_profile_cdp()
        assert data.is_file(), "the only readable config enabled the profile"

    def test_a_file_emptied_after_the_switch_was_read_launches_nobody_else(self, env, bc, monkeypatch):
        env.choose(real_profile_pin="Profile 2")
        env.rp.real_profile_cdp()

        def emptied():  # asked between the switch and the choice
            (env.store.parent / "config.yaml").write_text("")
            return False

        monkeypatch.setattr("browser.lightpanda.using_lightpanda_engine", emptied)
        with pytest.raises(bc.RealProfileSettingsChanged):
            env.rp.real_profile_cdp()
        assert len(env.launches) == 1
        assert (env.store / "chrome@Profile 2" / "Default" / "Cookies").exists()

    def test_a_copy_chosen_during_a_launch_is_not_deleted_after_it(self, env, monkeypatch):
        env.choose(real_profile_pin="Default")
        env.rp.real_profile_cdp()
        real_launch = env.launcher.launch_chromium

        def launch(*args, **kwargs):
            launched = real_launch(*args, **kwargs)
            env.choose(real_profile_pin="Default")
            return launched

        monkeypatch.setattr(env.launcher, "launch_chromium", launch)
        env.choose(real_profile_pin="Profile 2")
        env.rp.real_profile_cdp()
        assert (env.store / "chrome@Default" / "Default" / "Cookies").exists()

    def test_broken_yaml_keeps_the_existing_copy(self, env):
        copy = env.store / "chrome" / "Default"
        copy.mkdir(parents=True)
        (copy / "site-data").write_text("kept")
        (env.store.parent / "config.yaml").write_text("browser: [")

        url, error = env.rp.real_profile_cdp()

        assert (copy / "site-data").is_file()
        assert url is None and error and "could not be read" in error

    @pytest.mark.parametrize("text", ["browser:\n", "browser:\n  # use_real_profile: true\n", "model: {}\n"])
    def test_a_config_without_browser_settings_means_off(self, env, text):
        from browser import session
        env.choose()
        env.rp.real_profile_cdp()
        (env.store.parent / "config.yaml").write_text(text)

        assert not session._choice_changed({"real_profile_choice": None})
        assert env.rp.real_profile_cdp() == (None, None)
        assert not env.store.exists()

    @pytest.mark.parametrize("copies", [False, True])
    def test_broken_yaml_disturbs_no_session_that_is_not_on_the_real_profile(self, env, monkeypatch, copies):
        from browser import session
        if copies:
            (env.store / "chrome" / "Default").mkdir(parents=True)
        (env.store.parent / "config.yaml").write_text("browser: [")
        monkeypatch.setattr(session, "_create_engine_session", lambda *_a, **_k: {"features": {}})
        info = session._create_local_session("k")
        assert bool(info.get("real_profile_unavailable")) is copies
        assert not session._choice_changed(info)  # reused, not relaunched on every call

        env.choose()
        assert session._choice_changed(info)  # readable again, and on

    def test_broken_yaml_leaves_the_running_browser_in_use(self, env):
        env.choose(real_profile_pin="Profile 2")
        url, _ = env.rp.real_profile_cdp()
        (env.store.parent / "config.yaml").write_text("browser: [")
        assert env.rp.real_profile_cdp() == (url, None) and len(env.launches) == 1

    def test_a_failed_cleanup_does_not_leave_the_old_identity_on_record(self, env, bc, monkeypatch):
        env.choose(real_profile_pin="Default")
        env.rp.real_profile_cdp()

        def denied(*_a):
            raise OSError("denied")

        monkeypatch.setattr(bc, "stale_real_profile_snapshots", denied)
        env.choose(real_profile_pin="Profile 2")
        cdp_url, err = env.rp.real_profile_cdp()
        assert cdp_url and err is None and auth_db(f"{env.launches[-1]}/Default/Cookies") == "cookies-Profile 2"
        assert env.rp.running_real_profile((None, "Profile 2")) == ("chrome", "Profile 2")
        assert env.rp.running_real_profile((None, "Default")) is None

    def test_a_copy_emptied_when_consent_was_withdrawn_is_not_reused(self, env, bc, monkeypatch):
        """Windows: another process holding the marker open keeps it while the logins are deleted."""
        (env.src / "Default" / "Local Storage").mkdir()
        (env.src / "Default" / "Local Storage" / "token").write_text("x")
        env.choose(real_profile_pin="Default")
        env.rp.real_profile_cdp()
        copy = env.store / "chrome@Default"
        monkeypatch.setattr(bc, "_profile_is_locked", lambda *_a: True)
        assert bc.snapshot_real_profile("chrome")[1] is None  # intact: reused while the browser is open

        real_unlink = os.unlink

        def unlink(path, *a, **k):
            if str(path).endswith(bc._SNAPSHOT_DONE_MARKER):
                raise PermissionError("in use")
            return real_unlink(path, *a, **k)

        def rmtree(path, **_k):
            for child in Path(path).rglob("*"):
                if child.is_file() and child.name != bc._SNAPSHOT_DONE_MARKER:
                    real_unlink(child)

        def in_use(*_a):
            raise PermissionError("in use")

        with monkeypatch.context() as windows:
            windows.setattr(bc.os, "rename", in_use)
            windows.setattr(bc.os, "unlink", unlink)
            windows.setattr(bc.shutil, "rmtree", rmtree)
            (env.store.parent / "config.yaml").write_text("browser:\n  use_real_profile: false\n")
            assert bc.cleanup_real_profile_snapshots()
        env.choose(real_profile_pin="Default")
        assert bc._snapshot_source(str(copy)) is None and not (copy / "Default" / "Cookies").exists()
        (copy / bc._SNAPSHOT_DONE_MARKER).write_text("Default")  # as an older version leaves it
        monkeypatch.setattr(bc.os, "unlink", unlink)

        served, err = bc.snapshot_real_profile("chrome")
        assert served is None and "locked" in err

        monkeypatch.setattr(bc.os, "unlink", real_unlink)
        monkeypatch.setattr(bc, "_profile_is_locked", lambda *_a: False)
        assert bc.snapshot_real_profile("chrome")[1] is None
        assert (copy / "Default" / "Cookies").exists() and (copy / "Default" / "Local Storage" / "token").exists()

    @pytest.mark.parametrize("movable", [True, False])
    def test_a_partly_deleted_copy_is_rebuilt_in_full(self, env, bc, monkeypatch, movable):
        (env.src / "Default" / "Local Storage").mkdir()
        (env.src / "Default" / "Local Storage" / "token").write_text("x")
        env.choose(real_profile_pin="Default")
        env.rp.real_profile_cdp()
        copy, real_unlink = env.store / "chrome@Default", os.unlink

        def unlink(path, *a, **k):  # two files are held open; everything else goes
            if os.path.basename(path) in (bc._SNAPSHOT_DONE_MARKER, "Preferences"):
                raise PermissionError("in use")
            return real_unlink(path, *a, **k)

        def rename(*_a):
            raise PermissionError("in use")

        with monkeypatch.context() as interrupted:
            interrupted.setattr(bc.os, "unlink", unlink)
            if not movable:
                interrupted.setattr(bc.os, "rename", rename)
            (env.store.parent / "config.yaml").write_text("browser:\n  use_real_profile: false\n")
            env.rp.real_profile_cdp()
        assert copy.exists() is not movable and not (copy / "Default" / "Cookies").exists()
        env.choose(real_profile_pin="Default")
        assert env.rp.real_profile_cdp()[1] is None
        assert (copy / "Default" / "Local Storage" / "token").exists()
        assert bc._snapshot_source(str(copy)) == "Default"

    def test_a_copy_that_cannot_be_marked_partial_is_left_whole_and_the_others_go(self, env, bc, monkeypatch):
        for name in ("chrome@Default", "chrome@Profile 2"):
            (env.store / name / "Default").mkdir(parents=True)
            (env.store / name / "Default" / "site-data").write_text("x")
        real_rename, real_write = os.rename, Path.write_text

        def rename(src, dst):
            if "chrome@Default" in str(src):
                raise PermissionError("in use")
            real_rename(src, dst)

        def write_text(path, *a, **k):
            if path.name == bc._SNAPSHOT_PARTIAL_MARKER:
                raise PermissionError("read-only")
            return real_write(path, *a, **k)

        monkeypatch.setattr(bc.os, "rename", rename)
        monkeypatch.setattr(Path, "write_text", write_text)
        assert bc.cleanup_real_profile_snapshots()
        assert [p.parent.parent.name for p in env.store.glob("*/Default/site-data")] == ["chrome@Default"]

    def test_a_held_file_in_an_unused_copy_does_not_keep_its_logins(self, env, bc, monkeypatch):
        env.choose(real_profile_pin="Default")
        env.rp.real_profile_cdp()
        copy, real_unlink = env.store / "chrome@Default", os.unlink

        def in_use(*_a):
            raise PermissionError("in use")

        def unlink(path, *a, **k):
            if os.path.basename(path) in ("Preferences", bc._SNAPSHOT_DONE_MARKER):
                raise PermissionError("in use")
            return real_unlink(path, *a, **k)

        env.choose(real_profile_pin="Profile 2")
        with monkeypatch.context() as windows:
            windows.setattr(bc.os, "rename", in_use)
            windows.setattr(bc.os, "unlink", unlink)
            env.rp._drop_stale_snapshots("chrome", "Profile 2", (None, "Profile 2"))
        assert (copy / "Default" / "Preferences").exists()
        assert not (copy / "Default" / "Cookies").exists() and not (copy / "Default" / "Login Data").exists()
        assert bc._snapshot_source(str(copy)) is None

    @pytest.mark.parametrize("held", [("Preferences",), ("Preferences", ".hermes-snapshot-complete")])
    def test_a_copy_an_older_version_rebuilt_after_a_cut_short_deletion_is_whole(self, env, bc, monkeypatch, held):
        copy, real_unlink = env.store / "chrome", os.unlink
        (copy / "Default").mkdir(parents=True)
        (copy / "Default" / "Preferences").write_text("{}")
        done = copy / bc._SNAPSHOT_DONE_MARKER
        done.write_text("Default")
        os.utime(done, ns=(10**9, 10**9))

        def in_use(*_a):
            raise PermissionError("in use")

        def unlink(path, *a, **k):
            if os.path.basename(path) in held:
                raise PermissionError("in use")
            return real_unlink(path, *a, **k)

        with monkeypatch.context() as windows:
            windows.setattr(bc.os, "rename", in_use)
            windows.setattr(bc.os, "unlink", unlink)
            bc.delete_real_profile_snapshot(str(copy), lambda: True)
        assert bc._snapshot_source(str(copy)) is None
        done.write_text("Default")  # the older version, which leaves the partial marker alone
        (copy / "Default" / "site-data").write_text("kept")
        env.choose(real_profile_pin="Default")
        assert env.rp.real_profile_cdp()[1] is None
        assert (copy / "Default" / "site-data").exists() and env.launches == [str(copy)]

    def test_a_rebuild_over_a_file_still_held_is_not_marked_complete(self, env, bc, monkeypatch):
        env.choose(real_profile_pin="Default")
        copy = env.store / "chrome@Default"
        (copy / "Default").mkdir(parents=True)
        (copy / "Default" / "Preferences").write_text("stale")
        with monkeypatch.context() as windows:
            windows.setattr(bc.shutil, "rmtree", lambda *_a, **_k: None)
            url, err = env.rp.real_profile_cdp()
        assert url is None and "in use" in err and bc._snapshot_source(str(copy)) is None
        assert env.rp.real_profile_cdp()[1] is None
        assert (copy / "Default" / "Preferences").read_text() == "{}"

    @pytest.mark.parametrize("movable", [True, False])
    def test_a_windows_junction_is_a_link_too(self, env, bc, monkeypatch, movable):
        """Simulated: is_dir() is true, is_symlink() is false, and rmdir() removes the junction alone."""
        copy = env.store / "chrome@Default"
        inner = copy / "inner"
        inner.mkdir(parents=True)
        removed = []
        monkeypatch.setattr("pm.filesystem.is_junction", lambda path: path in (copy, inner))
        monkeypatch.setattr(Path, "rmdir", lambda path: removed.append(path))
        monkeypatch.setattr(bc.shutil, "rmtree", lambda path, **_k: pytest.fail(f"followed {path}"))
        if movable:
            assert bc.delete_real_profile_snapshot(str(copy), lambda: True)
        else:
            bc._delete_in_place(str(copy))
        assert removed == [copy if movable else inner]

    def test_a_linked_copy_loses_only_its_link(self, env, tmp_path):
        elsewhere = tmp_path / "elsewhere"
        (elsewhere / "Default").mkdir(parents=True)
        env.store.mkdir()
        try:
            (env.store / "chrome@Default").symlink_to(elsewhere, target_is_directory=True)
        except OSError:
            pytest.skip("no permission to create symlinks")
        env.choose(real_profile_pin="Profile 2")
        assert env.rp.real_profile_cdp()[1] is None
        assert [p.name for p in env.store.iterdir()] == ["chrome@Profile 2"] and (elsewhere / "Default").is_dir()

    def test_turning_it_off_removes_every_entry_of_the_store(self, env, bc, tmp_path):
        """A leftover folder reads as "copies were kept" once config.yaml can't be read."""
        elsewhere = tmp_path / "elsewhere"
        (elsewhere / "Default").mkdir(parents=True)
        (env.store / "chrome@Default" / "Default").mkdir(parents=True)
        (env.store / ".DS_Store").write_text("x")
        try:
            (env.store / "brave").symlink_to(elsewhere, target_is_directory=True)
        except OSError:
            pytest.skip("no permission to create symlinks")
        assert bc.cleanup_real_profile_snapshots()
        assert not env.store.exists() and (elsewhere / "Default").is_dir()

    @pytest.mark.parametrize("when", ["while the browser stops", "after the first copy"])
    def test_turning_it_back_on_during_cleanup_keeps_the_copies_left(self, env, bc, monkeypatch, when):
        for name in ("chrome@Default", "chrome@Profile 2"):
            (env.store / name / "Default").mkdir(parents=True)
            (env.store / name / "Default" / "site-data").write_text("kept")
        (env.store.parent / "config.yaml").write_text("browser:\n  use_real_profile: false\n")
        module, name = (env.rp, "terminate_real_profile_browser") if "stops" in when else (bc.shutil, "rmtree")
        real = getattr(module, name)

        def turned_on(*args, **kwargs):
            real(*args, **kwargs)
            env.choose()

        with monkeypatch.context() as during:
            during.setattr(module, name, turned_on)
            with pytest.raises(bc.RealProfileSettingsChanged):
                env.rp.real_profile_cdp()
        kept = sorted(p.parent.parent.name for p in env.store.glob("*/Default/site-data"))
        assert kept == (["chrome@Default", "chrome@Profile 2"] if "stops" in when else ["chrome@Profile 2"])

    def test_switching_back_while_unused_copies_go_keeps_the_rest(self, env, bc, monkeypatch):
        for name in ("brave@Default", "chrome@Default"):
            (env.store / name / "Default").mkdir(parents=True)
            (env.store / name / "Default" / "site-data").write_text("kept")
        real = bc.shutil.rmtree

        def switched_back(path, **kwargs):
            real(path, **kwargs)
            if "brave@Default" not in os.listdir(env.store):
                env.choose(real_profile_pin="Default")

        env.choose(real_profile_pin="Profile 2")
        monkeypatch.setattr(bc.shutil, "rmtree", switched_back)
        assert env.rp.real_profile_cdp()[1] is None
        assert not (env.store / "brave@Default").exists()
        assert (env.store / "chrome@Default" / "Default" / "site-data").exists()

    def test_an_emptied_copy_does_not_hide_the_released_versions_one(self, env, bc, monkeypatch):
        for name in ("chrome", "chrome@Default"):
            (env.store / name / "Default").mkdir(parents=True)
            (env.store / name / bc._SNAPSHOT_DONE_MARKER).write_text("Default")
        (env.store / "chrome" / "Default" / "Cookies").write_text("x")
        assert bc.real_profile_copy_dir("chrome", "Default") == str(env.store / "chrome")

        def denied(_path):
            raise PermissionError("denied")

        monkeypatch.setattr(bc.os, "scandir", denied)  # can't be listed: may be intact, so it still counts
        assert bc.real_profile_copy_dir("chrome", "Default") == str(env.store / "chrome@Default")

    def test_a_rebuild_that_cannot_remove_the_old_marker_deletes_nothing(self, env, bc, monkeypatch):
        env.choose(real_profile_pin="Default")
        env.rp.real_profile_cdp()
        copy = env.store / "chrome@Default"
        (copy / bc._SNAPSHOT_DONE_MARKER).write_text("default")  # the same directory on a case-insensitive disk
        real_unlink = os.unlink

        def unlink(path, *a, **k):
            if str(path).endswith(bc._SNAPSHOT_DONE_MARKER):
                raise PermissionError("in use")
            return real_unlink(path, *a, **k)

        monkeypatch.setattr(bc.os, "unlink", unlink)
        (copy / "Default" / "site-only").write_text("x")
        served, err = bc.snapshot_real_profile("chrome")
        assert served is None and "in use" in err
        assert (copy / "Default" / "site-only").exists()
