"""Real-profile browser + profile SELECTION (browser.real_profile_browser and the
discovery the desktop picker reads).

The invariant under every case is the wrong-principal rule (#95549): a selection may
resolve to exactly the identity the user chose, or fail closed with a fixable message.
It may never silently fall through to a different browser or a different profile.
"""
import json
import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest


def _auth_db(path, value=None):
    with closing(sqlite3.connect(path)) as conn, conn:
        if value is not None:
            conn.execute("create table marker(value)")
            conn.execute("insert into marker values(?)", (value,))
        return conn.execute("select value from marker").fetchone()[0]


def _make_user_data_dir(root, profiles=("Default", "Profile 2"), last_used="Default",
                        names=None):
    """Synthetic Chromium user-data-dir with profile dirs + a Local State info_cache."""
    names = names or {}
    for prof in profiles:
        (root / prof / "Network").mkdir(parents=True)
        _auth_db(root / prof / "Cookies", f"cookies-{prof}")
        _auth_db(root / prof / "Login Data", f"logins-{prof}")
        (root / prof / "Preferences").write_text("{}")
    (root / "Local State").write_text(json.dumps({
        "os_crypt": {},
        "profile": {
            "last_used": last_used,
            "info_cache": {p: {"name": names.get(p, p)} for p in profiles}}}))
    return root


def _set_last_used(src, profile):
    state = json.loads((src / "Local State").read_text())
    state["profile"]["last_used"] = profile
    (src / "Local State").write_text(json.dumps(state))


@pytest.fixture
def bc():
    import hermes_cli.browser_connect as module
    return module


class TestResolveRealProfileBrowser:
    """browser.real_profile_browser: pin wins, bad pin fails closed, unset = OS default."""

    def test_unset_follows_os_default(self, bc, monkeypatch):
        monkeypatch.setattr(bc, "real_profile_choice", lambda: (None, None))
        monkeypatch.setattr(bc, "detect_default_chromium", lambda system=None: "brave")

        assert bc.resolve_real_profile_browser() == ("brave", None)

    def test_pin_overrides_os_default(self, bc, tmp_path, monkeypatch):
        _make_user_data_dir(tmp_path / "chrome-data")
        monkeypatch.setattr(bc, "real_profile_choice", lambda: ("chrome", None))
        monkeypatch.setattr(bc, "detect_default_chromium", lambda system=None: "brave")
        monkeypatch.setattr(bc, "real_profile_data_dir",
                            lambda browser, system=None: str(tmp_path / "chrome-data"))
        monkeypatch.setattr(bc, "chromium_executable", lambda browser, system=None: "/usr/bin/x")

        browser, err = bc.resolve_real_profile_browser()
        assert (browser, err) == ("chrome", None), "an explicit pin must beat the OS default"

    def test_unknown_browser_fails_closed(self, bc, monkeypatch):
        monkeypatch.setattr(bc, "real_profile_choice", lambda: ("firefox", None))
        monkeypatch.setattr(bc, "detect_default_chromium", lambda system=None: "chrome")

        browser, err = bc.resolve_real_profile_browser()
        assert browser is None, "must never fall back to the default browser"
        assert err and "firefox" in err and "real_profile_browser" in err

    def test_pinned_browser_without_profile_dir_fails_closed(self, bc, tmp_path, monkeypatch):
        monkeypatch.setattr(bc, "real_profile_choice", lambda: ("edge", None))
        monkeypatch.setattr(bc, "detect_default_chromium", lambda system=None: "chrome")
        monkeypatch.setattr(bc, "real_profile_data_dir",
                            lambda browser, system=None: str(tmp_path / "missing"))

        browser, err = bc.resolve_real_profile_browser()
        assert browser is None
        assert err and "edge" in err.lower()

    def test_pinned_browser_without_binary_fails_closed(self, bc, tmp_path, monkeypatch):
        """A leftover ~/.config dir from an uninstalled browser must fail HERE, with a
        fixable message, not later at launch with 'binary could not be found'."""
        _make_user_data_dir(tmp_path / "chrome-data")
        monkeypatch.setattr(bc, "real_profile_choice", lambda: ("chrome", None))
        monkeypatch.setattr(bc, "real_profile_data_dir",
                            lambda browser, system=None: str(tmp_path / "chrome-data"))
        monkeypatch.setattr(bc, "chromium_executable", lambda browser, system=None: None)

        browser, err = bc.resolve_real_profile_browser()
        assert browser is None
        assert err and "not installed" in err

    def test_case_and_whitespace_tolerant(self, bc, tmp_path, monkeypatch):
        """A hand-edited config.yaml ('  Brave ') resolves like the canonical key."""
        _make_user_data_dir(tmp_path / "brave-data")
        monkeypatch.setattr(bc, "real_profile_settings", lambda: {"real_profile_browser": "  Brave "})
        monkeypatch.setattr(bc, "real_profile_data_dir",
                            lambda browser, system=None: str(tmp_path / "brave-data"))
        monkeypatch.setattr(bc, "chromium_executable", lambda browser, system=None: "/usr/bin/x")

        assert bc.resolve_real_profile_browser() == ("brave", None)


class TestListProfilesInDataDir:
    def test_lists_directories_with_display_names(self, bc, tmp_path):
        src = _make_user_data_dir(
            tmp_path / "data", profiles=("Default", "Profile 1", "Profile 2"),
            last_used="Profile 1", names={"Profile 1": "Work", "Profile 2": "Personal"})

        rows = bc.list_profiles_in_data_dir(str(src))
        assert [r["directory"] for r in rows] == ["Default", "Profile 1", "Profile 2"]
        assert {r["directory"]: r["name"] for r in rows}["Profile 2"] == "Personal"
        assert [r["directory"] for r in rows if r["last_used"]] == ["Profile 1"]

    def test_pin_target_is_the_directory_key(self, bc, tmp_path, monkeypatch):
        """Contract with browser.real_profile_pin: every `directory` the picker offers must
        be a pin _resolve_source_profile accepts — otherwise the UI can write a config the
        launch path rejects."""
        src = _make_user_data_dir(tmp_path / "data", profiles=("Default", "Profile 2"),
                                  names={"Profile 2": "Personal"})

        for row in bc.list_profiles_in_data_dir(str(src)):
            monkeypatch.setattr(bc, "real_profile_choice", lambda d=row["directory"]: (None, d))
            assert bc._resolve_source_profile(str(src)) == (row["directory"], None)

    def test_missing_local_state_degrades_to_directory_names(self, bc, tmp_path):
        src = _make_user_data_dir(tmp_path / "data")
        (src / "Local State").unlink()

        rows = bc.list_profiles_in_data_dir(str(src))
        assert [r["name"] for r in rows] == ["Default", "Profile 2"]

    def test_non_profile_directories_are_ignored(self, bc, tmp_path):
        src = _make_user_data_dir(tmp_path / "data")
        (src / "Crashpad").mkdir()
        (src / "ShaderCache").mkdir()

        assert [r["directory"] for r in bc.list_profiles_in_data_dir(str(src))] == [
            "Default", "Profile 2"]

    def test_absent_dir_is_empty_not_error(self, bc, tmp_path):
        assert bc.list_profiles_in_data_dir(str(tmp_path / "nope")) == []
        assert bc.list_profiles_in_data_dir(None) == []


class TestListRealProfileCandidates:
    def test_resolved_pair_matches_what_a_launch_would_use(self, bc, tmp_path, monkeypatch):
        """The picker's `resolved_browser`/`resolved_profile` is the SAME answer the
        launch path gets — one resolver, or the UI lies about the identity."""
        src = _make_user_data_dir(tmp_path / "brave-data",
                                  profiles=("Default", "Profile 1", "Profile 2"),
                                  last_used="Profile 1")
        monkeypatch.setattr(bc, "real_profile_data_dir",
                            lambda browser, system=None: str(src) if browser == "brave" else None)
        monkeypatch.setattr(bc, "chromium_executable",
                            lambda browser, system=None: "/usr/bin/x" if browser == "brave" else None)
        monkeypatch.setattr(bc, "real_profile_choice", lambda: ("brave", "Profile 2"))

        info = bc.list_real_profile_candidates(system="Linux")
        assert info["resolved_browser"] == "brave"
        assert info["resolved_profile"] == "Profile 2"
        assert info["error"] is None
        # And it agrees with the resolvers the launch path calls.
        assert bc.resolve_real_profile_browser("Linux")[0] == info["resolved_browser"]
        assert bc._resolve_source_profile(str(src))[0] == info["resolved_profile"]

    def test_every_supported_browser_has_a_row_with_a_label(self, bc, monkeypatch):
        monkeypatch.setattr(bc, "detect_default_chromium", lambda system=None: None)
        monkeypatch.setattr(bc, "real_profile_choice", lambda: (None, None))

        info = bc.list_real_profile_candidates(system="Linux")
        keys = [row["key"] for row in info["browsers"]]
        assert keys == list(bc.real_profile_browser_keys())
        assert all(row["label"] and row["label"] != row["key"] for row in info["browsers"]), \
            "each row needs a human label for the picker"

    def test_non_chromium_default_surfaces_a_fixable_error(self, bc, monkeypatch):
        monkeypatch.setattr(bc, "detect_default_chromium", lambda system=None: None)
        monkeypatch.setattr(bc, "real_profile_choice", lambda: (None, None))

        info = bc.list_real_profile_candidates(system="Linux")
        assert info["resolved_browser"] is None
        assert info["error"] and "Chromium" in info["error"]

    def test_unsupported_channel_default_is_flagged_not_normalized(self, bc, monkeypatch):
        monkeypatch.setattr(bc, "detect_default_chromium",
                            lambda system=None: bc.UNSUPPORTED_CHANNEL)
        monkeypatch.setattr(bc, "real_profile_choice", lambda: (None, None))

        info = bc.list_real_profile_candidates(system="Linux")
        assert info["detected_unsupported_channel"] is True
        assert info["resolved_browser"] is None, "a Beta/Dev default must not resolve to stable"
        assert info["detected_default"] is None

    @pytest.mark.platforms("posix")
    @pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root ignores file modes")
    def test_an_unreadable_browser_dir_hides_only_that_browser(self, bc, tmp_path, monkeypatch):
        good, bad = _make_user_data_dir(tmp_path / "good"), _make_user_data_dir(tmp_path / "bad")
        monkeypatch.setattr(bc, "real_profile_data_dir",
                            lambda browser, system=None: {"chrome": str(bad), "brave": str(good)}.get(browser))
        monkeypatch.setattr(bc, "chromium_executable", lambda browser, system=None: "/usr/bin/x")
        monkeypatch.setattr(bc, "detect_default_chromium", lambda system=None: "chrome")
        monkeypatch.setattr(bc, "real_profile_choice", lambda: (None, None))
        bad.chmod(0)
        try:
            info = bc.list_real_profile_candidates(system="Linux")
        finally:
            bad.chmod(0o700)
        rows = {row["key"]: row for row in info["browsers"]}
        assert rows["brave"]["profiles"] and not rows["brave"]["access_denied"]
        assert rows["chrome"]["access_denied"] and not rows["chrome"]["has_profile"]
        assert info["resolved_profile"] is None and "cannot be read" in info["error"]

    @pytest.mark.platforms("posix")
    @pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root ignores file modes")
    @pytest.mark.parametrize("pin", ["Profile 2", None])
    def test_an_unreadable_profile_is_reported_and_not_offered(self, bc, tmp_path, monkeypatch, pin):
        src = _make_user_data_dir(tmp_path / "data", last_used="Profile 2")
        monkeypatch.setattr(bc, "real_profile_data_dir",
                            lambda browser, system=None: str(src) if browser == "chrome" else None)
        monkeypatch.setattr(bc, "chromium_executable", lambda browser, system=None: "/usr/bin/x")
        monkeypatch.setattr(bc, "real_profile_choice", lambda: ("chrome", pin))
        (src / "Profile 2").chmod(0)
        try:
            info = bc.list_real_profile_candidates(system="Linux")
        finally:
            (src / "Profile 2").chmod(0o700)
        chrome = next(row for row in info["browsers"] if row["key"] == "chrome")
        assert [p["directory"] for p in chrome["profiles"]] == ["Default"]
        assert info["resolved_profile"] is None and "cannot be read" in info["error"]

    def test_bad_pin_error_reaches_the_picker(self, bc, tmp_path, monkeypatch):
        src = _make_user_data_dir(tmp_path / "data")
        monkeypatch.setattr(bc, "real_profile_data_dir",
                            lambda browser, system=None: str(src) if browser == "chrome" else None)
        monkeypatch.setattr(bc, "chromium_executable",
                            lambda browser, system=None: "/usr/bin/x" if browser == "chrome" else None)
        monkeypatch.setattr(bc, "real_profile_choice", lambda: ("chrome", "Profile 99"))

        info = bc.list_real_profile_candidates(system="Linux")
        assert info["error"] and "Profile 99" in info["error"]

    @pytest.mark.parametrize("system,supported", [
        ("Linux", True), ("Darwin", True), ("Windows", True), ("FreeBSD", False)])
    def test_platform_support_is_reported(self, bc, monkeypatch, system, supported):
        """The desktop shows/hides the picker from this flag, so it must be honest per OS."""
        monkeypatch.setattr(bc, "detect_default_chromium", lambda system=None: None)
        monkeypatch.setattr(bc, "real_profile_choice", lambda: (None, None))

        assert bc.list_real_profile_candidates(system=system)["supported"] is supported


class TestSnapshotIdentitySwap:
    """A snapshot tree only ever holds the profile it is used for."""

    def _snapshot(self, bc, src, monkeypatch, pin):
        monkeypatch.setattr(bc, "real_profile_choice", lambda: (None, pin))
        dst, err = bc.snapshot_real_profile("chrome", src=str(src))
        assert err is None, err
        return dst

    def test_each_pinned_profile_has_its_own_copy(self, bc, tmp_path, monkeypatch):
        src = _make_user_data_dir(tmp_path / "real")
        monkeypatch.setattr(bc, "get_hermes_home", lambda: tmp_path / "home")

        first = self._snapshot(bc, src, monkeypatch, "Default")
        second = self._snapshot(bc, src, monkeypatch, "Profile 2")

        assert first != second, "a browser still running on the first copy would be overwritten"
        assert _auth_db(f"{first}/Default/Cookies") == "cookies-Default"
        assert _auth_db(f"{second}/Default/Cookies") == "cookies-Profile 2"

    def test_an_unpinned_copy_follows_last_used_without_overwriting_the_first(self, bc, tmp_path, monkeypatch):
        src = _make_user_data_dir(tmp_path / "real", last_used="Default")
        (src / "Default" / "Bookmarks").write_text("default-bookmarks")
        monkeypatch.setattr(bc, "get_hermes_home", lambda: tmp_path / "home")
        first = self._snapshot(bc, src, monkeypatch, None)
        _set_last_used(src, "Profile 2")
        second = self._snapshot(bc, src, monkeypatch, None)

        assert _auth_db(f"{second}/Default/Cookies") == "cookies-Profile 2"
        assert not Path(second, "Default", "Bookmarks").exists()
        assert _auth_db(f"{first}/Default/Cookies") == "cookies-Default"

    def test_same_profile_reuses_the_tree(self, bc, tmp_path, monkeypatch):
        src = _make_user_data_dir(tmp_path / "real")
        monkeypatch.setattr(bc, "get_hermes_home", lambda: tmp_path / "home")
        dst = self._snapshot(bc, src, monkeypatch, "Default")
        marker = tmp_path / "home/browser-profile" / dst.rsplit("/", 1)[-1] / "Default/marker-of-reuse"
        marker.write_text("kept")

        self._snapshot(bc, src, monkeypatch, "Default")
        assert marker.exists()

    @pytest.mark.parametrize("pin", ["../../elsewhere", "..", "a/b", "a\\b"])
    def test_a_pin_is_a_directory_name_not_a_path(self, bc, tmp_path, monkeypatch, pin):
        src = _make_user_data_dir(tmp_path / "real")
        (src / "a" / "b").mkdir(parents=True)
        monkeypatch.setattr(bc, "get_hermes_home", lambda: tmp_path / "home")

        assert bc._resolve_source_profile(str(src), (None, pin))[0] is None
        store = tmp_path / "home" / "browser-profile"
        assert (store / bc.real_profile_copy_dir("chrome", pin)).resolve().parent == store.resolve()


class TestRunningBrowserFollowsTheChoice:
    """The real-profile browser stays up between calls, so a changed choice must replace it."""

    @pytest.fixture
    def env(self, bc, tmp_path, monkeypatch):
        """Real config file, snapshots and launch routing; only the Chromium process is fake."""
        from browser import launcher, launcher_holders
        from browser import session_real_profile as rp
        monkeypatch.setattr(launcher, "_shared_profiles_root", lambda: tmp_path / "launcher-state")
        src = _make_user_data_dir(tmp_path / "chrome-data")
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setattr(bc, "detect_default_chromium", lambda system=None: "chrome")
        monkeypatch.setattr(bc, "real_profile_data_dir", lambda browser, system=None: str(src))
        monkeypatch.setattr(bc, "chromium_executable", lambda browser, system=None: "/usr/bin/x")
        monkeypatch.setattr("browser.session.ensure_screen_for_headed_chromium", lambda: None)
        monkeypatch.setattr(rp, "_running", {})
        running, launches = {}, []

        def launch(key, *, user_data_dir, prepare, **_kw):
            with launcher_holders.records_lock(launcher._shared_state_dir(user_data_dir)):  # as _start_shared
                err = prepare()
            if err:
                return None, err
            launches.append(user_data_dir)
            running[key] = SimpleNamespace(cdp_url=f"ws://{len(launches)}", http_url="http://x",
                                           user_data_dir=user_data_dir)
            return running[key], None

        monkeypatch.setattr(launcher, "launch_chromium", launch)
        monkeypatch.setattr(launcher, "get_browser", running.get)
        monkeypatch.setattr(launcher, "stop_browser", lambda key: running.pop(key, None))

        def choose(**keys):
            lines = "".join(f"  {k}: '{v}'\n" for k, v in keys.items())
            (home / "config.yaml").write_text(f"browser:\n  use_real_profile: true\n{lines}")

        return SimpleNamespace(rp=rp, launches=launches, choose=choose, store=home / "browser-profile",
                               launcher=launcher, src=src)

    def _cookies(self, env):
        return _auth_db(f"{env.launches[-1]}/Default/Cookies")

    def test_changing_the_profile_replaces_the_running_browser(self, env):
        env.choose(real_profile_pin="Default")
        first, err = env.rp.real_profile_cdp()
        assert err is None, err
        assert env.rp.real_profile_cdp() == (first, None), "an unchanged choice reuses the browser"

        env.choose(real_profile_pin="Profile 2")
        second, err = env.rp.real_profile_cdp()

        assert err is None and second != first
        assert self._cookies(env) == "cookies-Profile 2"

    def test_a_rejected_choice_never_serves_the_old_browser(self, env):
        env.choose(real_profile_pin="Default")
        env.rp.real_profile_cdp()

        env.choose(real_profile_pin="Profile 99")
        cdp_url, err = env.rp.real_profile_cdp()

        assert cdp_url is None and "Profile 99" in err

    def test_switching_profile_in_the_users_own_browser_keeps_an_unpinned_one(self, env):
        env.choose()
        first, _ = env.rp.real_profile_cdp()
        state = json.loads((env.src / "Local State").read_text())
        state["profile"]["last_used"] = "Profile 2"
        (env.src / "Local State").write_text(json.dumps(state))

        assert env.rp.real_profile_cdp() == (first, None)

    def test_the_previous_choices_logins_are_deleted(self, env):
        env.choose(real_profile_pin="Default")
        env.rp.real_profile_cdp()
        env.choose(real_profile_pin="Profile 2")
        env.rp.real_profile_cdp()

        assert [d.name for d in env.store.iterdir()] == ["chrome@Profile 2"]

    def test_a_copy_another_process_browses_with_is_left_alone(self, env, monkeypatch):
        env.choose(real_profile_pin="Default")
        env.rp.real_profile_cdp()
        monkeypatch.setattr(env.launcher, "_browser_running_on", lambda d: d.endswith("@Default"))
        env.choose(real_profile_pin="Profile 2")
        env.rp.real_profile_cdp()

        assert _auth_db(env.store / "chrome@Default" / "Default" / "Cookies") == "cookies-Default"


    @pytest.mark.parametrize("before,after", [
        ({}, {"real_profile_pin": "Default"}), ({"real_profile_pin": "Default"}, {})])
    def test_pinning_or_unpinning_the_profile_in_use_keeps_its_copy(self, env, before, after):
        env.choose(**before)
        env.rp.real_profile_cdp()
        Path(env.launches[-1], "Default", "site-data").write_text("kept")
        env.choose(**after)
        env.rp.real_profile_cdp()

        assert env.launches[0] == env.launches[1]
        assert Path(env.launches[-1], "Default", "site-data").read_text() == "kept"

    def test_a_pin_from_before_pinned_copies_had_their_own_dir_works_while_the_browser_is_open(self, env, bc, monkeypatch):
        """Upgrade on Windows with the user's browser open: its locked profile can't be copied, the old copy can serve."""
        env.choose(real_profile_pin="Profile 2")
        env.rp.real_profile_cdp()
        env.rp.terminate_real_profile_browser()
        (env.store / "chrome@Profile 2").rename(env.store / "chrome")
        monkeypatch.setattr(bc, "_profile_is_locked", lambda *_a: True)

        cdp_url, err = env.rp.real_profile_cdp()

        assert cdp_url and err is None
        assert self._cookies(env) == "cookies-Profile 2"

    def test_a_copy_of_another_profile_is_never_adopted(self, env, bc, monkeypatch):
        env.choose()
        env.rp.real_profile_cdp()  # last used: Default
        monkeypatch.setattr(bc, "_profile_is_locked", lambda *_a: True)
        env.choose(real_profile_pin="Profile 2")

        cdp_url, err = env.rp.real_profile_cdp()
        assert cdp_url is None and "locked" in err

    def _released_copy(self, env):
        """The one dir per browser that released versions keep, with data only that copy has."""
        env.choose()
        env.rp.real_profile_cdp()
        env.rp.terminate_real_profile_browser()
        (env.store / "chrome@Default").rename(env.store / "chrome")
        (env.store / "chrome" / "Default" / "site-data").write_text("kept")

    @pytest.mark.parametrize("keys", [{}, {"real_profile_pin": "Default"}])
    def test_the_released_versions_copy_is_used_in_place(self, env, keys):
        self._released_copy(env)
        env.choose(**keys)
        env.rp.real_profile_cdp()

        assert env.launches[-1] == str(env.store / "chrome")
        assert (env.store / "chrome" / "Default" / "site-data").read_text() == "kept"

    def test_the_released_versions_copy_is_not_rebuilt_for_another_profile(self, env, monkeypatch):
        """An older Hermes may still run on it: the other profile gets its own dir, and this one stays whole."""
        self._released_copy(env)
        monkeypatch.setattr(env.launcher, "_browser_running_on", lambda d: d.endswith("chrome"))
        env.choose(real_profile_pin="Profile 2")
        env.rp.real_profile_cdp()

        assert self._cookies(env) == "cookies-Profile 2"
        assert _auth_db(env.store / "chrome" / "Default" / "Cookies") == "cookies-Default"
        assert (env.store / "chrome" / "Default" / "site-data").read_text() == "kept"

    def test_a_second_copy_of_the_same_profile_is_kept(self, env):
        """An older Hermes run after the update makes its own again; what it saved there exists nowhere else."""
        env.choose()
        env.rp.real_profile_cdp()
        env.rp.terminate_real_profile_browser()
        shutil.copytree(env.store / "chrome@Default", env.store / "chrome")
        env.rp.real_profile_cdp()

        assert {d.name for d in env.store.iterdir()} == {"chrome", "chrome@Default"}

    @pytest.mark.parametrize("holds", ["Profile 2", None])
    def test_a_released_copy_replaced_while_waiting_for_it_is_refused(self, env, monkeypatch, holds):
        self._released_copy(env)
        marker, real_launch = env.store / "chrome" / ".hermes-snapshot-complete", env.launcher.launch_chromium

        def replaced_first(key, **kw):
            marker.write_text(holds) if holds else marker.unlink()
            return real_launch(key, **kw)

        monkeypatch.setattr(env.launcher, "launch_chromium", replaced_first)
        cdp_url, err = env.rp.real_profile_cdp()
        assert cdp_url is None and "Retry" in err
        assert (env.store / "chrome" / "Default" / "site-data").exists()

    def test_clearing_the_pin_moves_to_the_last_used_profile_and_settings_say_so(self, env, bc):
        env.choose(real_profile_pin="Default")
        env.rp.real_profile_cdp()
        _set_last_used(env.src, "Profile 2")
        env.choose()
        env.rp.real_profile_cdp()

        assert self._cookies(env) == "cookies-Profile 2"
        assert bc.list_real_profile_candidates(system="Linux")["resolved_profile"] == "Profile 2"

        _set_last_used(env.src, "Default")  # the running browser stays, so Settings keeps naming its profile
        env.rp.real_profile_cdp()
        assert self._cookies(env) == "cookies-Profile 2"
        assert bc.list_real_profile_candidates(system="Linux")["resolved_profile"] == "Profile 2"

    @pytest.mark.platforms("posix")
    @pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root ignores file modes")
    def test_settings_warn_about_an_unreadable_browser_while_its_copy_still_runs(self, env, bc):
        env.choose()
        env.rp.real_profile_cdp()
        env.src.chmod(0)
        try:
            info = bc.list_real_profile_candidates(system="Linux")
        finally:
            env.src.chmod(0o700)
        assert info["resolved_profile"] == "Default" and "cannot be read" in info["error"]

    def test_a_copy_cut_short_while_it_is_marked_keeps_its_site_data(self, env, bc, monkeypatch):
        env.choose()
        env.rp.real_profile_cdp()
        env.rp.terminate_real_profile_browser()
        Path(env.launches[-1], "Default", "site-data").write_text("kept")
        real_replace = os.replace

        def killed(src, dst):
            if str(dst).endswith(bc._SNAPSHOT_DONE_MARKER):
                raise OSError("killed")
            real_replace(src, dst)

        monkeypatch.setattr(bc.os, "replace", killed)
        assert env.rp.real_profile_cdp()[0] is None
        monkeypatch.setattr(bc.os, "replace", real_replace)
        env.rp.real_profile_cdp()
        assert Path(env.launches[-1], "Default", "site-data").read_text() == "kept"

    @pytest.mark.parametrize("record", ["real", "fallback"])
    def test_a_session_made_for_an_earlier_choice_is_not_reused(self, env, monkeypatch, record):
        """Whichever browser it got: the real one, or the fresh one that stood in when the profile was refused."""
        from browser import session, session_lifecycle
        env.choose(real_profile_pin="Default")
        info = {"real_profile_choice": (None, "Default")}
        if record == "fallback":
            info["real_profile_unavailable"] = "note"
        closed = []
        monkeypatch.setattr(session, "_active_sessions", {"t": info})
        monkeypatch.setattr(session, "_backend_dead", lambda _s: False)
        monkeypatch.setattr(session_lifecycle, "session_has_expired", lambda _s: False)
        monkeypatch.setattr(session_lifecycle, "cleanup_single_session", closed.append)
        assert session._reuse_or_evict("t") is info and not closed

        env.choose(real_profile_pin="Profile 2")
        assert session._reuse_or_evict("t") is None and closed == ["t"]

    def test_browser_and_profile_come_from_one_read_of_the_config(self, bc, monkeypatch):
        saves = iter([{"real_profile_browser": "chrome", "real_profile_pin": "Profile 2"},
                      {"real_profile_browser": "brave", "real_profile_pin": ""}])
        monkeypatch.setattr(bc, "real_profile_settings", lambda: next(saves))
        assert bc.real_profile_choice() == ("chrome", "Profile 2")

    @pytest.mark.parametrize("before,saved", [({}, "Profile 2"), ({"real_profile_pin": "Profile 2"}, "")])
    def test_a_choice_saved_during_a_launch_waits_for_the_next_call(self, env, monkeypatch, before, saved):
        env.choose(**before)
        real_launch = env.launcher.launch_chromium

        def save_meanwhile(key, **kw):
            env.choose(real_profile_pin=saved)
            return real_launch(key, **kw)

        monkeypatch.setattr(env.launcher, "launch_chromium", save_meanwhile)
        env.rp.real_profile_cdp()
        assert self._cookies(env) == f"cookies-{before.get('real_profile_pin', 'Default')}"

        monkeypatch.setattr(env.launcher, "launch_chromium", real_launch)
        env.rp.real_profile_cdp()
        assert self._cookies(env) == f"cookies-{saved or 'Default'}"

    def test_a_partly_deleted_copy_does_not_pass_for_complete(self, env, bc, monkeypatch):
        env.choose(real_profile_pin="Default")
        env.rp.real_profile_cdp()
        monkeypatch.setattr(bc.shutil, "rmtree", lambda *_a, **_k: None)  # stops before the files go
        env.choose(real_profile_pin="Profile 2")
        env.rp.real_profile_cdp()

        assert not (env.store / "chrome@Default" / bc._SNAPSHOT_DONE_MARKER).exists()

    def test_only_browsers_on_copies_no_longer_chosen_count_as_superseded(self, env, monkeypatch):
        env.choose(real_profile_pin="Default")
        env.rp.real_profile_cdp()
        monkeypatch.setattr(env.launcher, "_browser_running_on", lambda d: d.endswith("@Default"))
        (env.store / "chrome@Default" / "DevToolsActivePort").write_text("4001\n/devtools/browser/x")
        assert env.rp.superseded_copy_endpoints() == set()

        env.choose(real_profile_pin="Profile 2")
        env.rp.real_profile_cdp()
        assert env.rp.superseded_copy_endpoints() == {"127.0.0.1:4001"}

    def test_a_session_is_recorded_under_the_choice_its_browser_was_started_for(self, env, monkeypatch):
        """A choice saved between the session's read and the launcher's: switching back must not reuse the session."""
        from browser import session
        env.choose(real_profile_pin="Default")
        real_cdp = env.rp.real_profile_cdp

        def saved_first():
            env.choose(real_profile_pin="Profile 2")
            return real_cdp()

        monkeypatch.setattr(env.rp, "real_profile_cdp", saved_first)
        info = session._create_local_session("t")
        assert self._cookies(env) == "cookies-Profile 2"
        assert info["real_profile_choice"] == (None, "Profile 2")

        env.choose(real_profile_pin="Default")
        assert session._choice_changed(info)

    def test_repair_before_cleanup_keeps_the_copy(self, env, monkeypatch):
        data = env.store / "chrome" / "Default" / "site-data"
        data.parent.mkdir(parents=True)
        data.write_text("kept")
        (env.store.parent / "config.yaml").write_text("browser: [")
        cleanup = env.rp._consent_revoked

        def repair_then_cleanup():
            env.choose(real_profile_pin="Default")
            return cleanup()

        monkeypatch.setattr(env.rp, "_consent_revoked", repair_then_cleanup)
        url, error = env.rp.real_profile_cdp()
        assert data.is_file(), "the only readable config enabled the profile"
        assert url is None and "Retry" in error

    def test_a_file_emptied_after_the_switch_was_read_launches_nobody_else(self, env, monkeypatch):
        env.choose(real_profile_pin="Profile 2")
        env.rp.real_profile_cdp()

        def emptied():  # asked between the switch and the choice
            (env.store.parent / "config.yaml").write_text("")
            return False

        monkeypatch.setattr("browser.lightpanda.using_lightpanda_engine", emptied)
        url, error = env.rp.real_profile_cdp()
        assert url is None and "Retry" in error and len(env.launches) == 1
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

    def test_settings_that_cannot_be_read_never_mean_the_default_profile(self, env, bc, monkeypatch):
        env.choose(real_profile_pin="Profile 2")

        def unreadable(**kwargs):
            raise OSError("stat failed")

        monkeypatch.setattr("browser.session_cloud.use_real_profile", lambda: True)
        monkeypatch.setattr("hermes_cli.config_effective.load_user_config_effective", unreadable)
        cdp_url, err = env.rp.real_profile_cdp()
        assert cdp_url is None and "could not be read" in err and not env.launches
        info = bc.list_real_profile_candidates(system="Linux")
        assert info["resolved_profile"] is None and "could not be read" in info["error"]

    def test_a_failed_cleanup_does_not_leave_the_old_identity_on_record(self, env, bc, monkeypatch):
        env.choose(real_profile_pin="Default")
        env.rp.real_profile_cdp()

        def denied(*_a):
            raise OSError("denied")

        monkeypatch.setattr(bc, "stale_real_profile_snapshots", denied)
        env.choose(real_profile_pin="Profile 2")
        cdp_url, err = env.rp.real_profile_cdp()
        assert cdp_url and err is None and self._cookies(env) == "cookies-Profile 2"
        assert env.rp.running_real_profile((None, "Profile 2")) == ("chrome", "Profile 2")
        assert env.rp.running_real_profile((None, "Default")) is None

    def test_the_record_speaks_for_no_other_browser(self, env, monkeypatch):
        """A launch cut short after its browser came up leaves the previous browser's record behind."""
        env.choose(real_profile_pin="Default")
        first, _ = env.rp.real_profile_cdp()
        assert env.rp.served_choice(first) == (None, "Default")
        other = SimpleNamespace(cdp_url="ws://other", http_url="http://x", user_data_dir="elsewhere")
        monkeypatch.setattr(env.launcher, "get_browser", lambda _key: other)
        assert env.rp.running_real_profile((None, "Default")) is None
        assert env.rp.served_choice("ws://other") is None

    @pytest.mark.parametrize("released", [False, True])
    def test_a_copy_whose_marker_cannot_be_read_is_left_untouched(self, env, bc, monkeypatch, released):
        self._released_copy(env)
        if not released:
            (env.store / "chrome").rename(env.store / "chrome@Default")
        copy = env.store / ("chrome" if released else "chrome@Default")

        def sharing_violation(path, *args, **kw):
            if Path(path) == copy / bc._SNAPSHOT_DONE_MARKER:
                raise PermissionError("sharing violation")
            return open(path, *args, **kw)

        monkeypatch.setattr(bc, "open", sharing_violation, raising=False)
        cdp_url, err = env.rp.real_profile_cdp()
        assert cdp_url is None and "left untouched" in err
        assert str(copy) not in bc.stale_real_profile_snapshots("chrome", "Default")
        assert (copy / "Default" / "site-data").read_text() == "kept"

    @pytest.mark.parametrize("local_state", [None, "not json"])
    def test_a_default_profile_that_does_not_exist_is_never_named(self, env, bc, local_state):
        shutil.rmtree(env.src / "Default")
        (env.src / "Local State").unlink()
        if local_state is not None:
            (env.src / "Local State").write_text(local_state)
        env.choose()
        info = bc.list_real_profile_candidates(system="Linux")
        assert info["resolved_profile"] is None and "Pick one" in info["error"]
        row = next(r for r in info["browsers"] if r["key"] == "chrome")
        assert [p["directory"] for p in row["profiles"]] == ["Profile 2"]
        cdp_url, err = env.rp.real_profile_cdp()
        assert cdp_url is None and "real_profile_pin is set to" not in err

    def test_an_uninstalled_default_browser_is_never_named(self, env, bc, monkeypatch):
        env.choose()
        monkeypatch.setattr(bc, "chromium_executable", lambda browser, system=None: None)
        info = bc.list_real_profile_candidates(system="Linux")
        assert info["resolved_browser"] is None and info["resolved_profile"] is None
        assert "is not installed" in info["error"]
        assert env.rp.real_profile_cdp()[0] is None

    def test_no_identity_is_named_under_an_engine_that_cannot_load_a_profile(self, env, bc, monkeypatch):
        env.choose()
        assert env.rp.real_profile_cdp()[0]
        monkeypatch.setattr(bc, "_real_profile_available_cache", None)
        assert bc.real_profile_blocker() is None
        monkeypatch.setattr("browser.lightpanda.using_lightpanda_engine", lambda: True)
        info = bc.list_real_profile_candidates(system="Linux")
        assert (info["resolved_browser"], info["resolved_profile"]) == (None, None)
        assert "lightpanda" in info["error"] and "lightpanda" in env.rp.real_profile_cdp()[1]
        assert bc.real_profile_blocker() == "engine"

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

        def unlink(path, *a, **k):
            if str(path).endswith(bc._SNAPSHOT_DONE_MARKER):
                raise PermissionError("in use")
            return real_unlink(path, *a, **k)

        def rename(*_a):
            raise PermissionError("in use")

        def rmtree(path, **_k):  # stops early: Preferences and the marker stay
            for token in Path(path).rglob("token"):
                real_unlink(token)

        with monkeypatch.context() as interrupted:
            interrupted.setattr(bc.os, "unlink", unlink)
            interrupted.setattr(bc.shutil, "rmtree", rmtree)
            if not movable:
                interrupted.setattr(bc.os, "rename", rename)
            (env.store.parent / "config.yaml").write_text("browser:\n  use_real_profile: false\n")
            env.rp.real_profile_cdp()
        env.choose(real_profile_pin="Default")
        assert env.rp.real_profile_cdp()[1] is None
        assert (copy / "Default" / "Local Storage" / "token").exists()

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
            url, error = env.rp.real_profile_cdp()
        kept = sorted(p.parent.parent.name for p in env.store.glob("*/Default/site-data"))
        assert url is None and "Retry" in error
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

    def test_the_browser_standing_in_for_a_refused_profile_is_a_fresh_one(self, env, monkeypatch):
        """``browser.user_data_dir`` may be signed in as somebody."""
        from browser import session
        env.choose(real_profile_pin="Profile 99", user_data_dir=str(env.store.parent / "signed-in"))
        launched = []

        def create(cache_key, *, fresh=False):
            launched.append(fresh)
            return session._session_record("h", "ws://fresh", {"local": True})

        monkeypatch.setattr("browser.lightpanda.using_lightpanda_engine", lambda: False)
        monkeypatch.setattr(session, "_create_chromium_session", create)
        info = session._create_local_session("t")
        assert launched == [True] and "Profile 99" in info["real_profile_unavailable"]


class TestBrowserExecFallback:
    @pytest.mark.parametrize("local", [True, False])
    def test_settings_changed_while_routing_say_retry_and_run_nothing(self, bc, monkeypatch, local):
        from tools import browser_use_cli as cli

        def changed(*_a):
            raise bc.RealProfileSettingsUnreadable("the browser settings changed or could not be read. Retry.")

        monkeypatch.setattr(cli, "_real_profile_consented", lambda: True)
        monkeypatch.setattr("browser.session_cloud.get_cloud_provider", lambda: None)
        monkeypatch.setattr("browser.session_cdp.get_cdp_override_raw", lambda: "")
        monkeypatch.setattr("browser.session_real_profile.real_profile_cdp", lambda: ("ws://127.0.0.1:1/x", None))
        monkeypatch.setattr(cli, "register_real_profile_session", changed)
        err = cli._route_backend({}, "", "t", local)
        assert err and "Retry" in err and "Nothing was run" in err

    def test_local_true_runs_nothing_when_the_only_stand_in_keeps_sign_ins(self, monkeypatch):
        from tools import browser_use_cli as cli
        monkeypatch.setattr(cli, "_real_profile_consented", lambda: True)
        monkeypatch.setattr(cli, "_resolve_real_profile_cdp", lambda *_a, **_k: "profile refused")
        monkeypatch.setattr(cli, "keeps_sign_ins", lambda _key: True)
        monkeypatch.setattr(cli, "_resolve_backend_cdp", lambda *_a, **_k: pytest.fail("used the signed-in browser"))
        err = cli._route_backend({}, "", "t", True)
        assert "profile refused" in err and "Nothing was run" in err

    def test_a_new_choice_is_tried_after_the_last_one_fell_back(self, bc, monkeypatch):
        from tools import browser_use_cli as cli
        tried = []

        def route(env, *_a, real_profile, **_k):
            tried.append(real_profile)
            if real_profile:
                env[cli._REAL_PROFILE_FALLBACK_SENTINEL] = "signed out"

        monkeypatch.setattr(cli, "_route_backend", route)
        for name in ("_real_profile_fallback", "_real_profile_fallback_choice"):
            monkeypatch.setattr(cli, name, {})
        for pin in ("Default", "Default", "Profile 2"):
            monkeypatch.setattr(bc, "real_profile_choice", lambda pin=pin: (None, pin))
            cli._route_exec({}, "", "t", False, False, "route")
        assert tried == [True, False, True]


class TestSupersededHarnessDaemon:
    @pytest.mark.parametrize("answers,reloads", [
        (["127.0.0.1:1", "127.0.0.1:1"], 1),   # still on the old copy
        (["127.0.0.1:1", "127.0.0.1:2"], 0),   # another call replaced it while this one waited for the gate
        (["127.0.0.1:2"], 0), ([None], 0)])
    def test_only_a_daemon_on_an_old_copy_is_replaced(self, tmp_path, monkeypatch, answers, reloads):
        from tools import browser_use_cli as cli
        env = {"BH_RUNTIME_DIR": str(tmp_path), "BU_CDP_WS": "ws://127.0.0.1:2/devtools/browser/x"}
        seen, stopped = list(answers), []
        monkeypatch.setattr(cli, "superseded_copy_endpoints",
                            lambda: {"127.0.0.1:1", "127.0.0.1:2"})  # :2 = a crashed browser's leftover file
        monkeypatch.setattr(cli, "harness_endpoint", lambda _env: seen.pop(0))
        monkeypatch.setattr(cli, "_reload_daemons", stopped.extend)

        cli._replace_superseded_daemon(env)
        assert len(stopped) == reloads


class TestProfileScopedSelection:
    """Two Hermes profiles on one machine must be able to browse as different identities.

    This is the whole point of the feature: the settings live in each profile's own
    config.yaml, so the resolver must read the CURRENT HERMES_HOME, never a cached one.
    """

    def test_two_homes_resolve_to_different_browsers(self, bc, tmp_path, monkeypatch):
        """E2E through the REAL config loader: write two profiles' config.yaml, point
        HERMES_HOME at each in turn, and confirm the resolver reads that home's file."""
        for browser_dir in ("chrome-data", "brave-data"):
            _make_user_data_dir(tmp_path / browser_dir, profiles=("Default", "Profile 2"))
        monkeypatch.setattr(bc, "real_profile_data_dir", lambda browser, system=None: {
            "chrome": str(tmp_path / "chrome-data"),
            "brave": str(tmp_path / "brave-data")}.get(browser))
        monkeypatch.setattr(bc, "chromium_executable", lambda browser, system=None: "/usr/bin/x")

        homes = {}
        for name, browser, pin in (("coder", "chrome", "Profile 2"), ("omar", "brave", "Default")):
            home = tmp_path / name
            home.mkdir()
            (home / "config.yaml").write_text(
                "browser:\n"
                "  use_real_profile: true\n"
                f"  real_profile_browser: {browser}\n"
                f"  real_profile_pin: '{pin}'\n")
            homes[name] = home

        seen = {}
        for name, home in homes.items():
            monkeypatch.setenv("HERMES_HOME", str(home))
            browser, err = bc.resolve_real_profile_browser("Linux")
            assert err is None, err
            src = bc.real_profile_data_dir(browser)
            seen[name] = (browser, bc._resolve_source_profile(src)[0])

        assert seen["coder"] == ("chrome", "Profile 2")
        assert seen["omar"] == ("brave", "Default")
        assert seen["coder"] != seen["omar"], \
            "per-profile config must give per-profile browsing identities"

    def test_snapshot_stores_are_per_home(self, bc, tmp_path, monkeypatch):
        """Two profiles browsing as different identities must not share one snapshot dir,
        or the second launch would overwrite the first's cookies."""
        seen = set()
        for name in ("coder", "omar"):
            monkeypatch.setenv("HERMES_HOME", str(tmp_path / name))
            seen.add(bc.real_profile_copy_dir("chrome", "Default"))
        assert len(seen) == 2, "snapshot dir must be scoped to HERMES_HOME"
