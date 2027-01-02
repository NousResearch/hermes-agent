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

from tests.tools._real_profile_fixtures import auth_db, make_user_data_dir, real_profile_env


@pytest.fixture
def bc():
    import hermes_cli.browser_connect as module
    return module


@pytest.fixture
def env(bc, tmp_path, monkeypatch):
    return real_profile_env(bc, tmp_path, monkeypatch)


def _set_last_used(src, profile):
    state = json.loads((src / "Local State").read_text())
    state["profile"]["last_used"] = profile
    (src / "Local State").write_text(json.dumps(state))


class TestResolveRealProfileBrowser:
    """browser.real_profile_browser: pin wins, bad pin fails closed, unset = OS default."""

    def test_unset_follows_os_default(self, bc, monkeypatch):
        monkeypatch.setattr(bc, "real_profile_choice", lambda: (None, None))
        monkeypatch.setattr(bc, "detect_default_chromium", lambda system=None: "brave")

        assert bc.resolve_real_profile_browser() == ("brave", None)

    def test_pin_overrides_os_default(self, bc, tmp_path, monkeypatch):
        make_user_data_dir(tmp_path / "chrome-data")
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
        make_user_data_dir(tmp_path / "chrome-data")
        monkeypatch.setattr(bc, "real_profile_choice", lambda: ("chrome", None))
        monkeypatch.setattr(bc, "real_profile_data_dir",
                            lambda browser, system=None: str(tmp_path / "chrome-data"))
        monkeypatch.setattr(bc, "chromium_executable", lambda browser, system=None: None)

        browser, err = bc.resolve_real_profile_browser()
        assert browser is None
        assert err and "not installed" in err

    def test_case_and_whitespace_tolerant(self, bc, tmp_path, monkeypatch):
        """A hand-edited config.yaml ('  Brave ') resolves like the canonical key."""
        make_user_data_dir(tmp_path / "brave-data")
        monkeypatch.setattr(bc, "real_profile_settings", lambda: {"real_profile_browser": "  Brave "})
        monkeypatch.setattr(bc, "real_profile_data_dir",
                            lambda browser, system=None: str(tmp_path / "brave-data"))
        monkeypatch.setattr(bc, "chromium_executable", lambda browser, system=None: "/usr/bin/x")

        assert bc.resolve_real_profile_browser() == ("brave", None)


class TestDirectoryPinInference:
    """``real_profile_browser`` unset + ``real_profile_pin`` set: the pin names a profile directory,
    and only installed browsers holding it are candidates; the OS default stays first when it is
    one of them (#131589)."""

    @staticmethod
    def _installed(bc, tmp_path, monkeypatch, profiles, installed=("chrome", "edge")):
        for key, dirs in profiles.items():
            make_user_data_dir(tmp_path / f"{key}-data", profiles=dirs)
        monkeypatch.setattr(bc, "real_profile_data_dir",
                            lambda browser, system=None: str(tmp_path / f"{browser}-data"))
        monkeypatch.setattr(bc, "chromium_executable",
                            lambda browser, system=None: "/usr/bin/x" if browser in installed else None)

    def test_pin_held_by_one_installed_browser_beats_a_non_chromium_default(self, bc, tmp_path, monkeypatch):
        self._installed(bc, tmp_path, monkeypatch, {"chrome": ("Default", "Profile 2"), "edge": ("Default",)})
        monkeypatch.setattr(bc, "real_profile_choice", lambda: (None, "Profile 2"))
        monkeypatch.setattr(bc, "detect_default_chromium", lambda system=None: None)  # Firefox

        assert bc.resolve_real_profile_browser() == ("chrome", None)

    def test_pin_held_by_one_browser_beats_a_chromium_default_lacking_it(self, bc, tmp_path, monkeypatch):
        self._installed(bc, tmp_path, monkeypatch, {"chrome": ("Default", "Profile 2"), "edge": ("Default",)})
        monkeypatch.setattr(bc, "real_profile_choice", lambda: (None, "Profile 2"))
        monkeypatch.setattr(bc, "detect_default_chromium", lambda system=None: "edge")

        assert bc.resolve_real_profile_browser() == ("chrome", None)

    def test_default_browser_wins_when_it_holds_the_pin_too(self, bc, tmp_path, monkeypatch):
        self._installed(bc, tmp_path, monkeypatch, {"chrome": ("Default",), "edge": ("Default", "Profile 2")})
        monkeypatch.setattr(bc, "real_profile_choice", lambda: (None, "Default"))
        monkeypatch.setattr(bc, "detect_default_chromium", lambda system=None: "edge")

        assert bc.resolve_real_profile_browser() == ("edge", None), "a working default is never overridden"

    def test_ambiguous_pin_fails_closed_when_the_default_is_not_among_them(self, bc, tmp_path, monkeypatch):
        self._installed(bc, tmp_path, monkeypatch, {"chrome": ("Default",), "edge": ("Default",)})
        monkeypatch.setattr(bc, "real_profile_choice", lambda: (None, "Default"))
        monkeypatch.setattr(bc, "detect_default_chromium", lambda system=None: None)  # Chrome + Edge, default Firefox

        browser, err = bc.resolve_real_profile_browser()
        assert browser is None
        assert err and "real_profile_browser" in err and "Chrome" in err and "Edge" in err

    def test_explicit_browser_beats_the_inference(self, bc, tmp_path, monkeypatch):
        self._installed(bc, tmp_path, monkeypatch, {"chrome": ("Default", "Profile 2"), "edge": ("Default", "Profile 2")})
        monkeypatch.setattr(bc, "real_profile_choice", lambda: ("edge", "Profile 2"))
        monkeypatch.setattr(bc, "detect_default_chromium", lambda system=None: "chrome")

        assert bc.resolve_real_profile_browser() == ("edge", None), "a directory name never overrides the browser"

    def test_uninstalled_browser_holding_the_pin_is_not_inferred(self, bc, tmp_path, monkeypatch):
        self._installed(bc, tmp_path, monkeypatch, {"chrome": ("Profile 2",), "edge": ("Default",)}, installed=("edge",))
        monkeypatch.setattr(bc, "real_profile_choice", lambda: (None, "Profile 2"))
        monkeypatch.setattr(bc, "detect_default_chromium", lambda system=None: None)

        assert bc.resolve_real_profile_browser() == (None, None), "a leftover data dir names no browser"

    def test_non_directory_pin_is_not_inferred_from(self, bc, tmp_path, monkeypatch):
        self._installed(bc, tmp_path, monkeypatch, {"chrome": ("Default",), "edge": ("Default",)})
        monkeypatch.setattr(bc, "real_profile_choice", lambda: (None, "C:/Users/x/Google/Chrome/User Data/Default"))
        monkeypatch.setattr(bc, "detect_default_chromium", lambda system=None: "edge")

        assert bc.resolve_real_profile_browser() == ("edge", None)

    def test_picker_reports_the_inferred_browser(self, bc, tmp_path, monkeypatch):
        self._installed(bc, tmp_path, monkeypatch, {"chrome": ("Default", "Profile 2"), "edge": ("Default",)})
        monkeypatch.setattr(bc, "real_profile_choice", lambda: (None, "Profile 2"))
        monkeypatch.setattr(bc, "detect_default_chromium", lambda system=None: None)

        info = bc.list_real_profile_candidates(system="Windows")

        assert (info["resolved_browser"], info["resolved_profile"], info["error"]) == ("chrome", "Profile 2", None)


class TestListProfilesInDataDir:
    def test_lists_directories_with_display_names(self, bc, tmp_path):
        src = make_user_data_dir(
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
        src = make_user_data_dir(tmp_path / "data", profiles=("Default", "Profile 2"),
                                  names={"Profile 2": "Personal"})

        for row in bc.list_profiles_in_data_dir(str(src)):
            monkeypatch.setattr(bc, "real_profile_choice", lambda d=row["directory"]: (None, d))
            assert bc._resolve_source_profile(str(src)) == (row["directory"], None)

    def test_missing_local_state_degrades_to_directory_names(self, bc, tmp_path):
        src = make_user_data_dir(tmp_path / "data")
        (src / "Local State").unlink()

        rows = bc.list_profiles_in_data_dir(str(src))
        assert [r["name"] for r in rows] == ["Default", "Profile 2"]

    def test_non_profile_directories_are_ignored(self, bc, tmp_path):
        src = make_user_data_dir(tmp_path / "data")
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
        src = make_user_data_dir(tmp_path / "brave-data",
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
        good, bad = make_user_data_dir(tmp_path / "good"), make_user_data_dir(tmp_path / "bad")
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
        src = make_user_data_dir(tmp_path / "data", last_used="Profile 2")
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
        src = make_user_data_dir(tmp_path / "data")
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
        src = make_user_data_dir(tmp_path / "real")
        monkeypatch.setattr(bc, "get_hermes_home", lambda: tmp_path / "home")

        first = self._snapshot(bc, src, monkeypatch, "Default")
        second = self._snapshot(bc, src, monkeypatch, "Profile 2")

        assert first != second, "a browser still running on the first copy would be overwritten"
        assert auth_db(f"{first}/Default/Cookies") == "cookies-Default"
        assert auth_db(f"{second}/Default/Cookies") == "cookies-Profile 2"

    def test_an_unpinned_copy_follows_last_used_without_overwriting_the_first(self, bc, tmp_path, monkeypatch):
        src = make_user_data_dir(tmp_path / "real", last_used="Default")
        (src / "Default" / "Bookmarks").write_text("default-bookmarks")
        monkeypatch.setattr(bc, "get_hermes_home", lambda: tmp_path / "home")
        first = self._snapshot(bc, src, monkeypatch, None)
        _set_last_used(src, "Profile 2")
        second = self._snapshot(bc, src, monkeypatch, None)

        assert auth_db(f"{second}/Default/Cookies") == "cookies-Profile 2"
        assert not Path(second, "Default", "Bookmarks").exists()
        assert auth_db(f"{first}/Default/Cookies") == "cookies-Default"

    def test_same_profile_reuses_the_tree(self, bc, tmp_path, monkeypatch):
        src = make_user_data_dir(tmp_path / "real")
        monkeypatch.setattr(bc, "get_hermes_home", lambda: tmp_path / "home")
        dst = self._snapshot(bc, src, monkeypatch, "Default")
        marker = tmp_path / "home/browser-profile" / dst.rsplit("/", 1)[-1] / "Default/marker-of-reuse"
        marker.write_text("kept")

        self._snapshot(bc, src, monkeypatch, "Default")
        assert marker.exists()

    @pytest.mark.parametrize("pin", ["../../elsewhere", "..", "a/b", "a\\b"])
    def test_a_pin_is_a_directory_name_not_a_path(self, bc, tmp_path, monkeypatch, pin):
        src = make_user_data_dir(tmp_path / "real")
        (src / "a" / "b").mkdir(parents=True)
        monkeypatch.setattr(bc, "get_hermes_home", lambda: tmp_path / "home")

        assert bc._resolve_source_profile(str(src), (None, pin))[0] is None
        store = tmp_path / "home" / "browser-profile"
        assert (store / bc.real_profile_copy_dir("chrome", pin)).resolve().parent == store.resolve()


class TestRunningBrowserFollowsTheChoice:
    """The real-profile browser stays up between calls, so a changed choice must replace it."""

    def _cookies(self, env):
        return auth_db(f"{env.launches[-1]}/Default/Cookies")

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

        assert auth_db(env.store / "chrome@Default" / "Default" / "Cookies") == "cookies-Default"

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
        assert auth_db(env.store / "chrome" / "Default" / "Cookies") == "cookies-Default"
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
    @pytest.mark.parametrize("where", ["starting the profile", "recording it", "reusing a session", "after the cloud failed"])
    @pytest.mark.parametrize("local", [True, False])
    def test_settings_changed_while_routing_say_retry_and_run_nothing(self, bc, monkeypatch, where, local):
        from browser import session
        from tools import browser_use_cli as cli

        def changed(*_a, **_k):
            raise bc.RealProfileSettingsChanged

        def down(_key):
            raise ConnectionError("quota")

        cloud = SimpleNamespace(name="x", create_session=down) if "cloud" in where else None
        started = where == "recording it"
        monkeypatch.setattr(cli, "_real_profile_consented", lambda: where != "reusing a session")
        for module in ("browser.session_cloud", "browser.session"):
            monkeypatch.setattr(f"{module}.get_cloud_provider", lambda: cloud, raising=False)
        monkeypatch.setattr("browser.session_cdp.get_cdp_override_raw", lambda: "")
        monkeypatch.setattr("browser.session_cdp.get_cdp_override", lambda: "")
        monkeypatch.setattr("browser.session_real_profile.real_profile_cdp",
                            (lambda: ("ws://127.0.0.1:1/x", None)) if started else changed)
        monkeypatch.setattr(cli, "register_real_profile_session", changed)
        monkeypatch.setattr(session, "_create_engine_session", lambda *_a, **_k: pytest.fail("started another browser"))
        if where == "reusing a session":
            monkeypatch.setattr(session, "_reuse_or_evict", changed)
            local = False  # consent reads as off here, which local=true refuses earlier
        err, _ = cli._route_exec({}, "", "t", local, False, "route")
        assert err and "Retry" in err and "Nothing was run" in err and "hermes tools" not in err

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
            make_user_data_dir(tmp_path / browser_dir, profiles=("Default", "Profile 2"))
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
