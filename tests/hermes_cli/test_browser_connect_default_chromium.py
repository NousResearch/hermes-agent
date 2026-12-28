"""Default-Chromium detection and profile-dir resolution (hermes_cli.browser_connect).

These exercise the parsers with real command output shapes instead of
patching the detectors themselves, so a change in what macOS / xdg report is
caught here rather than in a user's browser session.
"""
from unittest.mock import patch

import pytest

import posixpath

import hermes_cli.browser_connect as bc


def test_linux_real_browser_install_wins_over_chrome_for_testing_on_path(tmp_path, monkeypatch):
    real = tmp_path / "google-chrome"
    real.write_text("#!/bin/sh\n")
    real.chmod(0o755)
    browser = type("Browser", (), {
        "mac_app": None,
        "win_install": (),
        "linux_bins": ("google-chrome", "chrome"),
        "linux_paths": (str(real),),
        "linux_exec": None,
    })()
    monkeypatch.setitem(bc._BROWSER_BY_KEY, "chrome", browser)
    monkeypatch.setattr(bc.shutil, "which", lambda name: "/usr/bin/chrome-for-testing")

    assert bc.chromium_executable("chrome", system="Linux") == str(real)


def test_linux_unexecutable_absolute_candidate_falls_back_to_path(tmp_path, monkeypatch):
    unusable = tmp_path / "google-chrome"
    unusable.write_text("#!/bin/sh\n")
    unusable.chmod(0o644)
    browser = type("Browser", (), {
        "mac_app": None,
        "win_install": (),
        "linux_bins": ("google-chrome",),
        "linux_paths": (str(unusable),),
        "linux_exec": None,
    })()
    monkeypatch.setitem(bc._BROWSER_BY_KEY, "chrome", browser)
    monkeypatch.setattr(bc.shutil, "which", lambda name: "/usr/bin/google-chrome")

    assert bc.chromium_executable("chrome", system="Linux") == "/usr/bin/google-chrome"


def test_brave_origin_real_profile_excludes_nightly():
    browser = bc._BROWSER_BY_KEY["brave-origin"]

    assert "brave-origin-nightly" not in browser.linux_bins
    assert all("brave-origin-nightly" not in path for path in browser.linux_paths)


def test_brave_origin_stable_install_wins_over_path_alias(tmp_path, monkeypatch):
    stable = tmp_path / "brave-origin"
    stable.write_text("#!/bin/sh\n")
    stable.chmod(0o755)
    browser = type("Browser", (), {
        "mac_app": None,
        "win_install": (),
        "linux_bins": ("brave-origin",),
        "linux_paths": (str(stable),),
        "linux_exec": ("brave-origin",),
    })()
    monkeypatch.setitem(bc._BROWSER_BY_KEY, "brave-origin", browser)
    monkeypatch.setattr(bc.shutil, "which", lambda name: "/usr/bin/brave-origin")

    assert bc.chromium_executable("brave-origin", system="Linux") == str(stable)


def _ls_dump(*entries: str) -> str:
    return "(\n" + ",\n".join(entries) + "\n)\n"


def _handler(scheme: str, bundle: str) -> str:
    return (
        "    {\n"
        "        LSHandlerPreferredVersions =         {\n"
        '            LSHandlerRoleAll = "-";\n'
        "        };\n"
        f'        LSHandlerRoleAll = "{bundle}";\n'
        f"        LSHandlerURLScheme = {scheme};\n"
        "    }"
    )


def _content_type_handler(uti: str, bundle: str) -> str:
    return (
        "    {\n"
        f'        LSHandlerContentType = "{uti}";\n'
        f'        LSHandlerRoleViewer = "{bundle}";\n'
        "    }"
    )


class TestLaunchServicesHttpsHandler:
    def test_https_entry_wins_over_other_schemes(self):
        dump = _ls_dump(
            _handler("ftp", "com.google.chrome"),
            _handler("https", "com.apple.safari"),
        )
        assert bc._launchservices_https_handler(dump) == "com.apple.safari"

    def test_content_type_registration_is_not_an_https_handler(self):
        dump = _ls_dump(_content_type_handler("public.html", "com.google.chrome"))
        assert bc._launchservices_https_handler(dump) is None

class _FakeKey(str):
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class _FakeWinreg:
    """``winreg`` stand-in: ``values`` maps an https association subkey to its ProgId value;
    a subkey mapped to None exists but has no ProgId (``QueryValueEx`` raises WinError 2)."""
    HKEY_CURRENT_USER = 0

    def __init__(self, values):
        self.values = values

    def OpenKey(self, _root, path):
        sub = path.split("\\https\\", 1)[1]
        if sub not in self.values:
            raise FileNotFoundError(path)
        return _FakeKey(sub)

    def QueryValueEx(self, sub, _name):
        if self.values[sub] is None:
            raise FileNotFoundError(2, "The system cannot find the file specified")
        return self.values[sub], 1

    def CloseKey(self, _key):
        pass


class TestDetectDefaultWindows:
    def test_shell_association_wins_over_stale_legacy_userchoice(self):
        stale = _FakeWinreg({"UserChoice": "VivaldiHTM.ABC"})
        with patch.object(bc, "_windows_shell_progid", return_value="ChromeHTML", create=True), \
                patch.dict("sys.modules", {"winreg": stale}):
            assert bc._detect_default_windows() == "chrome"
        with patch.object(bc, "_windows_shell_progid", return_value="ChromeBHTML", create=True):
            assert bc._detect_default_windows() == bc.UNSUPPORTED_CHANNEL

    @pytest.mark.parametrize("values,expected", [
        # 25H2: Settings writes only UserChoiceLatest\ProgId; legacy key exists without a value.
        ({"UserChoiceLatest\\ProgId": "MSEdgeHTM", "UserChoice": None}, "edge"),
        ({"UserChoiceLatest\\ProgId": "ChromeHTML", "UserChoice": "MSEdgeHTM"}, "chrome"),
        ({"UserChoice": "BraveHTML"}, "brave"),  # pre-25H2
        ({"UserChoice": "FirefoxURL-308046B0AF4A39CB"}, None),
    ])
    def test_registry_fallback_prefers_userchoicelatest(self, values, expected):
        with patch.object(bc, "_windows_shell_progid", return_value=None, create=True), \
                patch.dict("sys.modules", {"winreg": _FakeWinreg(values)}):
            assert bc._detect_default_windows() == expected


class TestDetectDefaultDarwin:
    def _run_with(self, dump: str):
        class _Proc:
            stdout = dump

        return patch.object(bc.subprocess, "run", return_value=_Proc())

    def test_chrome_as_https_handler(self):
        with self._run_with(_ls_dump(_handler("https", "com.google.chrome"))):
            assert bc._detect_default_darwin() == "chrome"

    def test_safari_default_with_chrome_installed_fails_closed(self):
        """The old fallback returned the first installed Chromium app; a
        non-Chromium default must resolve to None even when Chrome exists."""
        dump = _ls_dump(
            _handler("https", "com.apple.safari"),
            _handler("ftp", "com.google.chrome"),
        )
        with self._run_with(dump), \
             patch.object(bc, "chromium_executable", return_value="/Applications/Google Chrome.app/x"):
            assert bc._detect_default_darwin() is None

    def test_no_handler_recorded_fails_closed(self):
        with self._run_with("(\n)\n"), \
             patch.object(bc, "chromium_executable", return_value="/Applications/Google Chrome.app/x"):
            assert bc._detect_default_darwin() is None

    def test_reader_failure_fails_closed(self):
        with patch.object(bc.subprocess, "run", side_effect=OSError("no defaults")):
            assert bc._detect_default_darwin() is None

    @pytest.mark.parametrize(
        "bundle,expected",
        [
            ("com.google.Chrome", "chrome"),
            ("com.brave.Browser", "brave"),
            ("com.brave.Browser.origin", "brave-origin"),
            ("com.microsoft.edgemac", "edge"),
            ("org.chromium.Chromium", "chromium"),
            ("com.brave.Browser.origin.beta", bc.UNSUPPORTED_CHANNEL),
            ("com.brave.Browser.origin.nightly", bc.UNSUPPORTED_CHANNEL),
        ],
    )
    def test_bundle_map(self, bundle, expected):
        with self._run_with(_ls_dump(_handler("https", bundle))):
            assert bc._detect_default_darwin() == expected


class TestDetectDefaultLinux:
    def _run_with(self, output: str):
        class _Proc:
            stdout = output

        return patch.object(bc.subprocess, "run", return_value=_Proc())

    @pytest.mark.parametrize(
        "desktop,expected",
        [
            ("google-chrome.desktop", "chrome"),
            ("com.google.Chrome.desktop", "chrome"),
            ("chromium_chromium.desktop", "chromium"),
            ("org.chromium.Chromium.desktop", "chromium"),
            ("brave-browser.desktop", "brave"),
            ("com.brave.Browser.desktop", "brave"),
            ("brave-origin.desktop", "brave-origin"),
            ("brave-origin-beta.desktop", bc.UNSUPPORTED_CHANNEL),
            ("brave-origin-nightly.desktop", bc.UNSUPPORTED_CHANNEL),
            ("microsoft-edge.desktop", "edge"),
            ("com.microsoft.Edge.desktop", "edge"),
            ("firefox.desktop", None),
            ("org.mozilla.firefox.desktop", None),
            ("", None),
        ],
    )
    def test_xdg_desktop_names(self, desktop, expected):
        with self._run_with(desktop + "\n"):
            assert bc._detect_default_linux() == expected

    def test_missing_xdg_settings_fails_closed(self):
        with patch.object(bc.subprocess, "run", side_effect=FileNotFoundError("xdg-settings")):
            assert bc._detect_default_linux() is None


class TestLinuxProfileDir:
    def _env(self, monkeypatch, home):
        # The code under test resolves the user's home via
        # os.path.expanduser("~"), which reads HOME on POSIX but USERPROFILE
        # on Windows — patch expanduser to a POSIX-FORM home so the
        # Linux-target path resolution is exercised identically on every
        # host (posixpath.join only inserts '/' between components; a
        # backslash-drive home would leak host separators into the result).
        monkeypatch.setattr(bc.os.path, "expanduser", lambda _p: home.as_posix())
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)

    def test_native_path_when_nothing_exists(self, tmp_path, monkeypatch):
        self._env(monkeypatch, tmp_path)
        assert bc.real_profile_data_dir("chromium", "Linux") == posixpath.join(tmp_path.as_posix(), ".config", "chromium")

    def test_snap_chromium_profile_is_found(self, tmp_path, monkeypatch):
        self._env(monkeypatch, tmp_path)
        snap = tmp_path / "snap" / "chromium" / "common" / "chromium"
        snap.mkdir(parents=True)
        assert bc.real_profile_data_dir("chromium", "Linux") == snap.as_posix()

    def test_flatpak_chrome_profile_is_found(self, tmp_path, monkeypatch):
        self._env(monkeypatch, tmp_path)
        flatpak = tmp_path / ".var" / "app" / "com.google.Chrome" / "config" / "google-chrome"
        flatpak.mkdir(parents=True)
        assert bc.real_profile_data_dir("chrome", "Linux") == flatpak.as_posix()

    def test_native_profile_wins_when_present(self, tmp_path, monkeypatch):
        self._env(monkeypatch, tmp_path)
        native = tmp_path / ".config" / "BraveSoftware" / "Brave-Browser"
        native.mkdir(parents=True)
        (tmp_path / ".var" / "app" / "com.brave.Browser" / "config" / "BraveSoftware" / "Brave-Browser").mkdir(parents=True)
        assert bc.real_profile_data_dir("brave", "Linux") == native.as_posix()

    def test_xdg_config_home_is_honoured(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("XDG_CONFIG_HOME", "/home/t/.config")
        assert bc.real_profile_data_dir("edge", "Linux") == "/home/t/.config/microsoft-edge"


class TestRealProfileBlocker:
    """``/api/status`` advertises this so Desktop can turn the real-profile switch off, with the
    reason, on a machine whose real-profile launch would fail (a cloud agent's container)."""

    @pytest.fixture(autouse=True)
    def _fresh(self, monkeypatch):
        monkeypatch.setattr(bc, "_real_profile_available_cache", None)

    def test_no_default_browser_is_unavailable(self):
        with patch.object(bc, "detect_default_chromium", return_value=None):
            assert bc.real_profile_blocker() == "no_default_browser"

    @pytest.mark.platforms("linux")
    def test_linux_without_xdg_settings_is_unavailable(self):
        # The Docker image has no xdg-settings at all: detection runs it and gets nothing back.
        with patch.object(bc, "_run_stdout", return_value=None):
            assert bc.real_profile_blocker() == "no_default_browser"

    def test_installed_stable_chromium_default_with_a_profile_is_available(self, tmp_path):
        with (patch.object(bc, "detect_default_chromium", return_value="chrome"),
              patch.object(bc, "chromium_executable", return_value="/usr/bin/google-chrome"),
              patch.object(bc, "real_profile_data_dir", return_value=str(tmp_path))):
            assert bc.real_profile_blocker() is None

    @pytest.mark.parametrize("default", [bc.UNSUPPORTED_CHANNEL, "chrome"])
    def test_channel_default_or_missing_binary_is_unavailable(self, default):
        with (patch.object(bc, "detect_default_chromium", return_value=default),
              patch.object(bc, "chromium_executable", return_value=None)):
            assert bc.real_profile_blocker() == "no_default_browser"

    def test_installed_browser_never_launched_has_no_profile_until_it_is(self, tmp_path):
        """An installed Chrome with an empty config dir has no profile to snapshot; launching it once
        creates one, and the next status read says so without waiting out the detection cache."""
        profile = tmp_path / "google-chrome"
        with (patch.object(bc, "detect_default_chromium", return_value="chrome"),
              patch.object(bc, "chromium_executable", return_value="/usr/bin/google-chrome"),
              patch.object(bc, "real_profile_data_dir", return_value=str(profile))):
            assert bc.real_profile_blocker() == "no_profile"
            profile.mkdir()
            assert bc.real_profile_blocker() is None

    def test_a_chosen_browser_makes_a_non_chromium_default_usable(self, tmp_path):
        with (patch.object(bc, "detect_default_chromium", return_value=None),
              patch.object(bc, "real_profile_choice", return_value=("chrome", None)),
              patch.object(bc, "chromium_executable", return_value="/usr/bin/google-chrome"),
              patch.object(bc, "real_profile_data_dir", return_value=str(tmp_path))):
            assert bc.real_profile_blocker() is None
