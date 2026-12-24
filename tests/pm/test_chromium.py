"""One browser payload serves both headed and headless callers."""
from pathlib import Path

import pytest

from pm.lock import Facts, Lockfile
from pm.packages import Chromium
from pm.defaults import default_package_names
from pm.paths import lockfile_path
from pm.registry import walk
from scripts.bundles.native import _bundle_package_names


@pytest.mark.parametrize("target", ["linux-x64", "darwin-arm64", "win32-x64"])
def test_browser_default_ships_full_chromium_never_the_headless_shell(target):
    closure = {package.name for package in walk(["chromium"])}
    bundled = set(_bundle_package_names(target))
    assert "chromium" in set(default_package_names())
    assert "chromium-headless-shell" not in closure | bundled


@pytest.mark.parametrize(("target", "relative"), [
    ("linux-x64", "chrome-linux64/chrome"),
    ("linux-arm64", "chrome-linux-arm64/chrome"),
    ("darwin-arm64", "chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"),
    ("win32-x64", "chrome-win64/chrome.exe"),
    ("win32-arm64", "chrome-win64/chrome.exe"),
])
def test_chromium_binary_and_env_survive_store_relocation(tmp_path, target, relative):
    package = Chromium()
    store = tmp_path / "store"
    entry = store / package.store_entry("1234+145.0.0.0", target)
    executable = entry / relative
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"browser-fixture")
    executable.chmod(0o755)
    assert package.binary(entry, target) == executable
    facts = Facts(store / "facts.json")
    facts.record("chromium", "1234+145.0.0.0", entry.name, package.env(entry, target), store)
    moved = tmp_path / "relocated"
    store.rename(moved)
    env = Facts(moved / "facts.json").env_for("chromium", moved)
    assert package.binary(moved / entry.name, target) == moved / entry.name / relative
    assert env == {"PLAYWRIGHT_BROWSERS_PATH": str(moved)}


@pytest.mark.parametrize(("target", "relative"), [
    ("linux-x64", "chrome-linux64/chrome"),
    ("linux-arm64", "chrome-linux-arm64/chrome"),
    ("darwin-x64", "chrome-mac-x64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"),
    ("darwin-arm64", "chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"),
    ("win32-x64", "chrome-win64/chrome.exe"),
    ("win32-arm64", "chrome-win64/chrome.exe"),
])
def test_chromium_binary_lookup_does_not_walk_the_install(tmp_path, monkeypatch, target, relative):
    """Readiness checks ask for the path many times per request; the install has hundreds of folders."""
    executable = tmp_path / relative
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"browser-fixture")

    def walked(self, *args, **kwargs):
        pytest.fail(f"walked {self} to find the Chromium executable")

    monkeypatch.setattr(Path, "rglob", walked)
    assert Chromium().binary(tmp_path, target) == executable


def test_locked_chromium_is_patched_chrome_for_testing():
    """The downloader and the lock agree, every target uses the
    Chrome-for-Testing build (linux-arm64 included), the revision and
    store dir meet the Playwright 1.65.0 floor (>= 1254), and the Chrome
    build is at least 158.0.8127.88."""
    package = Chromium()
    lock = Lockfile(lockfile_path())
    version = lock.version(package.name)
    assert version is not None
    revision_str, _, chrome_str = version.partition("+")
    revision = int(revision_str)
    chrome = tuple(int(part) for part in chrome_str.split("."))
    assert revision >= 1254
    assert chrome >= (158, 0, 8127, 88)
    for target in ("linux-x64", "linux-arm64", "darwin-x64", "darwin-arm64", "win32-x64", "win32-arm64"):
        assert package.store_entry(version, target) == f"chromium-{revision}"
        url = lock.artifacts(package.name, target)[0]["url"]
        assert url == package.fetch_url(version, target)
        assert "/builds/cft/" in url
