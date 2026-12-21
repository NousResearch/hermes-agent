"""One browser payload serves both headed and headless callers."""
import os
from pathlib import Path

import pytest

from pm.defaults import default_package_names
from pm.environments import activation_environment
from pm.install import env_for
from pm.lock import Facts, Lockfile
from pm.packages import Chromium
from pm.paths import lockfile_path
from pm.registry import walk
from pm.store import current_target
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


@pytest.mark.parametrize("custom_cache", [False, True])
def test_activation_keeps_playwright_installs_out_of_the_pm_store(tmp_path, monkeypatch, custom_cache):
    """A project running `playwright install` can prune Chromium and even PM's ffmpeg."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    store = tmp_path / "tools"
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    target = current_target()
    package = Chromium()
    if package.missing_reason(target):
        pytest.skip(f"no PM Chromium for {target}")
    lock = Lockfile(lockfile_path())
    version = lock.version(package.name)
    assert version is not None
    entry = store / package.store_entry(version, target)
    entry.mkdir(parents=True)
    (entry / ("chrome.exe" if target.startswith("win32") else "chrome")).touch()
    Facts(store / "facts.json").record(
        package.name, version, entry.name, package.env(entry, target), store,
        target=target, artifacts=[row["sha256"] for row in lock.artifacts(package.name, target)],
    )

    key = "PLAYWRIGHT_BROWSERS_PATH"
    if custom_cache:
        monkeypatch.setenv(key, str(tmp_path / "project-cache"))
    else:
        monkeypatch.delenv(key, raising=False)

    assert env_for("chromium")[key] == str(store)
    assert activation_environment(tmp_path / "repo").get(key) == os.environ.get(key)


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
