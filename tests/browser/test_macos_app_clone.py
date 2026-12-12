"""Real-profile browsing must not run as the user's own browser app on macOS. Regression for #108387."""

import os
import plistlib
import subprocess
from pathlib import Path

import pytest

from browser import macos_app_clone as mac
from browser import session_real_profile as rp

pytestmark = pytest.mark.platforms("macos")


def _make_app(root: Path, version: str) -> Path:
    """A minimal signed app bundle; returns its executable."""
    contents = root / "Fake Browser.app" / "Contents"
    (contents / "MacOS").mkdir(parents=True, exist_ok=True)
    binary = contents / "MacOS" / "Fake Browser"
    binary.unlink(missing_ok=True)
    binary.write_bytes(Path("/usr/bin/true").read_bytes())
    binary.chmod(0o755)
    (contents / "Info.plist").write_bytes(plistlib.dumps({
        "CFBundleIdentifier": "com.example.fake-browser", "CFBundleExecutable": binary.name,
        "CFBundleShortVersionString": version}))
    subprocess.run(["codesign", "--force", "--sign", "-", str(root / "Fake Browser.app")],
                   check=True, capture_output=True, timeout=60)
    return binary


def test_real_profile_launches_from_a_clone_with_its_signature_intact(tmp_path, monkeypatch):
    binary = _make_app(tmp_path, "1.0")
    launched = []
    monkeypatch.setattr("hermes_cli.browser_connect.chromium_executable", lambda browser: str(binary))
    monkeypatch.setattr("browser.session.ensure_screen_for_headed_chromium", lambda: None)
    monkeypatch.setattr("browser.launcher.launch_chromium",
                        lambda key, **kw: launched.append(kw["executable"]) or (None, "stubbed"))

    rp._launch("chrome")

    clone = Path(launched[0])
    assert clone.is_file() and not clone.is_relative_to(tmp_path / "Fake Browser.app")
    subprocess.run(["codesign", "--verify", "--strict", str(clone.parents[2])], check=True, timeout=60)


def test_a_browser_update_gets_a_new_clone_and_drops_the_old_one(tmp_path):
    old = mac.isolated_binary(str(_make_app(tmp_path, "1.0")))
    assert mac.isolated_binary(str(tmp_path / "Fake Browser.app/Contents/MacOS/Fake Browser")) == old

    new = mac.isolated_binary(str(_make_app(tmp_path, "2.0")))
    mac.prune_clones(new)

    assert os.path.isfile(new) and not os.path.exists(old)


def test_a_bundle_that_cannot_be_cloned_still_launches(tmp_path, monkeypatch):
    binary = str(_make_app(tmp_path, "1.0"))

    def refuse(src, dst):
        raise OSError("clone not supported")

    monkeypatch.setattr(mac, "_clone_tree", refuse)
    assert mac.isolated_binary(binary) == binary
