"""Real macOS JXA integration test for mac-quit-installed-app.js.

Regression for canary run 47919106036 (Relates to #163973): iterating
NSWorkspace.sharedWorkspace.runningApplications in osascript -l JavaScript
crashed with TypeError when a running macOS process had a nil executableURL
or URLByResolvingSymlinksInPath proxy.
"""

from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[3]
JXA_SCRIPT = ROOT / "tests" / "install" / "e2e-assets" / "mac-quit-installed-app.js"


@pytest.mark.platforms("macos")
def test_jxa_quit_helper_walks_live_running_applications_without_crashing(tmp_path):
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_dir = tmp_path / "link"
    link_dir.symlink_to(real_dir)
    target = link_dir / "Hermes.app" / "Contents" / "MacOS" / "Hermes"

    result = subprocess.run(
        ["/usr/bin/osascript", "-l", "JavaScript", str(JXA_SCRIPT), str(target)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout == ""
    assert result.stderr == ""
