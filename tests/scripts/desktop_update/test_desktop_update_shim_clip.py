"""The optional plugin clip in the update window, through the real posix.sh.

A plugin supplies `plugins/<name>/updater-video/loop.webm` (and/or loop.mp4,
poster.jpg) under HERMES_HOME; the hand-off runs outside Hermes, so that path
is the whole contract. With no acceptable clip the window must be exactly
today's (280x320, nothing served); only a real, bounded, non-symlinked file
inside the plugin grows it and is served.
"""
import os
from pathlib import Path
import subprocess

import pytest

POSIX_SH = Path(__file__).resolve().parents[3] / "scripts/desktop-update/posix.sh"

# Records the window size it was asked for and what /updating.webm answers.
FAKE_BROWSER = r'''#!/usr/bin/env bash
trap "exit 0" TERM
for arg in "$@"; do
  case "$arg" in --app=*) url="${arg#--app=}" ;; --window-size=*) size="${arg#--window-size=}" ;; esac
done
code="$(/usr/bin/python3 -c 'import sys, urllib.request, urllib.error
try:
    print(urllib.request.urlopen(sys.argv[1] + "updating.webm", timeout=5).status)
except urllib.error.HTTPError as e:
    print(e.code)' "$url")"
printf "%s %s" "$size" "$code" > "$HOME/launched"
while :; do sleep 0.1; done
'''


def _run_shim(tmp_path: Path) -> str:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    browser = bin_dir / "google-chrome"
    browser.write_text(FAKE_BROWSER, encoding="utf-8")
    browser.chmod(0o755)
    config = tmp_path / ".config"
    config.mkdir()
    (config / "mimeapps.list").write_text(
        "[Default Applications]\nx-scheme-handler/http=google-chrome.desktop\n"
        "x-scheme-handler/https=google-chrome.desktop\n",
        encoding="utf-8",
    )
    install = tmp_path / "hermes-agent"
    install.mkdir()
    env = {**os.environ, "HOME": str(tmp_path), "HERMES_HOME": str(tmp_path),
           "XDG_CONFIG_HOME": str(config), "TMPDIR": str(tmp_path),
           "PATH": f"{bin_dir}:/usr/bin:/bin", "HERMES_SELFTEST_HOLD_SECONDS": "3",
           "HERMES_UPDATE_SHIM_GRACE_SECONDS": "1", "HERMES_SELFTEST_FAIL": ""}
    proc = subprocess.run(
        ["bash", str(POSIX_SH), "--install-root", str(install), "--self-test-ui"],
        env=env, capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return (tmp_path / "launched").read_text(encoding="utf-8")


def _clip_dir(root: Path, plugin: str = "update-video") -> Path:
    d = root / "plugins" / plugin / "updater-video"
    d.mkdir(parents=True)
    return d


@pytest.mark.platforms("linux")
def test_no_plugin_clip_keeps_todays_window(tmp_path):
    assert _run_shim(tmp_path) == "280,320 404"


@pytest.mark.platforms("linux")
def test_plugin_clip_grows_the_window_and_is_served(tmp_path):
    (_clip_dir(tmp_path) / "loop.webm").write_bytes(b"\x1a\x45\xdf\xa3" + b"\0" * 4096)
    assert _run_shim(tmp_path) == "280,400 200"


@pytest.mark.platforms("linux")
def test_symlinked_plugin_checkout_is_allowed(tmp_path):
    checkout = tmp_path / "src" / "update-video"
    (checkout / "updater-video").mkdir(parents=True)
    (checkout / "updater-video" / "loop.webm").write_bytes(b"\0" * 4096)
    (tmp_path / "plugins").mkdir()
    (tmp_path / "plugins" / "update-video").symlink_to(checkout)
    assert _run_shim(tmp_path) == "280,400 200"


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("escape", ["file-symlink", "dir-symlink", "oversize", "empty", "wrong-name"])
def test_unacceptable_clip_falls_back_to_todays_window(tmp_path, escape):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "loop.webm").write_bytes(b"\0" * 4096)
    if escape == "dir-symlink":
        (tmp_path / "plugins" / "update-video").mkdir(parents=True)
        (tmp_path / "plugins" / "update-video" / "updater-video").symlink_to(outside)
    else:
        clip = _clip_dir(tmp_path)
        if escape == "file-symlink":
            (clip / "loop.webm").symlink_to(outside / "loop.webm")
        elif escape == "oversize":
            (clip / "loop.webm").write_bytes(b"\0" * (4 * 1024 * 1024 + 1))
        elif escape == "empty":
            (clip / "loop.webm").write_bytes(b"")
        else:
            (clip / "loop.mkv").write_bytes(b"\0" * 4096)
    assert _run_shim(tmp_path) == "280,320 404"
