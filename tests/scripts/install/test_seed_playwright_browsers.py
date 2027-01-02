"""An OLD installer's Playwright browsers are laid down where its own ``playwright install`` looks.

Drives tests/install/e2e-assets/seed_playwright_browsers.py on the dry-run listing that
playwright-core 1.58.2 (v2026.8.18's pin) prints, with file:// archives instead of the CDN.
"""
from __future__ import annotations

import importlib.util
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "tests" / "install" / "e2e-assets" / "seed_playwright_browsers.py"
_spec = importlib.util.spec_from_file_location("seed_playwright_browsers", SCRIPT)
assert _spec is not None and _spec.loader is not None
seeder = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = seeder  # dataclass() resolves its annotations through it
_spec.loader.exec_module(seeder)


def _listing(cache: Path, chrome: str, ffmpeg: str) -> str:
    # The shape playwright-core 1.58.2 prints; FFmpeg is listed once per browser that needs it.
    return f"""Chrome for Testing 145.0.7632.6 (playwright chromium v1208)
  Install location:    {cache}/chromium-1208
  Download url:        {chrome}

FFmpeg (playwright ffmpeg v1011)
  Install location:    {cache}/ffmpeg-1011
  Download url:        {ffmpeg}
  Download fallback 1: file:///nonexistent/ffmpeg-mac-arm64.zip

Chrome Headless Shell 145.0.7632.6 (playwright chromium-headless-shell v1208)
  Install location:    {cache}/chromium_headless_shell-1208
  Download url:        {chrome}

FFmpeg (playwright ffmpeg v1011)
  Install location:    {cache}/ffmpeg-1011
  Download url:        {ffmpeg}
  Download fallback 1: file:///nonexistent/ffmpeg-mac-arm64.zip
"""


def _zip(path: Path, top: str) -> str:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{top}/payload", top)
    return path.as_uri()


def test_each_browser_lands_complete_once(tmp_path):
    cache = tmp_path / "Library" / "Caches" / "ms-playwright"
    chrome = _zip(tmp_path / "chrome.zip", "chrome-mac-arm64")
    ffmpeg = _zip(tmp_path / "ffmpeg.zip", "ffmpeg-mac")
    browsers = seeder.parse_dry_run(_listing(cache, chrome, ffmpeg))
    assert [browser.location.name for browser in browsers] == [
        "chromium-1208", "ffmpeg-1011", "chromium_headless_shell-1208"]
    assert browsers[1].urls == (ffmpeg, "file:///nonexistent/ffmpeg-mac-arm64.zip")

    seeder.seed(browsers)

    for name, top in (("chromium-1208", "chrome-mac-arm64"), ("ffmpeg-1011", "ffmpeg-mac"),
                      ("chromium_headless_shell-1208", "chrome-mac-arm64")):
        assert (cache / name / seeder.MARKER).is_file()
        assert (cache / name / top / "payload").read_text() == top


def test_a_complete_browser_is_left_alone(tmp_path):
    cache = tmp_path / "ms-playwright"
    (cache / "chromium-1208").mkdir(parents=True)
    (cache / "chromium-1208" / seeder.MARKER).touch()
    listing = f"""Chrome for Testing 145.0.7632.6 (playwright chromium v1208)
  Install location:    {cache}/chromium-1208
  Download url:        file:///nonexistent/chrome.zip
"""
    seeder.seed(seeder.parse_dry_run(listing))
    assert sorted(path.name for path in (cache / "chromium-1208").iterdir()) == [seeder.MARKER]
