"""Tests for the har-derived-api-client optional skill.

Runs the real har_to_client.py logic against a synthetic HAR fixture and
asserts it derives the endpoint, collapses id path segments, filters static
assets, and surfaces the User-Agent replay hint. Stdlib + pytest, no network.
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SKILL_DIR = (
    Path(__file__).resolve().parents[2]
    / "optional-skills"
    / "web-development"
    / "har-derived-api-client"
)
DERIVE = SKILL_DIR / "scripts" / "har_to_client.py"

def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# --- behavioral: derivation logic -----------------------------------------

def _make_har() -> dict:
    return {
        "log": {
            "entries": [
                {  # a JSON API call we want derived, with an id path segment
                    "_resourceType": "fetch",
                    "request": {
                        "method": "GET",
                        "url": "https://api.example.com/v1/items/12345/reviews?limit=5",
                        "queryString": [{"name": "limit", "value": "5"}],
                        "headers": [
                            {"name": "User-Agent", "value": "Mozilla/5.0 TestBrowser/1.0"},
                            {"name": "accept", "value": "application/json"},
                            {"name": "referer", "value": "https://example.com/"},
                        ],
                    },
                    "response": {
                        "status": 200,
                        "content": {
                            "mimeType": "application/json",
                            "text": '{"reviews":[{"id":1}]}',
                        },
                    },
                },
                {  # a static asset we must filter out by default
                    "_resourceType": "script",
                    "request": {
                        "method": "GET",
                        "url": "https://cdn.example.com/app.js",
                        "queryString": [],
                        "headers": [{"name": "User-Agent", "value": "Mozilla/5.0 TestBrowser/1.0"}],
                    },
                    "response": {"status": 200, "content": {"mimeType": "application/javascript"}},
                },
            ]
        }
    }

def test_derives_endpoint_and_filters_static(tmp_path, capsys):
    mod = _load_module(DERIVE, "har_to_client_undertest")
    har = tmp_path / "t.har"
    har.write_text(json.dumps(_make_har()), encoding="utf-8")

    argv = sys.argv
    try:
        sys.argv = ["har_to_client.py", str(har), "--host", "example.com"]
        rc = mod.main()
    finally:
        sys.argv = argv
    out = capsys.readouterr().out

    assert rc == 0
    # id path segment collapsed to {id}
    assert "GET https://api.example.com/v1/items/{id}/reviews" in out
    # query param surfaced
    assert "limit = 5" in out
    # static JS filtered out
    assert "app.js" not in out
    # boring header dropped, useful one absent from list but UA promoted to hints
    assert "referer" not in out
    # replay hint carries the browser UA
    assert "User-Agent (send this): Mozilla/5.0 TestBrowser/1.0" in out


# --- behavioral: capture output is private ----------------------------------

# Stands in for Playwright. Like the real driver, it records to a temporary file when the context
# closes and copies that to the requested path the way Node's ``copyFile`` does: the destination is
# opened for writing, takes the temporary file's mode, then receives the content.
_FAKE_PLAYWRIGHT = '''
class _Page:
    def goto(self, *args, **kwargs): pass
    def on(self, *args): pass
    def remove_listener(self, *args): pass

class _Context:
    def __init__(self, har_path): self.har_path, self.pages = har_path, []
    def new_page(self): return _Page()
    def close(self):
        import os, tempfile
        fd, recorded = tempfile.mkstemp()
        os.close(fd)
        os.unlink(recorded)
        with open(recorded, "w", encoding="utf-8") as f:  # created under the process mask
            f.write('{"log": {"entries": []}}')
        mode = os.stat(recorded).st_mode & 0o777
        out = os.open(self.har_path, os.O_WRONLY | os.O_CREAT, mode)
        os.ftruncate(out, 0)
        os.fchmod(out, mode)
        with os.fdopen(out, "w", encoding="utf-8") as f, open(recorded, encoding="utf-8") as src:
            f.write(src.read())
        os.unlink(recorded)

class _Browser:
    contexts = []
    def new_context(self, record_har_path=None, **kwargs): return _Context(record_har_path)
    def close(self): pass

class _Chromium:
    def launch(self, **kwargs): return _Browser()
    def connect_over_cdp(self, url): return _Browser()

class _Playwright:
    chromium = _Chromium()
    def __enter__(self): return self
    def __exit__(self, *exc): return False

def sync_playwright(): return _Playwright()
'''


def _capture(tmp_path, script: str, har: Path) -> subprocess.CompletedProcess:
    """Run a capture script as a real child process, under an ordinary 022 umask."""
    fake = tmp_path / "fake" / "playwright"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("", encoding="utf-8")
    (fake / "sync_api.py").write_text(_FAKE_PLAYWRIGHT, encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-B", str(SKILL_DIR / "scripts" / script), "http://127.0.0.1:9/", str(har), "--wait", "0"],
        env={**os.environ, "PYTHONPATH": str(fake.parent)}, umask=0o022,
        capture_output=True, text=True, timeout=60, check=False)


_CAPTURERS = pytest.mark.parametrize("script", ["har_capture.py", "har_capture_cdp.py"])


@pytest.mark.platforms("posix")
@_CAPTURERS
@pytest.mark.parametrize("existing", [False, True], ids=["new-file", "replaces-a-shared-file"])
def test_capture_writes_a_har_only_its_owner_can_read(tmp_path, script, existing):
    """A HAR holds live cookies and tokens: both capturers leave it owner-only under an ordinary
    022 umask, also when the output path already holds a file other users could read."""
    har = tmp_path / "out.har"
    if existing:
        har.write_text("old", encoding="utf-8")
        har.chmod(0o644)

    done = _capture(tmp_path, script, har)

    assert done.returncode == 0, done.stderr
    assert json.loads(har.read_text(encoding="utf-8"))["log"]["entries"] == []
    assert har.stat().st_mode & 0o777 == 0o600


@pytest.mark.platforms("posix")
@pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root writes through a read-only mode")
@_CAPTURERS
def test_capture_still_refuses_to_replace_a_read_only_file(tmp_path, script):
    """Tightening an existing file only removes other users' access: a HAR its owner made read-only
    is still refused, as before, and keeps its content."""
    har = tmp_path / "kept.har"
    har.write_text("kept", encoding="utf-8")
    har.chmod(0o444)

    done = _capture(tmp_path, script, har)

    assert done.returncode != 0
    assert har.read_text(encoding="utf-8") == "kept"
