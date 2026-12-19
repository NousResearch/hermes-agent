"""A slow link (WSL behind a VPN, a 25 MB KittenTTS wheel): a download uv gives up on is retried once with a
longer wait, then named in plain words (#125437)."""
from __future__ import annotations

import http.server
import io
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import zipfile

import pytest

from pm import environment
from pm.environment import PythonEnvironment
from pm.package import InstallError

_STALL_S = 10


def _wheel() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as wheel:
        wheel.writestr("slowwheel/__init__.py", "X = 1\n")
        wheel.writestr("slowwheel/blob.bin", os.urandom(1_000_000))
        wheel.writestr("slowwheel-1.0.dist-info/METADATA", "Metadata-Version: 2.1\nName: slowwheel\nVersion: 1.0\n")
        wheel.writestr("slowwheel-1.0.dist-info/WHEEL",
                       "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        wheel.writestr("slowwheel-1.0.dist-info/RECORD", "")
    return buf.getvalue()


@pytest.mark.parametrize("link", ["slow", "too-slow"])
def test_a_download_uv_gives_up_on_is_retried_with_a_longer_wait_then_named(tmp_path, monkeypatch, link):
    uv = shutil.which("uv")
    assert uv, "this test drives the real uv"
    body, stalling, real_sleep = _wheel(), [], time.sleep

    class Server(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):  # every download stalls mid-body for _STALL_S
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[:1024])
            self.wfile.flush()
            if stalling:
                real_sleep(_STALL_S)
            try:
                self.wfile.write(body[1024:])
            except OSError:
                pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/slowwheel-1.0-py3-none-any.whl"
    source = tmp_path / "source"
    source.mkdir()
    (source / "pyproject.toml").write_text(
        '[project]\nname="slow-root"\nversion="1"\nrequires-python=">=3.11"\n'
        f'dependencies=["slowwheel @ {url}"]\n[tool.uv]\npackage=false\n', encoding="utf-8")
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("UV_", "PYTHON")) and key != "VIRTUAL_ENV"}
    # A 2 s read timeout and no uv-level retries stand in for a link slower than uv's 30 s default.
    env.update(HOME=str(tmp_path), XDG_CONFIG_HOME=str(tmp_path), UV_HTTP_TIMEOUT="2", UV_HTTP_RETRIES="0",
               HERMES_VERBOSE="0")
    monkeypatch.setenv("HERMES_VERBOSE", "0")  # the contained output an interactive install gets (CI is verbose)
    if link == "too-slow":  # the retry's wait (4 x 2 s) is still shorter than the stall
        monkeypatch.setattr(environment, "_SLOW_LINK_TIMEOUT_S", 1, raising=False)
    monkeypatch.setattr(environment.time, "sleep", lambda seconds: None)
    shown = io.StringIO()  # what an interactive install prints
    venv = PythonEnvironment(uv=Path(uv), python=Path(sys.executable), destination=tmp_path / "venv",
                             cache=tmp_path / "cache", env=env, output=shown)
    try:
        venv.create()
        venv.lock(source, timeout=120)
        shutil.rmtree(tmp_path / "cache")  # the sync downloads the wheel again, over the slow link
        stalling.append(True)
        if link == "slow":
            venv.sync(source, timeout=300)
            assert list((tmp_path / "venv").rglob("slowwheel/__init__.py"))
            # The retry speaks for the first timeout: no failure banner or raw uv error before a good install.
            assert "retrying once" in shown.getvalue() and "Failed to download" not in shown.getvalue()
        else:
            with pytest.raises(InstallError) as caught:
                venv.sync(source, timeout=300)
            assert f"downloading slowwheel @ {url} kept timing out" in caught.value.cause
            assert "UV_HTTP_TIMEOUT" in caught.value.remedy
            assert "Failed to download" not in shown.getvalue()  # the plain message is the whole story
    finally:
        server.shutdown()
