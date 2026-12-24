"""`uv lock` fetches core's git-sourced requirements; a broken connection is retried, then explained (#167508)."""
from __future__ import annotations

import http.server
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

import pytest

from pm import environment
from pm.environment import PythonEnvironment
from pm.package import InstallError


def _refusing_git_server(tmp_path: Path) -> tuple[http.server.HTTPServer, str]:
    """Smart HTTP that advertises a real repository's refs, then refuses the fetch with 403, like an expired
    token: git reports "RPC failed; HTTP 403" and "the remote end hung up" for a permanent refusal."""
    repo = tmp_path / "private.git"
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main"]
    subprocess.run([*git, "init", "-q", str(repo)], check=True)
    subprocess.run([*git, "-C", str(repo), "commit", "-q", "--allow-empty", "-m", "c"], check=True)
    refs = subprocess.run(["git", "upload-pack", "--stateless-rpc", "--advertise-refs", str(repo)],
                          capture_output=True, check=True).stdout
    service = b"# service=git-upload-pack\n"
    advertisement = b"%04x" % (len(service) + 4) + service + b"0000" + refs

    class Server(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/x-git-upload-pack-advertisement")
            self.send_header("Content-Length", str(len(advertisement)))
            self.end_headers()
            self.wfile.write(advertisement)

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_error(403)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}/private.git"


@pytest.mark.parametrize("streamed", [False, True], ids=["captured", "streamed"])
@pytest.mark.parametrize("case", ["connection-refused", "missing-repository", "http-403"])
def test_a_broken_git_connection_is_retried_then_named_but_a_missing_repository_is_not(
        tmp_path, monkeypatch, streamed, case):
    uv = shutil.which("uv")
    assert uv, "this test drives the real uv"
    # The discard port refuses the connection like a reset link. A missing local repository is permanent,
    # and its name must not read as a TLS failure (`openssl`); a 403 is permanent however git words it.
    server = None
    if case == "http-403":
        server, url = _refusing_git_server(tmp_path)
    else:
        url = ("http://127.0.0.1:9/psutil.git" if case == "connection-refused"
               else (tmp_path / "openssl.git").as_uri())
    source = tmp_path / "source"
    source.mkdir()
    (source / "pyproject.toml").write_text(
        '[project]\nname="git-root"\nversion="1"\nrequires-python=">=3.11"\n'
        f'dependencies=["psutil @ git+{url}"]\n[tool.uv]\npackage=false\n', encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("UV_", "PYTHON")) and key != "VIRTUAL_ENV"}
    env.update(HOME=str(home), USERPROFILE=str(home), XDG_CONFIG_HOME=str(home), XDG_CONFIG_DIRS=str(home))
    monkeypatch.setattr(environment.time, "sleep", lambda seconds: None)
    runs: list[list[str]] = []
    real_run = PythonEnvironment._run

    def counted(self, args, **kwargs):
        runs.append(list(args))
        return real_run(self, args, **kwargs)

    monkeypatch.setattr(PythonEnvironment, "_run", counted)
    # A real install streams uv's output and keeps only a bounded tail; the git error must survive it.
    lock_env = PythonEnvironment(uv=Path(uv), python=Path(sys.executable), destination=tmp_path / "venv",
                                 cache=tmp_path / "cache", env=env, output=io.StringIO() if streamed else None)

    try:
        with pytest.raises(InstallError) as caught:
            lock_env.lock(source, timeout=120)
    finally:
        if server is not None:
            server.shutdown()

    locks = [args for args in runs if args[:1] == ["lock"]]
    if case == "connection-refused":
        assert len(locks) == 3, locks
        assert f"could not download {url} after 3 tries" in caught.value.cause
        assert "network problem" in caught.value.remedy
    else:
        assert len(locks) == 1, locks
        assert "network problem" not in str(caught.value)
