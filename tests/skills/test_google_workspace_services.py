"""google-workspace setup.py: the documented --services/--format flags, against a stand-in token server."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "optional-skills/productivity/google-workspace/scripts/setup.py"
SCOPE = "https://www.googleapis.com/auth/"
GMAIL = [SCOPE + "gmail.readonly", SCOPE + "gmail.send", SCOPE + "gmail.modify"]


@pytest.fixture
def setup(tmp_path):
    """Runs setup.py as the skill does, with ``--format json``: (exit code, the stdout document)."""
    pytest.importorskip("google_auth_oauthlib")

    class Google(BaseHTTPRequestHandler):
        answer = (200, {})

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            status, body = Google.answer
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode() if isinstance(body, dict) else body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Google)
    Thread(target=server.serve_forever, daemon=True).start()
    (tmp_path / "google_client_secret.json").write_text(json.dumps({"installed": {
        "client_id": "fake", "client_secret": "fake", "auth_uri": "https://accounts.google.com/o/oauth2/auth",
        "token_uri": f"http://127.0.0.1:{server.server_port}/token", "redirect_uris": ["http://localhost"]}}))
    runner = ("import pm, runpy, sys; pm.ensure_import = lambda *a, **k: None; "
              "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')")

    def run(*argv):
        env = {**os.environ, "HERMES_HOME": str(tmp_path), "OAUTHLIB_INSECURE_TRANSPORT": "1",
               "PYTHONPATH": os.pathsep.join([str(SCRIPT.parents[4]), str(SCRIPT.parent)])}
        done = subprocess.run([sys.executable, "-c", runner, str(SCRIPT), *argv, "--format", "json"],
                              env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60, check=False)
        assert done.stdout, done.stderr
        return done.returncode, json.loads(done.stdout)

    def google(status, body):
        Google.answer = (status, body)

    yield run, google
    server.shutdown()
    server.server_close()


def _asked(url):
    return urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["scope"][0].split()


def _token(scopes):
    return {"access_token": "a", "refresh_token": "r", "expires_in": 3600, "token_type": "Bearer", "scope": " ".join(scopes)}


def test_adding_a_service_keeps_the_ones_already_granted(setup):
    run, google = setup
    code, first = run("--auth-url", "--services", "email,calendar")
    assert code == 0 and _asked(first["auth_url"]) == [*GMAIL, SCOPE + "calendar"]
    google(200, _token(_asked(first["auth_url"])))
    assert run("--auth-code", "good")[0] == 0

    _, second = run("--auth-url", "--services", "drive")
    google(400, {"error": "invalid_grant"})  # an expired code: the new link still asks for all three
    code, refused = run("--auth-code", "expired")
    assert code == 1 and _asked(refused["fresh_auth_url"]) == _asked(second["auth_url"])
    google(200, _token(_asked(refused["fresh_auth_url"])))
    assert run("--auth-code", "good")[0] == 0
    assert run("--check", "--services", "email,calendar,drive")[0] == 0
    code, missing = run("--check", "--services", "calendar,docs")
    assert code == 1 and "documents" in missing["message"] and "calendar" not in missing["message"]


@pytest.mark.parametrize("answer", [(503, b"<html>try later</html>"), (401, {"error": "invalid_client"})])
def test_a_temporary_failure_keeps_the_login_retryable(setup, answer):
    run, google = setup
    run("--auth-url", "--services", "calendar")
    google(*answer)
    code, failed = run("--auth-code", "good")
    assert code == 1 and "fresh_auth_url" not in failed
    google(200, _token([SCOPE + "calendar"]))
    assert run("--auth-code", "good")[0] == 0


def test_every_failure_is_one_json_document(setup):
    run, _ = setup
    assert run("--auth-url", "--services", "bogus")[0] == 2
    assert run("--auth-code", "x")[0] == run("--check")[0] == 1
    run("--auth-url")
    code, denied = run("--auth-code", "http://localhost:1/?error=access_denied")
    assert code == 1 and "access_denied" in denied["message"]
