"""A token in the checkout's remote URL never reaches the terminal, ``logs/update.log`` or a printed report."""

import http.server
import io
import subprocess
import sys
import threading

import pytest

from hermes_cli import update_cmd, update_cmd_git
from hermes_cli.bundle_migration.git_safety import inspect_git_state
from hermes_cli.main_dashboard import _UpdateOutputStream

TOKEN = "ghp_" + "FAKE" * 9


@pytest.mark.parametrize("userinfo", [f"me:{TOKEN}", TOKEN, f"me:it's{TOKEN}"])
def test_remote_url_token_is_never_printed(tmp_path, monkeypatch, capsys, userinfo):
    url = f"https://{userinfo}@github.com/me/hermes-agent.git"
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "remote", "add", "origin", url], check=True)
    monkeypatch.setattr("hermes_cli.main.PROJECT_ROOT", tmp_path)

    update_cmd._prepare_git_command()
    update_cmd._print_fetch_failure(f"fatal: could not read Password for '{url}': terminal prompts disabled")
    printed = capsys.readouterr().out
    assert printed.count("https://github.com/me/hermes-agent.git") == 2 and TOKEN not in printed
    assert inspect_git_state(tmp_path, hermes_home=tmp_path / "home").origin_url == "https://github.com/me/hermes-agent.git"

    terminal, log = io.StringIO(), io.StringIO()
    line = f"  ⚠ Could not fetch history (could not read Password for '{url}'); git@github.com:me/x.git\n"
    _UpdateOutputStream(terminal, log).write(line)
    assert terminal.getvalue() == log.getvalue() == line.replace(f"{userinfo}@", "")


def test_upstream_merge_of_a_partial_clone_never_shows_the_token(tmp_path, monkeypatch, capfd):
    """The merge may need a file git has to fetch from origin; when origin refuses, git itself prints its URL."""
    class Refuses(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="x"')
            self.end_headers()

        def log_message(self, *args):
            pass

    def git(repo, *args):
        ident = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        subprocess.run(["git", "-C", str(repo), *ident, *args], check=True, capture_output=True)

    fork, upstream, clone = tmp_path / "fork", tmp_path / "upstream", tmp_path / "clone"
    subprocess.run(["git", "init", "-q", "-b", "main", str(fork)], check=True)
    for text, branch in (("old", "main"), ("new", "feature")):
        git(fork, "checkout", "-qB", branch)
        (fork / "file.txt").write_text(text, encoding="utf-8")
        git(fork, "add", ".")
        git(fork, "commit", "-qm", text)
    git(fork, "checkout", "-q", "main")
    git(fork, "config", "uploadpack.allowFilter", "true")
    git(tmp_path, "clone", "-q", str(fork), str(upstream))
    git(tmp_path, "clone", "-q", "--filter=blob:none", fork.as_uri(), str(clone))
    # Upstream takes the feature. The clone knows that commit, so a server that has bitmaps (as GitHub's do)
    # does not send its file again, and the clone, being blobless, does not have it.
    (upstream / "file.txt").write_text("new", encoding="utf-8")
    git(upstream, "commit", "-qam", "take the feature")
    git(upstream, "repack", "-adqb")
    git(clone, "remote", "add", "upstream", upstream.as_uri())
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Refuses) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        host = f"127.0.0.1:{server.server_address[1]}"
        git(clone, "remote", "set-url", "origin", f"http://{TOKEN}@{host}/me/hermes-agent.git")
        capfd.readouterr()
        monkeypatch.setattr("sys.stdout", _UpdateOutputStream(sys.stdout, None))
        assert not update_cmd_git._sync_with_upstream_if_needed(["git"], clone, assume_yes=True)
        server.shutdown()
    shown = "".join(capfd.readouterr())
    assert f"http://{host}" in shown and TOKEN not in shown
