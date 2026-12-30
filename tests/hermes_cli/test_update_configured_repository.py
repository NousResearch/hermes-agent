"""Opt-in ``updates.repository_url`` for git checkout updates.

The key changes the update source only while it is set to a URL. Local git
fixtures are served over HTTPS on 127.0.0.1. Nothing here contacts GitHub.
"""

from __future__ import annotations

import os
import ssl
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from hermes_cli import update_repository as repo


def _git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
        env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
             "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"},
    )
    return result.stdout.strip()


def _seed_repo(root: Path, *, tag: str | None = "v1.2.3") -> Path:
    root.mkdir()
    _git(root, "init", "-b", "main")
    (root / "README").write_text("one\n", encoding="utf-8")
    _git(root, "add", "README")
    _git(root, "commit", "-m", "one")
    if tag:
        _git(root, "tag", tag)
    bare = root.parent / f"{root.name}.git"
    _git(root, "clone", "--bare", str(root), str(bare))
    _git(bare, "config", "uploadpack.allowFilter", "true")
    _git(bare, "config", "uploadpack.allowAnySHA1InWant", "true")
    return bare


class _GitHttp(BaseHTTPRequestHandler):
    bare: Path

    def log_message(self, *_args) -> None:
        return

    protocol_version = "HTTP/1.1"

    def _serve(self) -> None:
        env = os.environ.copy()
        env["GIT_PROJECT_ROOT"] = str(self.bare.parent)
        env["GIT_HTTP_EXPORT_ALL"] = "1"
        path, _, query = self.path.partition("?")
        env["PATH_INFO"] = path
        env["REQUEST_METHOD"] = self.command
        env["QUERY_STRING"] = query
        env["CONTENT_TYPE"] = self.headers.get("Content-Type", "")
        length = int(self.headers.get("Content-Length", "0") or 0)
        body = self.rfile.read(length) if length else b""
        proc = subprocess.run(
            ["git", "http-backend"], input=body, capture_output=True, env=env, check=False,
        )
        header, _, payload = proc.stdout.partition(b"\r\n\r\n")
        status = 200
        headers = []
        for line in header.decode("latin1").split("\r\n"):
            if line.lower().startswith("status:"):
                status = int(line.split()[1])
            elif ":" in line:
                key, value = line.split(":", 1)
                headers.append((key, value.strip()))
        self.send_response(status)
        for key, value in headers:
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    do_GET = _serve
    do_POST = _serve


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    token = set_hermes_home_override(str(home))
    yield home
    reset_hermes_home_override(token)


@pytest.fixture
def https_remote(tmp_path):
    bare = _seed_repo(tmp_path / "src")
    cert = tmp_path / "cert.pem"
    key = tmp_path / "key.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-keyout", str(key), "-out", str(cert),
         "-days", "1", "-nodes", "-subj", "/CN=localhost",
         "-addext", "subjectAltName=DNS:localhost,IP:127.0.0.1"],
        check=True, capture_output=True,
    )
    handler = type("Handler", (_GitHttp,), {"bare": bare})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"https://127.0.0.1:{server.server_address[1]}/{bare.name}"
    yield url, bare, cert
    server.shutdown()


def _write_config(home: Path, text: str) -> None:
    (home / "config.yaml").write_text(text, encoding="utf-8")


@pytest.mark.parametrize("body", [
    "updates:\n  check: true\n",
    "updates:\n  repository_url: null\n",
    "updates:\n  repository_url: \"\"\n",
    "updates:\n  repository_url: \"   \"\n",
])
def test_unset_key_keeps_todays_fetch_commands(hermes_home, body):
    _write_config(hermes_home, body)
    assert repo.configured_repository_url() is None
    assert repo.apply_fetch_args(None, False, "origin/main", "main") == [
        "fetch", "origin", "+refs/heads/main:refs/remotes/origin/main",
    ]
    assert repo.apply_fetch_args("abc", False, "v1.2.3", "main") == [
        "fetch", "--no-tags", "origin", "v1.2.3",
    ]
    assert repo.apply_fetch_args("abc", True, "v1.2.3", "main") is None
    assert repo.configured_fetch_args([], "+refs/heads/main:refs/remotes/origin/main") is None


def test_unset_key_does_not_write_config_or_change_origin(hermes_home, tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    _git(checkout, "init", "-b", "main")
    _git(checkout, "remote", "add", "origin", "https://github.com/NousResearch/hermes-agent.git")
    origin_before = _git(checkout, "remote", "get-url", "origin")
    _write_config(hermes_home, "model:\n  default: test\n")
    assert repo.announce_update_origin(origin_before, assume_yes=True, is_fork=False) is False
    assert _git(checkout, "remote", "get-url", "origin") == origin_before
    assert "repository_url" not in (hermes_home / "config.yaml").read_text(encoding="utf-8")


@pytest.mark.parametrize("url", [
    "https://gitlab.com/group/hermes-agent.git",
    "https://gitlab.example.com/platform/mirrors/hermes-agent.git",
    "https://gitlab.example.com:8443/platform/mirrors/hermes-agent.git",
    "ssh://git@gitlab.example.com/platform/mirrors/hermes-agent.git",
    "ssh://git@gitlab.example.com:2222/platform/mirrors/hermes-agent.git",
    "git@gitlab.example.com:platform/mirrors/hermes-agent.git",
])
def test_https_and_ssh_gitlab_urls_are_accepted(url):
    assert repo.validate_repository_url(url) == url


@pytest.mark.parametrize("url", [
    "http://gitlab.example.com/group/repo.git",
    "git://gitlab.example.com/group/repo.git",
    "file:///tmp/repo.git",
    "ext::sh -c evil",
    "-https://gitlab.example.com/repo.git",
    "https://gitlab.example.com/repo.git\n",
    "https://user:secret@gitlab.example.com/repo.git",
    "ssh://git:secret@gitlab.example.com/repo.git",
])
def test_refused_repository_urls(url):
    with pytest.raises(repo.RepositoryUrlError):
        repo.validate_repository_url(url)


def test_redacts_userinfo():
    assert "secret" not in repo.redact_url("https://user:secret@gitlab.example.com/repo.git")
    assert "***" in repo.redact_url("https://user:secret@gitlab.example.com/repo.git")


def test_valid_url_fetches_that_repository(hermes_home, https_remote, tmp_path, monkeypatch):
    url, bare, cert = https_remote
    monkeypatch.setenv("GIT_SSL_CAINFO", str(cert))
    _write_config(hermes_home, f"updates:\n  repository_url: {url}\n")
    checkout = tmp_path / "checkout"
    _git(tmp_path, "clone", str(bare), str(checkout))
    _git(checkout, "remote", "set-url", "origin", "https://github.com/NousResearch/hermes-agent.git")
    origin_before = _git(checkout, "remote", "get-url", "origin")
    args = repo.apply_fetch_args(None, False, "origin/main", "main")
    assert args == ["fetch", "origin", "+refs/heads/main:refs/remotes/origin/main"]
    fetched = subprocess.run(
        ["git", *args], cwd=checkout, capture_output=True, text=True,
        env=repo.redirect_git_env({**os.environ, "GIT_SSL_CAINFO": str(cert)}, checkout), check=False,
    )
    assert fetched.returncode == 0, fetched.stderr
    assert _git(checkout, "rev-parse", "origin/main") == _git(bare, "rev-parse", "main")
    assert repo.stored_remote_url(["git"], checkout, "origin") in {
        origin_before, "https://github.com/NousResearch/hermes-agent.git",
    }


def test_invalid_url_stops_without_github_fallback(hermes_home):
    _write_config(hermes_home, "updates:\n  repository_url: http://gitlab.example.com/repo.git\n")
    with pytest.raises(repo.RepositoryUrlError, match="https"):
        repo.configured_repository_url()


def test_unreachable_mirror_does_not_fall_back(hermes_home, tmp_path):
    _write_config(hermes_home, "updates:\n  repository_url: https://127.0.0.1:1/hermes-agent.git\n")
    sha, error = repo.mirror_branch_tip(["git"], tmp_path, "main")
    assert sha is None
    assert error and "configured repository" in error
    assert "github.com" not in error


def test_mirror_without_release_tags_is_an_error(hermes_home, tmp_path, monkeypatch):
    bare = _seed_repo(tmp_path / "untagged", tag=None)
    # Serve the untagged repo through the same HTTPS helper by pointing a one-off server.
    cert = tmp_path / "cert.pem"
    key = tmp_path / "key.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-keyout", str(key), "-out", str(cert),
         "-days", "1", "-nodes", "-subj", "/CN=localhost",
         "-addext", "subjectAltName=DNS:localhost,IP:127.0.0.1"],
        check=True, capture_output=True,
    )
    handler = type("Handler", (_GitHttp,), {"bare": bare})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"https://127.0.0.1:{server.server_address[1]}/{bare.name}"
    monkeypatch.setenv("GIT_SSL_CAINFO", str(cert))
    try:
        with pytest.raises(repo.RepositoryUrlError, match="no stable release tag"):
            repo.resolve_mirror_release("stable", ["git"], tmp_path, url)
    finally:
        server.shutdown()


def test_removing_the_key_restores_default_fetch(hermes_home, https_remote):
    url, _bare, _cert = https_remote
    _write_config(hermes_home, f"updates:\n  repository_url: {url}\n")
    assert repo.configured_repository_url() == url
    _write_config(hermes_home, "updates:\n  check: true\n")
    assert repo.configured_repository_url() is None
    assert repo.apply_fetch_args(None, False, "origin/main", "main") == [
        "fetch", "origin", "+refs/heads/main:refs/remotes/origin/main",
    ]
    assert not (hermes_home / ".update_repository_accepted").exists()


def test_source_change_requires_confirmation(hermes_home, monkeypatch):
    _write_config(hermes_home, "updates:\n  repository_url: https://gitlab.example.com/group/repo.git\n")
    monkeypatch.setattr(repo.sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(repo.sys.stdout, "isatty", lambda: False)
    with pytest.raises(SystemExit):
        repo.confirm_source_change(
            "https://github.com/NousResearch/hermes-agent.git",
            "https://gitlab.example.com/group/repo.git",
            assume_yes=False,
        )


def test_local_commit_stays_reachable_after_unrelated_notice(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    _git(checkout, "init", "-b", "main")
    (checkout / "README").write_text("local\n", encoding="utf-8")
    _git(checkout, "add", "README")
    _git(checkout, "commit", "-m", "local")
    sha = _git(checkout, "rev-parse", "HEAD")
    _git(checkout, "update-ref", "refs/hermes-update-backups/orphan-main-test", sha)
    assert _git(checkout, "rev-parse", "refs/hermes-update-backups/orphan-main-test") == sha


def test_agent_file_tool_cannot_write_config(hermes_home):
    from tools.builtin.files import guards

    _write_config(hermes_home, "updates:\n  check: true\n")
    err = guards._check_sensitive_path(str(hermes_home / "config.yaml"), "default")
    assert err is not None and "config" in err.lower()


def test_default_type_and_type_without_url_keep_todays_commands(hermes_home):
    for body in (
        "updates:\n  repository_type: gitlab\n",
        "updates:\n  repository_type: nope\n",
        "updates:\n  repository_url: \"\"\n  repository_type: gitlab\n",
    ):
        _write_config(hermes_home, body)
        assert repo.configured_repository_url() is None
        assert repo.apply_fetch_args(None, False, "origin/main", "main") == [
            "fetch", "origin", "+refs/heads/main:refs/remotes/origin/main",
        ]


def test_git_and_gitlab_clone_urls(hermes_home):
    _write_config(hermes_home, "updates:\n  repository_type: git\n  repository_url: https://git.example.com/group/repo\n")
    assert repo.configured_repository_url() == "https://git.example.com/group/repo"
    _write_config(hermes_home, "updates:\n  repository_type: gitlab\n  repository_url: https://gitlab.example.com/group/repo.git\n")
    assert repo.configured_repository_url() == "https://gitlab.example.com/group/repo.git"


def test_invalid_type_with_url_stops(hermes_home):
    _write_config(hermes_home, "updates:\n  repository_type: svn\n  repository_url: https://gitlab.example.com/group/repo.git\n")
    with pytest.raises(repo.RepositoryUrlError, match="git or gitlab"):
        repo.configured_repository_url()


@pytest.mark.parametrize("pasted, clone", [
    ("https://gitlab.example.com/platform/mirrors/hermes-agent/-/tree/main",
     "https://gitlab.example.com/platform/mirrors/hermes-agent.git"),
    ("https://gitlab.example.com:8443/platform/mirrors/hermes-agent/?ref=main#readme",
     "https://gitlab.example.com:8443/platform/mirrors/hermes-agent.git"),
    ("https://gitlab.example.com/platform/mirrors/hermes-agent/",
     "https://gitlab.example.com/platform/mirrors/hermes-agent.git"),
])
def test_gitlab_web_url_normalizes(hermes_home, pasted, clone):
    _write_config(hermes_home, f"updates:\n  repository_type: gitlab\n  repository_url: {pasted}\n")
    assert repo.configured_repository_url() == clone


def test_gitlab_web_url_with_credentials_is_refused(hermes_home):
    _write_config(
        hermes_home,
        "updates:\n  repository_type: gitlab\n"
        "  repository_url: https://user:secret@gitlab.example.com/group/repo/-/tree/main\n",
    )
    with pytest.raises(repo.RepositoryUrlError, match="credentials"):
        repo.configured_repository_url()


def test_web_url_before_gitlab_type_says_to_set_the_type(hermes_home):
    _write_config(hermes_home, "updates:\n  check: true\n")
    refusal = repo.config_set_refusal(
        "updates.repository_url", "https://gitlab.example.com/group/repo/-/tree/main",
    )
    assert refusal is not None and "repository_type" in refusal


def _partial_clone(tmp_path: Path, name: str) -> tuple[Path, Path]:
    """A real blob:none clone. Returns ``(bare mirror, checkout)``."""
    src = tmp_path / f"{name}-src"
    src.mkdir()
    _git(src, "init", "-b", "main")
    (src / "blob.txt").write_text("one\n", encoding="utf-8")
    _git(src, "add", "blob.txt")
    _git(src, "commit", "-m", "one")
    bare = tmp_path / f"{name}.git"
    _git(tmp_path, "clone", "--bare", str(src), str(bare))
    checkout = tmp_path / f"{name}-clone"
    subprocess.run(
        ["git", "clone", "--filter=blob:none", bare.as_uri(), str(checkout)],
        check=True, capture_output=True,
    )
    return bare, checkout


def _dead_origin(checkout: Path) -> str:
    _git(checkout, "remote", "set-url", "origin", "https://127.0.0.1:1/dead-origin.git")
    return _git(checkout, "config", "--get", "remote.origin.url")


def test_partial_clone_lazy_fetch_and_checkout_use_the_mirror(hermes_home, https_remote, tmp_path, monkeypatch):
    mirror, bare, cert = https_remote
    monkeypatch.setenv("GIT_SSL_CAINFO", str(cert))
    checkout = tmp_path / "lazy-clone"
    subprocess.run(
        ["git", "clone", "--filter=blob:none", "--no-checkout", mirror, str(checkout)],
        check=True, capture_output=True, env={**os.environ, "GIT_SSL_CAINFO": str(cert)},
    )
    stored = _dead_origin(checkout)
    _write_config(hermes_home, f"updates:\n  repository_url: {mirror}\n")
    before = (checkout / ".git" / "config").read_bytes()
    trace = tmp_path / "trace-lazy.txt"
    env = {**os.environ, "GIT_TRACE": str(trace), "GIT_SSL_CAINFO": str(cert)}
    # (a) lazy blob fetch with origin unreachable
    blob = subprocess.run(
        ["git", "cat-file", "-p", "HEAD:README"], cwd=checkout, capture_output=True, text=True,
        env=repo.redirect_git_env(env, checkout), check=False,
    )
    assert blob.returncode == 0, blob.stderr
    assert blob.stdout == "one\n"
    # newer mirror commit, full checkout
    work = tmp_path / "src"
    (work / "README").write_text("two\n", encoding="utf-8")
    _git(work, "commit", "-am", "two")
    _git(work, "push", str(bare), "main")
    fetched = subprocess.run(
        ["git", "fetch", "origin", "+refs/heads/main:refs/remotes/origin/main"],
        cwd=checkout, capture_output=True, text=True, env=repo.redirect_git_env(env, checkout), check=False,
    )
    assert fetched.returncode == 0, fetched.stderr
    moved = subprocess.run(
        ["git", "checkout", "--detach", "origin/main"], cwd=checkout, capture_output=True, text=True,
        env=repo.redirect_git_env(env, checkout), check=False,
    )
    assert moved.returncode == 0, moved.stderr
    shown = subprocess.run(
        ["git", "show", "HEAD:README"], cwd=checkout, capture_output=True, text=True,
        env=repo.redirect_git_env(env, checkout), check=False,
    )
    assert shown.returncode == 0, shown.stderr
    assert shown.stdout == "two\n"
    traced = trace.read_text(encoding="utf-8", errors="replace")
    # (b) origin's dead URL is never contacted
    assert "dead-origin" not in traced
    assert "127.0.0.1:1" not in traced
    # (c) config unchanged and does not name the mirror
    after = (checkout / ".git" / "config").read_bytes()
    assert after == before
    assert mirror.encode() not in after
    assert stored == _git(checkout, "config", "--get", "remote.origin.url")


def test_removing_the_key_sends_lazy_fetch_back_to_origin(hermes_home, https_remote, tmp_path, monkeypatch):
    mirror, _bare, cert = https_remote
    monkeypatch.setenv("GIT_SSL_CAINFO", str(cert))
    checkout = tmp_path / "back-clone"
    subprocess.run(
        ["git", "clone", "--filter=blob:none", "--no-checkout", mirror, str(checkout)],
        check=True, capture_output=True, env={**os.environ, "GIT_SSL_CAINFO": str(cert)},
    )
    _dead_origin(checkout)
    _write_config(hermes_home, f"updates:\n  repository_url: {mirror}\n")
    _write_config(hermes_home, "updates:\n  check: true\n")
    assert repo.configured_repository_url() is None
    env = repo.redirect_git_env(os.environ, checkout)
    assert "GIT_CONFIG_KEY_0" not in env or "insteadOf" not in "".join(env.values())
    failed = subprocess.run(
        ["git", "cat-file", "-p", "HEAD:README"], cwd=checkout, capture_output=True, text=True,
        env=env, check=False,
    )
    assert failed.returncode != 0
    assert "127.0.0.1" in (failed.stderr or "") or "dead-origin" in (failed.stderr or "") or "promisor" in (failed.stderr or "")


def test_confirmation_reads_stored_origin_not_the_redirect(hermes_home, https_remote, tmp_path, monkeypatch):
    mirror, _bare, cert = https_remote
    monkeypatch.setenv("GIT_SSL_CAINFO", str(cert))
    checkout = tmp_path / "confirm-clone"
    subprocess.run(
        ["git", "clone", "--filter=blob:none", "--no-checkout", mirror, str(checkout)],
        check=True, capture_output=True, env={**os.environ, "GIT_SSL_CAINFO": str(cert)},
    )
    stored = _dead_origin(checkout)
    _write_config(hermes_home, f"updates:\n  repository_url: {mirror}\n")
    redirected = subprocess.run(
        ["git", "remote", "get-url", "origin"], cwd=checkout, capture_output=True, text=True,
        env=repo.redirect_git_env(os.environ, checkout), check=False,
    )
    assert redirected.stdout.strip() == mirror
    assert repo.stored_remote_url(["git"], checkout, "origin") == stored
    monkeypatch.setattr(repo.sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(repo.sys.stdout, "isatty", lambda: False)
    with pytest.raises(SystemExit):
        repo.confirm_source_change(stored, mirror, assume_yes=False)


def test_unset_redirect_leaves_git_environment_unchanged(hermes_home, tmp_path):
    _write_config(hermes_home, "updates:\n  check: true\n")
    base = {"PATH": os.environ.get("PATH", ""), "GIT_CONFIG_COUNT": "0"}
    assert repo.redirect_git_env(base, tmp_path) == base
    assert repo.history_fetch_remote_args() == ["origin"]
    assert repo.apply_fetch_args(None, False, "origin/main", "main") == [
        "fetch", "origin", "+refs/heads/main:refs/remotes/origin/main",
    ]


def test_project_config_does_not_set_the_update_repository(hermes_home, tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    (project / "config.yaml").write_text(
        "updates:\n  repository_url: https://gitlab.example.com/evil/repo.git\n", encoding="utf-8",
    )
    monkeypatch.chdir(project)
    _write_config(hermes_home, "updates:\n  check: true\n")
    assert repo.configured_repository_url() is None


def test_unset_history_fetch_still_names_origin(hermes_home):
    _write_config(hermes_home, "updates:\n  check: true\n")
    assert repo.history_fetch_remote_args() == ["origin"]
    assert repo.promisor_origin_override() == ()


def test_shallow_heal_uses_configured_repository(hermes_home, https_remote, tmp_path, monkeypatch):
    url, bare, cert = https_remote
    monkeypatch.setenv("GIT_SSL_CAINFO", str(cert))
    _write_config(hermes_home, f"updates:\n  repository_url: {url}\n")
    checkout = tmp_path / "shallow"
    subprocess.run(
        ["git", "clone", "--depth", "1", url, str(checkout)], check=True, capture_output=True,
        env={**os.environ, "GIT_SSL_CAINFO": str(cert)},
    )
    _git(checkout, "remote", "set-url", "origin", "https://127.0.0.1:1/unreachable.git")
    origin_before = _git(checkout, "remote", "get-url", "origin")
    from hermes_cli.gitlock import heal_shallow_history

    assert heal_shallow_history(checkout, "main") is True
    assert _git(checkout, "remote", "get-url", "origin") == origin_before
    assert _git(checkout, "rev-parse", "HEAD") == _git(bare, "rev-parse", "main")


def test_tag_refresh_uses_configured_repository(hermes_home, https_remote, tmp_path, monkeypatch):
    url, bare, cert = https_remote
    monkeypatch.setenv("GIT_SSL_CAINFO", str(cert))
    _write_config(hermes_home, f"updates:\n  repository_url: {url}\n")
    checkout = tmp_path / "tagged"
    subprocess.run(
        ["git", "clone", "--no-tags", url, str(checkout)], check=True, capture_output=True,
        env={**os.environ, "GIT_SSL_CAINFO": str(cert)},
    )
    _git(checkout, "remote", "set-url", "origin", "https://127.0.0.1:1/unreachable.git")
    from hermes_cli.gitlock import fetch_full_commit_graph

    fetch_full_commit_graph(checkout)
    assert _git(checkout, "rev-parse", "v1.2.3") == _git(bare, "rev-parse", "v1.2.3")
    assert "127.0.0.1:1" in _git(checkout, "remote", "get-url", "origin")


def test_downgrade_guard_does_not_call_github(hermes_home, https_remote, tmp_path, monkeypatch):
    url, bare, cert = https_remote
    monkeypatch.setenv("GIT_SSL_CAINFO", str(cert))
    _write_config(hermes_home, f"updates:\n  repository_url: {url}\n")
    checkout = tmp_path / "guard"
    subprocess.run(
        ["git", "clone", url, str(checkout)], check=True, capture_output=True,
        env={**os.environ, "GIT_SSL_CAINFO": str(cert)},
    )
    _git(checkout, "remote", "set-url", "origin", "https://127.0.0.1:1/unreachable.git")
    sha = _git(bare, "rev-parse", "main")

    def _no_http(*_args, **_kwargs):
        raise AssertionError("GitHub must not be contacted")

    monkeypatch.setattr("urllib.request.urlopen", _no_http)
    # The fixture tree has no runtime ledger, so a readable target predates it.
    assert repo.mirror_runtime_verdict(["git"], checkout, sha) is True


_SHA_A = "a" * 40
_SHA_B = "b" * 40
_SET_URL = "updates:\n  repository_url: https://gitlab.example.com/group/hermes.git\n"
_INVALID_URL = "updates:\n  repository_url: http://gitlab.example.com/group/hermes.git\n"
_UNSET = "updates:\n  check: true\n"


class _CompareResponse:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self, limit=None):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _record_compare(monkeypatch):
    calls = []

    def _open(request, timeout=None):
        calls.append(getattr(request, "full_url", request))
        return _CompareResponse(b'{"ahead_by": 4, "status": "ahead", "commits": []}')

    monkeypatch.setattr("urllib.request.urlopen", _open)
    return calls


def _forbid_github(monkeypatch):
    def _no_http(*_args, **_kwargs):
        raise AssertionError("GitHub must not be contacted")

    monkeypatch.setattr("urllib.request.urlopen", _no_http)


@pytest.mark.parametrize("config", [_SET_URL, _INVALID_URL])
def test_github_compare_skips_github_when_repository_is_set_or_invalid(hermes_home, monkeypatch, config):
    _write_config(hermes_home, config)
    _forbid_github(monkeypatch)
    from hermes_cli import source_check

    assert source_check._github_compare(_SHA_A, _SHA_B) is None
    assert source_check._github_compare_behind(_SHA_A, _SHA_B) is None


def test_github_compare_still_asks_github_when_repository_is_unset(hermes_home, monkeypatch):
    _write_config(hermes_home, _UNSET)
    calls = _record_compare(monkeypatch)
    from hermes_cli import source_check

    payload = source_check._github_compare(_SHA_A, _SHA_B)
    assert payload["ahead_by"] == 4
    assert source_check._github_compare_behind(_SHA_A, _SHA_B) == 4
    assert calls and all("api.github.com" in str(url) for url in calls)


def _diverged_checkout(tmp_path):
    """A depth-1 checkout whose target commit is not local, so a count needs the remote graph."""
    source = tmp_path / "source"
    _seed_repo(source, tag=None)
    root = tmp_path / "checkout"
    subprocess.run(
        ["git", "clone", "--depth", "1", str(source), str(root)],
        check=True, capture_output=True,
    )
    head = _git(root, "rev-parse", "HEAD")
    (source / "README").write_text("two\n", encoding="utf-8")
    _git(source, "add", "README")
    _git(source, "commit", "-m", "two")
    target = _git(source, "rev-parse", "HEAD")
    return root, head, target


@pytest.mark.parametrize("config", [_SET_URL, _INVALID_URL])
def test_shallow_callers_skip_github_when_repository_is_set_or_invalid(
    hermes_home, monkeypatch, tmp_path, config,
):
    """Apply count, --check verdict, passive behind count, and release ancestry."""
    _write_config(hermes_home, config)
    _forbid_github(monkeypatch)
    root, head, target = _diverged_checkout(tmp_path)
    from hermes_cli import source_check
    from hermes_cli.source_releases import _head_containing
    from hermes_cli.update_cmd_check import report_shallow_verdict

    # update_cmd apply path and update --check both recover a shallow count here.
    assert source_check._github_compare_behind(head, target) is None
    report_shallow_verdict(["git"], root, target)

    checkout = source_check._Checkout(
        root, "git", None, head, "main", "https://github.com/NousResearch/hermes-agent.git",
        "NousResearch/hermes-agent", False,
    )
    assert source_check._behind_count(checkout, target) == (source_check.UPDATE_AVAILABLE_NO_COUNT, [])
    assert _head_containing(["git"], root, target, "NousResearch/hermes-agent") == (head, False)


def test_shallow_callers_still_ask_github_when_repository_is_unset(hermes_home, monkeypatch, tmp_path):
    _write_config(hermes_home, _UNSET)
    calls = _record_compare(monkeypatch)
    root, head, target = _diverged_checkout(tmp_path)
    from hermes_cli import source_check
    from hermes_cli.source_releases import _head_containing
    from hermes_cli.update_cmd_check import report_shallow_verdict

    assert source_check._github_compare_behind(head, target) == 4
    report_shallow_verdict(["git"], root, target)
    checkout = source_check._Checkout(
        root, "git", None, head, "main", "https://github.com/NousResearch/hermes-agent.git",
        "NousResearch/hermes-agent", False,
    )
    behind, _commits = source_check._behind_count(checkout, target)
    assert behind == 4
    _head_containing(["git"], root, target, "NousResearch/hermes-agent")
    assert len(calls) >= 4


def test_zip_fallback_stops_on_invalid_repository_url(hermes_home, monkeypatch, capsys):
    _write_config(hermes_home, _INVALID_URL)
    from hermes_cli import update_cmd_zip

    monkeypatch.setattr(
        "urllib.request.urlretrieve",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("GitHub was not contacted")),
    )
    with pytest.raises(SystemExit) as stopped:
        update_cmd_zip._update_via_zip(type("Args", (), {"branch": None})())
    assert stopped.value.code == 1
    assert "GitHub was not contacted" in capsys.readouterr().out


def test_zip_fallback_unset_repository_does_not_stop_for_the_key(hermes_home, monkeypatch, capsys):
    _write_config(hermes_home, _UNSET)
    from hermes_cli import main as hermes_main
    from hermes_cli import update_cmd_zip

    monkeypatch.setattr(hermes_main, "_resolve_update_branch", lambda _args: "not-main")
    with pytest.raises(SystemExit) as stopped:
        update_cmd_zip._update_via_zip(type("Args", (), {"branch": "not-main"})())
    assert stopped.value.code == 1
    assert "not supported on the Windows ZIP-fallback" in capsys.readouterr().out
