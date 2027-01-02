"""A rate-limited `hermes update` fetch retries with the user's own GitHub credential (#105857).

GitHub throttles anonymous git by IP with HTTP 429, and git only consults a credential helper
after a 401, so a working `gh auth login` / GITHUB_TOKEN was never sent. The update fetch stays
anonymous first and attaches a credential only when GitHub answers 429, and every attempt runs
through the updater's custody runner (``update_custody.run_git``), credentialed retries included.
"""

import base64
import subprocess
from unittest.mock import MagicMock

import pytest

from hermes_cli import git_credentials, update_cmd
from hermes_cli.update_cmd_git import _git_fetch

GITHUB_URL = "https://github.com/NousResearch/hermes-agent.git"
FETCH = ["fetch", "origin", "+refs/heads/main:refs/remotes/origin/main"]
RATE_LIMITED = ("remote: This request was rate-limited due to too many requests.\n"
                "error: RPC failed; HTTP 429 curl 22 The requested URL returned error: 429\n")


def _auth_header(env) -> str | None:
    return next((env[f"GIT_CONFIG_VALUE_{i}"] for i in range(int(env.get("GIT_CONFIG_COUNT", "0")))
                 if env[f"GIT_CONFIG_VALUE_{i}"].startswith("Authorization:")), None)


@pytest.fixture
def git(monkeypatch):
    """Fake git: `remote get-url` answers ``git.url``; a fetch is answered 429 unless it carries
    an Authorization header. Records every fetch's header (None = anonymous), and every fetch
    spawned without the custody runner's config in its argv."""
    git = MagicMock(url=GITHUB_URL, fetches=[], outside_custody=[], anonymous_ok=False)

    def run(argv, **kw):
        if "get-url" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout=git.url + "\n", stderr="")
        header = _auth_header(kw["env"])
        git.fetches.append(header)
        if "gc.autoDetach=false" not in argv:
            git.outside_custody.append(header)
        ok = header is not None or git.anonymous_ok
        return subprocess.CompletedProcess(argv, 0 if ok else 128, stdout="", stderr="" if ok else RATE_LIMITED)

    monkeypatch.setattr(update_cmd, "_m", lambda: MagicMock(PROJECT_ROOT="/repo"))
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(git_credentials, "_env_github_token", lambda: None)
    monkeypatch.setattr(git_credentials, "_credential_fill", lambda origin: None)
    return git


def test_rate_limited_fetch_retries_once_with_the_gh_login(git, monkeypatch):
    monkeypatch.setattr(git_credentials, "_gh_cli_token", lambda: "gho_live")

    result = _git_fetch(["git"], FETCH, "origin")

    assert result.returncode == 0
    expected = "Authorization: basic " + base64.b64encode(b"x-access-token:gho_live").decode()
    assert git.fetches == [None, expected]
    assert git.outside_custody == []

    # Happy path: an anonymous success spends exactly one fetch and resolves no credential.
    git.fetches.clear()
    git.anonymous_ok = True
    monkeypatch.setattr(git_credentials, "_gh_cli_token", lambda: pytest.fail("credential resolved"))
    assert _git_fetch(["git"], FETCH, "origin").returncode == 0
    assert git.fetches == [None]


def test_rate_limited_fetch_without_a_credential_says_how_to_add_one(git, monkeypatch, capsys):
    monkeypatch.setattr(git_credentials, "_gh_cli_token", lambda: None)

    result = _git_fetch(["git"], FETCH, "origin")

    assert result.returncode != 0 and git.fetches == [None]
    update_cmd._print_fetch_failure(result.stderr)
    out = capsys.readouterr().out
    assert "rate limiting" in out and "gh auth login" in out and "GITHUB_TOKEN" in out


def test_non_github_remote_never_resolves_a_credential_on_429(git, monkeypatch):
    git.url = "https://git.example.test/mirror/hermes-agent.git"
    monkeypatch.setattr(git_credentials, "_credential_fill", lambda origin: pytest.fail("credential resolved"))

    assert _git_fetch(["git"], FETCH, "origin").returncode != 0
    assert git.fetches == [None]


def test_existing_callers_do_not_retry_a_429(git, monkeypatch):
    monkeypatch.setattr(git_credentials, "_gh_cli_token", lambda: "gho_live")

    result = git_credentials.run_git_with_credential_fallback(
        ["git", "clone", GITHUB_URL], GITHUB_URL, env={}, capture_output=True, text=True)

    assert result.returncode != 0 and git.fetches == [None]


def test_release_tag_fetch_after_a_rate_limited_update_also_retries(git, monkeypatch, tmp_path, capsys):
    """The stable update fetches the release's own tag right after the release commit; the same IP
    throttle answers it, so it retries with the credential too instead of losing the tag."""
    from hermes_cli import update_cmd_check

    monkeypatch.setattr(git_credentials, "_gh_cli_token", lambda: "gho_live")
    real_run = subprocess.run
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: (
        subprocess.CompletedProcess(argv, 1, stdout="", stderr="") if "rev-parse" in argv
        else real_run(argv, **kw)))

    update_cmd_check.fetch_release_tag(["git"], tmp_path, {"release_tag": "v9.9.9"})

    assert git.fetches[0] is None and git.fetches[1] is not None and len(git.fetches) == 2
    assert git.outside_custody == []
    assert "Could not fetch" not in capsys.readouterr().out


def test_non_throttling_failure_mentioning_rate_limit_ref_never_resolves_credential(git, monkeypatch):
    """A ref or branch name containing 'rate-limit' must not trigger credential lookup or 429 classification."""
    stderr = "fatal: couldn't find remote ref fix/update-fetch-rate-limit-credential\n"
    monkeypatch.setattr(
        subprocess, "run",
        lambda argv, **kw: (
            subprocess.CompletedProcess(argv, 0, stdout=git.url + "\n", stderr="") if "get-url" in argv
            else subprocess.CompletedProcess(argv, 128, stdout="", stderr=stderr)
        ),
    )
    monkeypatch.setattr(git_credentials, "_gh_cli_token", lambda: pytest.fail("credential resolved"))

    result = _git_fetch(["git"], FETCH, "origin")

    assert result.returncode == 128
    assert not git_credentials.is_rate_limited(stderr)
    assert "rate limiting" not in update_cmd._classify_fetch_failure(stderr)


def test_verbose_rate_limited_failure_keeps_login_hint_visible(git, monkeypatch, capsys):
    """The login hint stays visible even when stderr exceeds the 15-line excerpt cap."""
    verbose_429 = "".join(f"remote: trace line {i}\n" for i in range(20)) + RATE_LIMITED
    monkeypatch.setattr(
        subprocess, "run",
        lambda argv, **kw: (
            subprocess.CompletedProcess(argv, 0, stdout=git.url + "\n", stderr="") if "get-url" in argv
            else subprocess.CompletedProcess(argv, 128, stdout="", stderr=verbose_429)
        ),
    )
    monkeypatch.setattr(git_credentials, "_gh_cli_token", lambda: None)

    result = _git_fetch(["git"], FETCH, "origin")
    update_cmd._print_fetch_failure(result.stderr)
    out = capsys.readouterr().out

    assert "more lines omitted" in out
    assert "gh auth login" in out and "GITHUB_TOKEN" in out
