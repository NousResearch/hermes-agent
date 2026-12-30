"""The gh CLI token rung must survive wrappers that print to stdout (#138444).

`gh` reached through a PATH wrapper (mise/asdf shims, corporate hooks) can emit
its own status lines to stdout around the real ``gh auth token`` answer. The
capture then holds wrapper noise plus the token, and the embedded newline makes
the ``Authorization`` header invalid — killing ``hermes update`` even though the
anonymous rung of the ladder would have succeeded.
"""

from __future__ import annotations

import subprocess

import pytest

from hermes_cli import git_credentials, github_api, source_check

TOKEN = "gho_" + "x" * 36
LEGACY = "0123456789abcdef0123456789abcdef01234567"
# Stateless installation token shape: ghs_<app id>_<JWT>, base64url segments joined by dots.
STATELESS = "ghs_123456_" + "eyJhbGciOiJSUzI1NiJ9." + "eyJ" + "a-b_C" * 90 + ".sig-nature_x"
MISE = "mise ~/.config/mise/config.toml tools: gh@2.102.0"


@pytest.mark.parametrize("capture, expected", [
    (f"{MISE}\n{TOKEN}\n", TOKEN),
    (f"{MISE}\n{TOKEN}\nwrapper done\n", TOKEN),
    (f"{TOKEN}\n", TOKEN),
    (f"{LEGACY}\n", LEGACY),
    (f"{MISE}\n{STATELESS}\n", STATELESS),
    (f"{MISE}\n", None),
])
def test_only_the_token_line_of_a_gh_capture_becomes_the_credential(monkeypatch, capture, expected):
    """Both gh rungs: the update check's (github_api) and git auth's (git_credentials)."""
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.setattr(github_api, "_gh_cli_cache", None)
    monkeypatch.setattr(github_api, "_gh_cli_probed", False)
    monkeypatch.setattr(git_credentials.shutil, "which", lambda name: "/usr/bin/gh")
    probe = subprocess.CompletedProcess(args=["gh", "auth", "token"], returncode=0, stdout=capture, stderr="")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: probe)

    assert github_api.github_token() == expected
    assert git_credentials._gh_cli_token() == expected


def test_an_unsendable_token_is_not_sent_and_response_errors_keep_the_credential(monkeypatch, caplog):
    """A token that cannot form a header (one pasted into GITHUB_TOKEN, say) costs the request
    its credential, not the update check, and is never quoted. A ValueError from an
    authenticated response (an undecodable body) is not a header problem: no anonymous retry."""
    calls = []

    def _fake_request_with(url, accept, token):
        calls.append(token)
        if token is not None:
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")
        return "{}"

    monkeypatch.setattr(source_check, "_request_with", _fake_request_with)
    monkeypatch.setattr(github_api, "github_token", lambda: "noisy\nghp_secret")
    with caplog.at_level("DEBUG", logger="hermes_cli.source_check"):
        assert source_check._request("https://api.github.com/fixture") == "{}"
    assert calls == [None]
    assert "ghp_secret" not in caplog.text

    monkeypatch.setattr(github_api, "github_token", lambda: TOKEN)
    with pytest.raises(UnicodeDecodeError):
        source_check._request("https://api.github.com/fixture")
    assert calls == [None, TOKEN]
