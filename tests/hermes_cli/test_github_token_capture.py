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
MISE = "mise ~/.config/mise/config.toml tools: gh@2.102.0"


@pytest.mark.parametrize("capture, expected", [
    (f"{MISE}\n{TOKEN}\n", TOKEN),
    (f"{MISE}\n{TOKEN}\nwrapper done\n", TOKEN),
    (f"{TOKEN}\n", TOKEN),
    (f"{LEGACY}\n", LEGACY),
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


def test_an_unsendable_token_falls_back_to_anonymous_without_quoting_it(monkeypatch, caplog):
    """A token that still cannot form a header (one pasted into GITHUB_TOKEN, say) costs the
    request its credential, not the update check, and the ValueError quoting it never surfaces."""
    calls = []

    def _fake_request_with(url, accept, token):
        calls.append(token)
        if token is not None:
            raise ValueError("Invalid header value b'Bearer noisy\\nghp_secret'")
        return "{}"

    monkeypatch.setattr(source_check, "_request_with", _fake_request_with)
    monkeypatch.setattr(github_api, "github_token", lambda: "noisy\nghp_secret")
    with caplog.at_level("DEBUG", logger="hermes_cli.source_check"):
        assert source_check._request("https://api.github.com/fixture") == "{}"
    assert calls == ["noisy\nghp_secret", None]
    assert "ghp_secret" not in caplog.text
