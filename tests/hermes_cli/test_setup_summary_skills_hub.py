"""The setup summary's Skills Hub row reports the credential chain Skills Hub uses (#121131)."""

import stat

import pytest

from hermes_cli.config import load_config
from hermes_cli.setup import _print_setup_summary

_GITHUB_ENV = ("GITHUB_TOKEN", "GH_TOKEN", "GITHUB_APP_ID", "GITHUB_APP_PRIVATE_KEY_PATH",
               "GITHUB_APP_INSTALLATION_ID")


def _summary_with_path(tmp_path, monkeypatch, capsys, bin_dir) -> str:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    for key in _GITHUB_ENV:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PATH", str(bin_dir))  # only the fake gh (or nothing) is resolvable
    monkeypatch.setattr("hermes_cli.nous_subscription.get_nous_portal_account_info", lambda *a, **k: None)
    monkeypatch.setattr("agent.auxiliary_client.get_available_vision_backends", list)
    _print_setup_summary(load_config(), tmp_path)
    return capsys.readouterr().out


@pytest.mark.platforms("posix")  # the fake gh is a shell script
def test_gh_cli_login_counts_as_skills_hub_auth(tmp_path, monkeypatch, capsys):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    gh.write_text('#!/bin/sh\n[ "$1 $2" = "auth token" ] && echo gho_fake_login_shaped_like_a_real_token && exit 0\nexit 1\n',
                  encoding="utf-8")
    gh.chmod(gh.stat().st_mode | stat.S_IEXEC)

    out = _summary_with_path(tmp_path, monkeypatch, capsys, bin_dir)

    assert "Skills Hub (GitHub)" in out
    assert "Skills Hub (GitHub) (missing GITHUB_TOKEN)" not in out


def test_no_github_credential_still_reports_missing(tmp_path, monkeypatch, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()

    out = _summary_with_path(tmp_path, monkeypatch, capsys, empty)

    assert "Skills Hub (GitHub) (missing GITHUB_TOKEN)" in out
