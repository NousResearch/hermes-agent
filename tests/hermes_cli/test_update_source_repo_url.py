"""updates.repo_url: the configurable repository `hermes update` pulls from."""
import subprocess

import pytest

from hermes_cli import update_source
from hermes_cli.update_source import (
    apply_configured_origin, configured_repo_url, configured_repository, normalize_repo_url)


@pytest.mark.parametrize("raw, expected", [
    (None, None),
    ("", None),
    ("   ", None),
    ("yapperyap/hermes-agent", "https://github.com/yapperyap/hermes-agent.git"),
    ("yapperyap/hermes-agent.git", "https://github.com/yapperyap/hermes-agent.git"),
    ("https://github.com/yapperyap/hermes-agent", "https://github.com/yapperyap/hermes-agent"),
    ("https://gitlab.example.com:8443/team/hermes.git", "https://gitlab.example.com:8443/team/hermes.git"),
    ("git@github.com:yapperyap/hermes-agent.git", "git@github.com:yapperyap/hermes-agent.git"),
    ("ssh://git@github.com/yapperyap/hermes-agent.git", "ssh://git@github.com/yapperyap/hermes-agent.git"),
])
def test_normalize_accepts_supported_spellings(raw, expected):
    assert normalize_repo_url(raw) == expected


@pytest.mark.parametrize("raw", [
    "--upload-pack=touch /tmp/pwned",  # would be parsed as a git option
    "-c core.sshCommand=evil",
    "http://github.com/a/b",  # plaintext transport
    "file:///etc",
    "../outside",
    "./a",
    "owner/repo with space",
    "just-a-word",
    42,
])
def test_normalize_rejects_unsafe_or_unknown(raw):
    with pytest.raises(ValueError):
        normalize_repo_url(raw)


def test_configured_repo_url_reads_updates_section():
    cfg = {"updates": {"repo_url": "yapperyap/hermes-agent"}}
    assert configured_repo_url(cfg) == "https://github.com/yapperyap/hermes-agent.git"
    assert configured_repository(cfg) == "yapperyap/hermes-agent"


def test_configured_repository_is_none_for_non_github():
    assert configured_repository({"updates": {"repo_url": "https://gitlab.com/a/b.git"}}) is None


def test_invalid_value_warns_once_and_is_ignored(capsys):
    update_source._WARNED.clear()
    cfg = {"updates": {"repo_url": "-oops"}}
    assert configured_repo_url(cfg) is None
    assert configured_repo_url(cfg) is None
    assert capsys.readouterr().out.count("Ignoring updates.repo_url") == 1


@pytest.mark.parametrize("cfg", [{}, {"updates": None}, {"updates": {"repo_url": ""}}])
def test_unset_or_malformed_section_is_unset(cfg):
    assert configured_repo_url(cfg) is None


def test_default_config_ships_empty_repo_url():
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    assert DEFAULT_CONFIG["updates"]["repo_url"] == ""


def _git(root, *args):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    return tmp_path


def _runner(root):
    return lambda gc, a: subprocess.run([*gc, *a], cwd=root, capture_output=True, text=True, check=False)


def test_apply_sets_origin_when_it_differs(repo):
    _git(repo, "remote", "add", "origin", "https://github.com/NousResearch/hermes-agent.git")
    url = apply_configured_origin(["git"], repo, run=_runner(repo),
                                  config={"updates": {"repo_url": "yapperyap/hermes-agent"}})
    assert url == "https://github.com/yapperyap/hermes-agent.git"
    assert _git(repo, "remote", "get-url", "origin").stdout.strip() == url


def test_apply_adds_origin_when_missing(repo):
    url = apply_configured_origin(["git"], repo, run=_runner(repo),
                                  config={"updates": {"repo_url": "https://example.com/x/y.git"}})
    assert url == "https://example.com/x/y.git"
    assert _git(repo, "remote", "get-url", "origin").stdout.strip() == url


def test_apply_keeps_equivalent_ssh_origin(repo):
    """An ssh origin for the same GitHub repo keeps its credentials; nothing is rewritten."""
    ssh = "git@github.com:yapperyap/hermes-agent.git"
    _git(repo, "remote", "add", "origin", ssh)
    url = apply_configured_origin(["git"], repo, run=_runner(repo),
                                  config={"updates": {"repo_url": "yapperyap/hermes-agent"}})
    assert url == "https://github.com/yapperyap/hermes-agent.git"
    assert _git(repo, "remote", "get-url", "origin").stdout.strip() == ssh


def test_apply_is_noop_when_unset(repo):
    _git(repo, "remote", "add", "origin", "https://github.com/NousResearch/hermes-agent.git")
    assert apply_configured_origin(["git"], repo, run=_runner(repo), config={}) is None
    assert "NousResearch" in _git(repo, "remote", "get-url", "origin").stdout


def test_apply_reports_failure_and_returns_none(repo, capsys):
    def failing(gc, args):
        if args[:2] == ["remote", "get-url"]:
            return subprocess.CompletedProcess(args, 0, "https://github.com/a/b.git\n", "")
        return subprocess.CompletedProcess(args, 1, "", "locked")
    assert apply_configured_origin(["git"], repo, run=failing,
                                   config={"updates": {"repo_url": "c/d"}}) is None
    assert "Could not point origin" in capsys.readouterr().out


def test_source_repository_prefers_configured(monkeypatch):
    from hermes_cli import source_releases

    monkeypatch.setattr(update_source, "configured_repo_url",
                        lambda config=None: "https://github.com/yapperyap/hermes-agent.git")
    assert source_releases.source_repository() == "yapperyap/hermes-agent"


def test_source_repository_defaults_to_official(monkeypatch):
    from hermes_cli import source_releases

    monkeypatch.setattr(update_source, "configured_repo_url", lambda config=None: None)
    assert source_releases.source_repository() == source_releases.OFFICIAL_REPOSITORY
