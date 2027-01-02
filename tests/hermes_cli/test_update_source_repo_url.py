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


def test_origin_change_never_prints_embedded_credentials(repo, capsys):
    old = "https://user:private-token@git.example.org/team/old.git"
    _git(repo, "remote", "add", "origin", old)
    apply_configured_origin(["git"], repo, run=_runner(repo), config={"updates": {"repo_url": "new/repo"}})
    assert "private-token" not in capsys.readouterr().out
    update_source._WARNED.clear()
    assert configured_repo_url({"updates": {"repo_url": old}}) is None
    assert "private-token" not in capsys.readouterr().out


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


def test_a_failed_remote_rewrite_stops_before_the_old_origin_is_used(repo, monkeypatch, capsys):
    old = "https://github.com/a/old.git"
    _git(repo, "remote", "add", "origin", old)
    (repo / ".git" / "config.lock").touch()  # git itself refuses the set-url
    monkeypatch.setattr(update_source, "configured_repo_url", lambda *a, **k: "https://github.com/c/d.git")
    commands = []

    def run(gc, args):
        commands.append(args)
        return _runner(repo)(gc, args)
    with pytest.raises(SystemExit) as stop:
        update_source.resolve_update_origin(["git"], repo, has_git=True, run=run,
                                            read_origin=lambda *_: old, is_fork=lambda _: True)
    assert stop.value.code == 1
    assert not any("fetch" in args for args in commands)
    assert _git(repo, "remote", "get-url", "origin").stdout.strip() == old
    assert "Could not point origin" in capsys.readouterr().out


def test_paths_differing_only_in_case_are_different_repositories(repo):
    _git(repo, "remote", "add", "origin", "https://git.example.com/Team/Repo.git")
    url = "https://git.example.com/team/repo.git"
    apply_configured_origin(["git"], repo, run=_runner(repo), config={"updates": {"repo_url": url}})
    assert _git(repo, "remote", "get-url", "origin").stdout.strip() == url


def test_github_paths_ignore_case(repo):
    ssh = "git@github.com:Someone/Fork.git"
    _git(repo, "remote", "add", "origin", ssh)
    apply_configured_origin(["git"], repo, run=_runner(repo), config={"updates": {"repo_url": "someone/fork"}})
    assert _git(repo, "remote", "get-url", "origin").stdout.strip() == ssh


def test_source_repository_prefers_configured(monkeypatch):
    from hermes_cli import source_releases

    monkeypatch.setattr(update_source, "configured_repo_url",
                        lambda config=None: "https://github.com/yapperyap/hermes-agent.git")
    assert source_releases.source_repository() == "yapperyap/hermes-agent"


def test_source_repository_defaults_to_official(monkeypatch):
    from hermes_cli import source_releases

    monkeypatch.setattr(update_source, "configured_repo_url", lambda config=None: None)
    assert source_releases.source_repository() == source_releases.OFFICIAL_REPOSITORY

@pytest.mark.parametrize("check", [False, True])
def test_saved_branch_drives_check_and_apply(monkeypatch, check):
    from argparse import Namespace
    from hermes_cli import config, main, update_cmd, update_contract, update_cmd_check

    monkeypatch.setattr(config, "is_managed", lambda: False)
    monkeypatch.setattr(update_contract, "evaluate_update_admission", lambda root: None)
    monkeypatch.setattr(config, "load_config", lambda: {"updates": {"branch": "team/dev-test", "repo_url": "org/fork"}})
    seen = {}
    monkeypatch.setattr(update_cmd, "_cmd_update_check", lambda **kw: seen.update(kw))
    args = Namespace(branch=None, channel=None, check=check)
    assert main._update_preflight_handled(args) is check
    assert args.branch == "team/dev-test"
    if check:
        assert seen == {"branch": args.branch, "branch_explicit": True}
    else:
        assert update_cmd_check.select_apply_target(args, args.branch, {}, git_cmd=None, stop=None) == (
            "origin/team/dev-test", None, False, "org/fork")

@pytest.mark.parametrize("bad", ["-x", "refs/heads/main", "a..b", "dev:main", "HEAD", "@{-1}", "a b", "dev.lock", True])
def test_invalid_branch_refused(bad):
    with pytest.raises(ValueError, match="updates.branch"):
        update_source.configured_branch({"updates": {"branch": bad}})


@pytest.mark.parametrize("branch, channel", [("once", None), (None, "stable")])
def test_one_run_override(branch, channel, monkeypatch):
    from argparse import Namespace
    monkeypatch.setattr(update_source, "configured_branch", lambda: "dev-test")
    args = Namespace(branch=branch, channel=channel)
    update_source.use_saved_branch(args)
    assert args.branch == branch


def test_check_fetches_saved_repo_without_changing_origin(repo, monkeypatch):
    from hermes_cli import update_cmd_check
    _git(repo, "remote", "add", "origin", "./missing")
    _git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "--allow-empty", "-m", "base")
    _git(repo, "branch", "team/dev-test")
    url = "https://github.com/example/testing.git"
    _git(repo, "config", f"url.{repo.as_uri()}.insteadOf", url)
    monkeypatch.setattr(update_source, "configured_repo_url", lambda *a, **k: url)
    result, ref = update_cmd_check.fetch_compare_branch(["git"], repo, "team/dev-test", [])
    assert result.returncode == 0, result.stderr
    assert _git(repo, "rev-parse", ref).stdout == _git(repo, "rev-parse", "HEAD").stdout
    assert _git(repo, "remote", "get-url", "origin").stdout.strip() == "./missing"
