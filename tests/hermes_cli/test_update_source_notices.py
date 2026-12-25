"""updates.repo_url / updates.branch are in config.yaml by default, and every update notice names them."""
import subprocess

import pytest

import hermes_yaml as yaml

from hermes_cli import banner, source_check, update_cmd_check
from hermes_cli.config import DEFAULT_CONFIG, migrate_config, seed_config_file
from hermes_cli.update_source import configured_branch, configured_repo_url, source_label

KEYS = {"repo_url": "", "branch": ""}
FORK = {"repo_url": "someone/fork", "branch": "dev-test"}


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("HERMES_REVISION", raising=False)
    monkeypatch.delenv("HERMES_MANAGED", raising=False)
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    return root


def _write(home, **config):
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


def _updates(home):
    return yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))["updates"]


@pytest.mark.parametrize("stamp", [{"_config_version": 61}, {}])
@pytest.mark.parametrize("existing", [{}, {"repo_url": "someone/fork"}, {"check": False, "branch": "dev-test"}])
def test_migration_writes_the_missing_keys_and_keeps_every_value(home, stamp, existing):
    _write(home, **stamp, updates=existing)
    migrate_config(interactive=False, quiet=True)
    assert _updates(home) == {**KEYS, **existing}
    before = (home / "config.yaml").read_bytes()
    migrate_config(interactive=False, quiet=True)
    assert (home / "config.yaml").read_bytes() == before


def test_migration_adds_the_section_and_a_later_save_keeps_it(home):
    from hermes_cli.config import load_config, save_config
    _write(home, _config_version=61, model={"provider": "openrouter"})
    migrate_config(interactive=False, quiet=True)
    save_config(load_config())
    assert _updates(home) == KEYS


def test_an_unrelated_save_does_not_add_the_keys(home):
    """Only a new file and the migration write blanks; a remote config would see them as an edit."""
    from hermes_cli.config import load_config, save_config
    _write(home, _config_version=DEFAULT_CONFIG["_config_version"], model={"provider": "openrouter"})
    config = load_config()
    config["model"]["provider"] = "nous"
    save_config(config)
    assert "updates" not in yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("template", [True, False])
def test_a_new_install_starts_with_the_keys(home, template):
    """Installers copy the template; without one `hermes setup` saves the loaded defaults."""
    missing = home / "no-template.yaml"
    assert seed_config_file(home / "config.yaml", None if template else missing) is template
    assert {key: _updates(home)[key] for key in KEYS} == KEYS
    assert {key: DEFAULT_CONFIG["updates"][key] for key in KEYS} == KEYS


def test_a_blank_profile_follows_the_root_config_and_never_mixes_the_pair(home, monkeypatch):
    _write(home, updates=FORK)
    profile = home / "profiles" / "work"
    _write(profile, updates=KEYS)
    for read in ({"home": profile}, {}):
        if not read:
            monkeypatch.setenv("HERMES_HOME", str(profile))
        assert configured_repo_url(**read) == "https://github.com/someone/fork.git"
        assert configured_branch(**read) == "dev-test"
    _write(profile, updates={"repo_url": "other/repo", "branch": ""})
    assert configured_repo_url(home=profile) == "https://github.com/other/repo.git"
    assert configured_branch(home=profile) is None


@pytest.mark.parametrize("origin, branch, label", [
    ("git@github.com:someone/fork.git", "dev-test", "someone/fork@dev-test"),
    ("https://user:secret@git.example.com/a/b.git", "x", "https://git.example.com/a/b.git@x"),
    ("https://github.com/someone/fork.git", None, "someone/fork"),
])
def test_source_label_never_shows_credentials(origin, branch, label):
    assert source_label(origin, branch) == label


@pytest.fixture
def checkout(tmp_path):
    """A clone of the official origin whose configured fork is two commits ahead on dev-test."""
    root, fork = tmp_path / "checkout", tmp_path / "fork.git"

    def git(*args, cwd=root):
        return subprocess.run(["git", "-c", "user.name=F", "-c", "user.email=f@example.invalid", *args],
                              cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8").stdout.strip()
    root.mkdir()
    git("init", "-qb", "main")
    git("commit", "--allow-empty", "-qm", "base")
    head = git("rev-parse", "HEAD")
    git("checkout", "-qb", "dev-test")
    git("commit", "--allow-empty", "-qm", "one")
    git("commit", "--allow-empty", "-qm", "two")
    git("clone", "-q", "--bare", str(root), str(fork))
    git("checkout", "-q", "main")
    git("branch", "-D", "dev-test")
    git("remote", "add", "origin", "https://github.com/NousResearch/hermes-agent.git")
    git("config", f"url.{fork.as_uri()}.insteadOf", "https://github.com/someone/fork.git")
    return root, git, head


@pytest.fixture
def github(monkeypatch):
    """No GitHub API: branch tips come from git, counts are recorded per repository."""
    compared = []

    def no_api(*_args, **_kwargs):
        raise OSError("offline")
    monkeypatch.setattr(source_check, "_request", no_api)
    monkeypatch.setattr(source_check, "_github_compare",
                        lambda _head, _target, repository=None: compared.append(repository) or {"ahead_by": 2, "commits": []})
    return compared


def test_the_check_compares_and_names_the_configured_source(home, checkout, github, monkeypatch, tmp_path):
    root, git, _head = checkout
    _write(home, updates=FORK)
    # The Desktop probe passes --home; this process's own home must not decide.
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "unrelated"))
    status = source_check.check_for_updates(install_root=root, home=home)
    assert (status["behind"], status["source"], status["repository"]) == (2, "someone/fork@dev-test", "someone/fork")
    assert github == ["someone/fork"]
    assert "NousResearch" in git("remote", "get-url", "origin")
    again = source_check.check_for_updates(install_root=root, home=home)  # cached
    assert again["source"] == "someone/fork@dev-test" and github == ["someone/fork"]


def test_a_missing_configured_branch_is_reported_not_replaced_by_main(home, checkout, github):
    root, _git, _head = checkout
    _write(home, updates={**FORK, "branch": "gone"})
    status = source_check.check_for_updates(install_root=root, home=home)
    assert status["error"] == "branch-not-found" and "someone/fork@gone" in status["message"]
    assert status["behind"] is None and not status.get("updateAvailable")


def test_blank_keys_leave_the_status_unnamed(home, checkout, github):
    root, _git, head = checkout
    _write(home, updates=KEYS)
    status = source_check.check_for_updates(install_root=root, home=home, branch="main")
    assert "source" not in status and "repository" not in status and status["currentSha"] == head


@pytest.mark.parametrize("behind, expected", [
    (3, "3 commits behind someone/fork@dev-test"), (-1, "update available from someone/fork@dev-test")])
def test_banner_notice_names_the_source(monkeypatch, behind, expected):
    assert "someone" not in banner._format_update_notice(behind)
    monkeypatch.setattr(banner, "_update_source", "someone/fork@dev-test")
    assert expected in banner._format_update_notice(behind)


def test_version_output_names_the_source(monkeypatch, capsys):
    from hermes_cli import _startup_fast
    status = {"behind": 1, "source": "someone/fork@dev-test"}
    monkeypatch.setattr(source_check, "check_for_updates", lambda **_: status)
    _startup_fast.print_fast_version_info()
    assert "1 commit behind someone/fork@dev-test" in capsys.readouterr().out


def test_version_label_compares_with_the_configured_branch(home, checkout):
    root, git, head = checkout
    git("update-ref", "refs/remotes/origin/dev-test", head)
    git("commit", "--allow-empty", "-qm", "local")
    _write(home, updates=FORK)
    assert banner.get_git_banner_state(root) is None  # origin still points at another repository
    git("remote", "set-url", "origin", "git@github.com:someone/fork.git")
    state = banner.get_git_banner_state(root)
    assert state is not None and (state["branch"], state["ahead"], state["upstream"]) == ("dev-test", 1, head[:8])


def test_update_check_prints_the_configured_source_not_a_private_ref(home, checkout, capsys):
    root, _git, _head = checkout
    _write(home, updates=FORK)
    fetched, ref = update_cmd_check.fetch_compare_branch(["git"], root, "dev-test", [])
    assert fetched.returncode == 0, fetched.stderr
    update_cmd_check.report_rev_list_verdict(["git"], root, ref)
    out = capsys.readouterr().out
    assert "2 commits behind someone/fork@dev-test." in out and "refs/" not in out


def test_a_mistyped_branch_is_named_by_version_and_by_a_failed_fetch(home, checkout, monkeypatch, capsys):
    from hermes_cli import _startup_fast
    from hermes_cli.update_cmd_git import _print_fetch_failure
    root, _git, _head = checkout
    _write(home, updates={**FORK, "branch": "gone"})
    status = {"behind": None, "error": "branch-not-found", "message": "updates.branch: someone/fork@gone does not exist."}
    monkeypatch.setattr(source_check, "check_for_updates", lambda **_: status)
    _startup_fast.print_fast_version_info()
    assert "someone/fork@gone does not exist" in capsys.readouterr().out
    failed, _ref = update_cmd_check.fetch_compare_branch(["git"], root, "gone", [])
    _print_fetch_failure(failed.stderr)
    out = capsys.readouterr().out
    assert "updates from someone/fork" in out and "from origin" not in out
