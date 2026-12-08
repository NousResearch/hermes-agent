"""Exact-commit plugin installation and source metadata."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tests.hermes_cli.plugin_worker_support import (
    isolated_python as isolated_python,  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import
    plugin_world as plugin_world,  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import
)
import hermes_yaml as yaml

from hermes_cli.subcommands.plugins import build_plugins_parser


@pytest.fixture(autouse=True)
def _offline_pm(plugin_world):
    # Keep real worker publication/rollback, without provisioning pinned tools
    # into every temporary home. These installs start with no plugin selection.
    (plugin_world.home / "config.yaml").unlink()


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def _commit(repo: Path, message: str, marker: str) -> str:
    (repo / "marker.txt").write_text(marker, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", message)
    return _git(repo, "rev-parse", "HEAD")


def _plugin_repo(root: Path, name: str = "demo") -> tuple[Path, str, str]:
    repo = root / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "fixture@example.com")
    _git(repo, "config", "user.name", "Fixture")
    (repo / "plugin.yaml").write_text(
        yaml.safe_dump({"name": name, "version": "1.0.0"}), encoding="utf-8"
    )
    old_sha = _commit(repo, "old", "old")
    new_sha = _commit(repo, "new", "new")
    return repo, old_sha, new_sha


def _metadata(home: Path) -> dict:
    return json.loads((home / "plugins" / ".install-metadata.json").read_text())


def test_canonical_source_never_persists_http_credentials():
    from hermes_cli.plugins_cmd import _canonical_source

    assert (
        _canonical_source("https://user:token@example.com/owner/repo.git", None)
        == "https://example.com/owner/repo.git"
    )
    assert (
        _canonical_source("https://example.com/owner/repo.git?token=secret", None)
        == "https://example.com/owner/repo.git"
    )


def test_cloned_origin_never_persists_http_credentials(tmp_path):
    from hermes_cli.plugins_cmd import _scrub_cloned_origin

    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(
        repo,
        "remote",
        "add",
        "origin",
        "https://user:secret@example.com/owner/repo.git?token=secret",
    )

    _scrub_cloned_origin(
        repo,
        "git",
        "https://user:secret@example.com/owner/repo.git?token=secret",
    )

    assert _git(repo, "remote", "get-url", "origin") == (
        "https://example.com/owner/repo.git"
    )
    assert "secret" not in (repo / ".git" / "config").read_text(encoding="utf-8")


def test_git_errors_never_echo_source_credentials():
    from hermes_cli.plugins_cmd import _safe_git_error

    source = "https://user:secret@example.com/owner/repo.git?token=secret"
    result = subprocess.CompletedProcess(
        args=["git", "clone"],
        returncode=1,
        stdout="",
        stderr=f"fatal: unable to access '{source}': connection failed",
    )

    error = _safe_git_error(result, source)

    assert "secret" not in error
    assert "user:" not in error
    assert "https://example.com/owner/repo.git" in error


def test_exact_ref_installs_old_commit_and_normalizes_uppercase(monkeypatch, tmp_path):
    from hermes_cli.plugins_cmd import _install_plugin_core

    repo, old_sha, new_sha = _plugin_repo(tmp_path)
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))

    target, _manifest, name = _install_plugin_core(
        repo.as_uri(), force=False, ref=old_sha.upper()
    )

    assert name == "demo"
    assert _git(target, "rev-parse", "HEAD") == old_sha
    assert old_sha != new_sha
    assert (target / "marker.txt").read_text() == "old"
    assert _metadata(home) == {
        "demo": {"pinned": True, "revision": old_sha, "source": repo.as_uri()}
    }


@pytest.mark.parametrize(
    "ref",
    ["", "main", "abc", "g" * 40, "a" * 39, "a" * 41, "g" * 64, "a" * 63, "a" * 65],
)
def test_invalid_ref_is_rejected_before_any_install_state(monkeypatch, tmp_path, ref):
    from hermes_cli.plugins_cmd import PluginOperationError, _install_plugin_core

    repo, _old_sha, _new_sha = _plugin_repo(tmp_path)
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))

    with pytest.raises(PluginOperationError, match="full commit SHA"):
        _install_plugin_core(repo.as_uri(), force=False, ref=ref)

    assert not (home / "plugins" / "demo").exists()
    assert not (home / "plugins" / ".install-metadata.json").exists()


def test_subdir_pin_records_source_identity_and_installs_requested_tree(
    monkeypatch, tmp_path
):
    from hermes_cli.plugins_cmd import _install_plugin_core

    repo = tmp_path / "monorepo"
    plugin = repo / "extensions" / "demo"
    plugin.mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "fixture@example.com")
    _git(repo, "config", "user.name", "Fixture")
    (plugin / "plugin.yaml").write_text("name: nested-demo\n", encoding="utf-8")
    (plugin / "value.txt").write_text("old", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "old")
    old_sha = _git(repo, "rev-parse", "HEAD")
    (plugin / "value.txt").write_text("new", encoding="utf-8")
    _git(repo, "commit", "-qam", "new")
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    identifier = f"{repo.as_uri()}#extensions/demo"

    target, _manifest, _name = _install_plugin_core(
        identifier, force=False, ref=old_sha
    )

    assert (target / "value.txt").read_text() == "old"
    assert _metadata(home)["nested-demo"] == {
        "pinned": True,
        "revision": old_sha,
        "source": identifier,
    }


def test_clone_timeout_applies_to_every_network_step_of_a_pinned_install(monkeypatch, tmp_path):
    from hermes_cli import plugins_cmd

    repo, old_sha, _new_sha = _plugin_repo(tmp_path)
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    (home / "config.yaml").write_text("plugins:\n  clone_timeout_seconds: 137\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    run_git = plugins_cmd._run_plugin_git
    calls = []

    def record_git(git_exe, target, *args, **kwargs):
        calls.append((args[0], kwargs.get("timeout")))
        return run_git(git_exe, target, *args, **kwargs)

    monkeypatch.setattr(plugins_cmd, "_run_plugin_git", record_git)
    target, _manifest, _name = plugins_cmd._install_plugin_core(
        repo.as_uri(), force=False, ref=old_sha
    )

    assert _git(target, "rev-parse", "HEAD") == old_sha
    assert {("fetch", 137), ("checkout", 137)} <= set(calls)
    assert {timeout for step, timeout in calls if step in ("clone", "fetch", "checkout")} == {137}


@pytest.mark.parametrize("direct_fetch_works", [True, False])
def test_pinned_install_downloads_the_default_branch_only_when_it_has_to(monkeypatch, tmp_path, direct_fetch_works):
    from hermes_cli import plugins_cmd

    repo, old_sha, _new_sha = _plugin_repo(tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    run_git = plugins_cmd._run_plugin_git
    steps = []

    def git(git_exe, target, *args, **kwargs):
        steps.append(args[0])
        if args[0] == "fetch" and "clone" not in steps and not direct_fetch_works:
            return subprocess.CompletedProcess(args, 128, "", "fatal: Server does not allow request for unadvertised object")
        return run_git(git_exe, target, *args, **kwargs)

    monkeypatch.setattr(plugins_cmd, "_run_plugin_git", git)
    target, _manifest, _name = plugins_cmd._install_plugin_core(repo.as_uri(), force=False, ref=old_sha)

    assert _git(target, "rev-parse", "HEAD") == old_sha
    assert (target / "marker.txt").read_text(encoding="utf-8") == "old"
    assert ("clone" in steps) is not direct_fetch_works


@pytest.mark.parametrize("pinned", [False, True])
def test_subdir_install_downloads_only_that_subdirectory(monkeypatch, tmp_path, pinned):
    from hermes_cli.plugins_cmd import _install_plugin_core

    repo = tmp_path / "monorepo"
    plugin = repo / "integrations" / "hermes"
    plugin.mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "fixture@example.com")
    _git(repo, "config", "user.name", "Fixture")
    _git(repo, "config", "uploadpack.allowFilter", "true")
    (plugin / "plugin.yaml").write_text("name: nested-demo\n", encoding="utf-8")
    (repo / "unrelated.bin").write_bytes(b"x" * 4096)
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "init")
    sha = _git(repo, "rev-parse", "HEAD")
    unrelated_blob = _git(repo, "rev-parse", "HEAD:unrelated.bin")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    seen = {}

    def inspect_clone(_manifest, tree):
        clone = tree.parents[1]
        seen["worktree"] = sorted(p.name for p in clone.iterdir() if p.name != ".git")
        seen["missing"] = _git(clone, "rev-list", "--objects", "--missing=print", "HEAD")

    target, _manifest, _name = _install_plugin_core(
        f"{repo.as_uri()}#integrations/hermes", force=False,
        ref=sha if pinned else None, before_swap=inspect_clone)

    assert (target / "plugin.yaml").is_file()
    assert seen["worktree"] == ["integrations"]
    assert f"?{unrelated_blob}" in seen["missing"].splitlines()


def test_clone_timeout_uses_active_profile_and_bounds_invalid_values(monkeypatch, tmp_path):
    from hermes_cli.plugins_cmd import _clone_timeout_seconds

    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    config = home / "config.yaml"
    config.write_text("plugins:\n  clone_timeout_seconds: 137\n", encoding="utf-8")
    assert _clone_timeout_seconds() == 137

    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(other))
    assert _clone_timeout_seconds() == 300
    other_config = other / "config.yaml"
    other_config.write_text("plugins:\n  clone_timeout_seconds: 0\n", encoding="utf-8")
    assert _clone_timeout_seconds() == 300
    other_config.write_text("plugins:\n  clone_timeout_seconds: 7200\n", encoding="utf-8")
    assert _clone_timeout_seconds() == 3600


def test_force_reinstall_does_not_drift_pin_without_explicit_new_ref(
    monkeypatch, tmp_path
):
    from hermes_cli.plugins_cmd import _install_plugin_core

    repo, old_sha, new_sha = _plugin_repo(tmp_path)
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    _install_plugin_core(repo.as_uri(), force=False, ref=old_sha)

    target, _manifest, _name = _install_plugin_core(repo.as_uri(), force=True)
    assert _git(target, "rev-parse", "HEAD") == old_sha
    assert _metadata(home)["demo"]["pinned"] is True

    target, _manifest, _name = _install_plugin_core(
        repo.as_uri(), force=True, ref=new_sha
    )
    assert _git(target, "rev-parse", "HEAD") == new_sha
    assert _metadata(home)["demo"]["revision"] == new_sha


@pytest.mark.parametrize("move", ["pinned-new-ref", "unpinned-reinstall", "other-source"])
def test_force_reinstall_of_the_same_source_keeps_the_users_files(monkeypatch, tmp_path, move):
    """Moving a pin is documented as ``install --force --ref``; like ``update`` it replaces the plugin's
    code, not the user's state. Untracked/ignored files stay live, edits to tracked files go to
    plugins-backup, and nothing the new revision ships is overwritten by the old tree. Another
    repository under the same plugin name is another plugin and still starts clean."""
    from hermes_cli.plugins_cmd import _install_plugin_core

    (tmp_path / "first").mkdir()
    repo, _old, _new = _plugin_repo(tmp_path / "first")
    (repo / ".gitignore").write_text("data/\n", encoding="utf-8")
    old_sha = _commit(repo, "ignore data", "old")
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    target, _manifest, _name = _install_plugin_core(
        repo.as_uri(), force=False, ref=old_sha if move == "pinned-new-ref" else None)
    (target / "data").mkdir()
    (target / "data" / "state.json").write_text('{"user": 1}', encoding="utf-8")
    (target / "settings.local.yaml").write_text("mode: mine\n", encoding="utf-8")
    (target / "marker.txt").write_text("edited", encoding="utf-8")
    new_sha = _commit(repo, "newer", "newer")
    if move == "other-source":
        (tmp_path / "other").mkdir()
        repo, _old, new_sha = _plugin_repo(tmp_path / "other")

    target, _manifest, _name = _install_plugin_core(
        repo.as_uri(), force=True, ref=new_sha if move == "pinned-new-ref" else None)

    assert _git(target, "rev-parse", "HEAD") == new_sha
    kept = move != "other-source"
    assert (target / "marker.txt").read_text() == ("newer" if kept else "new")
    assert (target / "data" / "state.json").exists() is kept
    assert (target / "settings.local.yaml").exists() is kept
    backups = list((home / "plugins-backup").glob("demo-*"))
    assert [(b / "marker.txt").read_text() for b in backups] == (["edited"] if kept else [])
    if kept:
        assert (target / "data" / "state.json").read_text() == '{"user": 1}'
        assert (target / "settings.local.yaml").read_text() == "mode: mine\n"


def test_unpinned_install_and_force_reinstall_keep_tracking_head(monkeypatch, tmp_path):
    from hermes_cli.plugins_cmd import _install_plugin_core

    repo, _old_sha, first_head = _plugin_repo(tmp_path)
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))

    target, _manifest, _name = _install_plugin_core(repo.as_uri(), force=False)
    assert _git(target, "rev-parse", "HEAD") == first_head
    assert _metadata(home)["demo"]["pinned"] is False

    next_head = _commit(repo, "later", "later")
    target, _manifest, _name = _install_plugin_core(repo.as_uri(), force=True)
    assert _git(target, "rev-parse", "HEAD") == next_head
    assert _metadata(home)["demo"]["revision"] == next_head
    assert _metadata(home)["demo"]["pinned"] is False


def test_metadata_is_profile_local_and_read_from_disk_each_time(monkeypatch, tmp_path):
    from hermes_cli.plugins_cmd import _install_plugin_core, _read_install_metadata

    repo, old_sha, _new_sha = _plugin_repo(tmp_path)
    home_a = tmp_path / "profile-a"
    home_b = tmp_path / "profile-b"
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    _install_plugin_core(repo.as_uri(), force=False, ref=old_sha)
    assert _read_install_metadata()["demo"]["revision"] == old_sha

    monkeypatch.setenv("HERMES_HOME", str(home_b))
    assert _read_install_metadata() == {}

    monkeypatch.setenv("HERMES_HOME", str(home_a))
    assert _read_install_metadata()["demo"]["source"] == repo.as_uri()


def test_pinned_plugin_update_refuses_to_drift(monkeypatch, tmp_path, capsys):
    from hermes_cli.plugins_cmd import _install_plugin_core, cmd_update

    repo, old_sha, _new_sha = _plugin_repo(tmp_path)
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    _install_plugin_core(repo.as_uri(), force=False, ref=old_sha)

    with pytest.raises(SystemExit) as exc:
        cmd_update("demo")

    assert exc.value.code == 1
    assert "pinned" in capsys.readouterr().out.lower()
    assert _git(home / "plugins" / "demo", "rev-parse", "HEAD") == old_sha


def test_dashboard_update_also_refuses_to_drift_pin(monkeypatch, tmp_path):
    from hermes_cli.plugins_cmd import (
        _install_plugin_core,
        dashboard_update_user_plugin,
    )

    repo, old_sha, _new_sha = _plugin_repo(tmp_path)
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    _install_plugin_core(repo.as_uri(), force=False, ref=old_sha)

    result = dashboard_update_user_plugin("demo")

    assert result["ok"] is False
    assert "pinned" in result["error"]
    assert _git(home / "plugins" / "demo", "rev-parse", "HEAD") == old_sha


def test_failed_force_reinstall_keeps_existing_plugin_and_metadata(
    monkeypatch, tmp_path
):
    from hermes_cli.plugins_cmd import PluginOperationError, _install_plugin_core

    repo, old_sha, _new_sha = _plugin_repo(tmp_path)
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    target, _manifest, _name = _install_plugin_core(
        repo.as_uri(), force=False, ref=old_sha
    )
    before = _metadata(home)

    with pytest.raises(PluginOperationError):
        _install_plugin_core(repo.as_uri(), force=True, ref="f" * 40)

    assert target.exists()
    assert _git(target, "rev-parse", "HEAD") == old_sha
    assert _metadata(home) == before


def test_metadata_write_failure_rolls_back_new_install(monkeypatch, tmp_path, isolated_python):
    from hermes_cli.plugins_cmd import _install_plugin_core, PluginOperationError
    from pm import client
    from tests.pm._fixtures import worker_toolchain

    repo, old_sha, _new_sha = _plugin_repo(tmp_path)
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    metadata = home / "plugins" / ".install-metadata.json"
    # The PM worker process publishes the plugin; fail its metadata write there.
    worker_toolchain(client, monkeypatch, isolated_python,
        "import pm.publication as publication\n"
        "original = publication.durable_write_bytes\n"
        "def fail_metadata(path, data):\n"
        f"    if Path(path) == Path({str(metadata)!r}):\n"
        "        raise OSError('disk full')\n"
        "    return original(path, data)\n"
        "publication.durable_write_bytes = fail_metadata\n")

    with pytest.raises(PluginOperationError, match="disk full"):
        _install_plugin_core(repo.as_uri(), force=False, ref=old_sha)

    assert not (home / "plugins" / "demo").exists()
    assert not (home / "plugins" / ".install-metadata.json").exists()


def test_metadata_write_failure_rolls_back_removal(monkeypatch, tmp_path):
    from hermes_cli.plugins_cmd import _install_plugin_core, _remove_plugin_core

    repo, old_sha, _new_sha = _plugin_repo(tmp_path)
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    target, _manifest, _name = _install_plugin_core(
        repo.as_uri(), force=False, ref=old_sha
    )
    before = _metadata(home)
    monkeypatch.setattr(
        "hermes_cli.plugins_cmd._write_install_metadata",
        lambda _metadata: (_ for _ in ()).throw(OSError("disk full")),
    )

    with pytest.raises(OSError, match="disk full"):
        _remove_plugin_core(target)

    assert target.exists()
    assert _git(target, "rev-parse", "HEAD") == old_sha
    assert _metadata(home) == before
    assert list(target.parent.glob(".demo.remove-*")) == []


def test_reinstall_after_manual_directory_removal_retains_pin(monkeypatch, tmp_path):
    from hermes_cli.plugins_cmd import _install_plugin_core
    from utils import rmtree_readonly

    repo, old_sha, _new_sha = _plugin_repo(tmp_path)
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    target, _manifest, _name = _install_plugin_core(
        repo.as_uri(), force=False, ref=old_sha
    )
    rmtree_readonly(target)

    target, _manifest, _name = _install_plugin_core(repo.as_uri(), force=False)

    assert _git(target, "rev-parse", "HEAD") == old_sha
    assert _metadata(home)["demo"]["pinned"] is True


def test_annotated_tag_pin_installs_at_its_commit(monkeypatch, tmp_path):
    """A pin recorded from an annotated tag — the TAG object's sha, which is 40
    hex but not a commit — must install at the commit that tag points to.

    Catalog entries publish pins this way whenever the author runs
    `git rev-parse <tag>`; git detaches at the tag's commit, so the guard has
    to peel before comparing or the entry is uninstallable.
    """
    from hermes_cli.plugins_cmd import _install_plugin_core

    repo, old_sha, _new_sha = _plugin_repo(tmp_path)
    _git(repo, "tag", "-a", "v1.0.2", old_sha, "-m", "v1.0.2")
    tag_object_sha = _git(repo, "rev-parse", "v1.0.2")

    # The premise: the tag's own sha names the tag object, not the commit.
    assert tag_object_sha != old_sha
    assert _git(repo, "cat-file", "-t", tag_object_sha) == "tag"

    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))

    target, _manifest, _name = _install_plugin_core(
        repo.as_uri(), force=False, ref=tag_object_sha
    )

    assert _git(target, "rev-parse", "HEAD") == old_sha
    assert (target / "marker.txt").read_text() == "old"
    # The durable record is the commit, not the tag object: `plugins update`
    # and the drift guard both compare against it.
    assert _metadata(home)["demo"]["revision"] == old_sha


def test_checkout_that_lands_on_another_commit_is_still_rejected(monkeypatch, tmp_path):
    """Peeling must not weaken the guard: an annotated tag pin whose checkout
    ends somewhere else is still a mismatch."""
    from hermes_cli.plugins_cmd import PluginOperationError, _checkout_exact_revision

    repo, old_sha, new_sha = _plugin_repo(tmp_path)
    _git(repo, "tag", "-a", "v1.0.2", old_sha, "-m", "v1.0.2")
    tag_object_sha = _git(repo, "rev-parse", "v1.0.2")
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", repo.as_uri(), str(clone)], check=True)
    monkeypatch.setattr(
        "hermes_cli.plugins_cmd._git_head_revision", lambda _repo, _git: new_sha
    )

    with pytest.raises(PluginOperationError, match="does not match requested"):
        _checkout_exact_revision(clone, "git", tag_object_sha)


@pytest.mark.parametrize("update_url", ["http://feed.example/f.yml", "file:///etc/feed.yml", "ftp://feed.example/f.yml"])
def test_install_refuses_a_non_https_update_url(monkeypatch, tmp_path, update_url):
    """The saved update_url is fetched unattended by the gateway and picks which origin commit
    gets installed; anything a network peer can rewrite (http/ftp) or a local path must not
    become the feed. Refused before any install state exists."""
    from hermes_cli.plugins_cmd import PluginOperationError, _install_plugin_core

    repo, _old, _new = _plugin_repo(tmp_path)
    (repo / "plugin.yaml").write_text(
        yaml.safe_dump({"name": "demo", "version": "1.0.0", "update_url": update_url}), encoding="utf-8")
    _commit(repo, "feed", "feed")
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))

    with pytest.raises(PluginOperationError, match="https://"):
        _install_plugin_core(repo.as_uri(), force=False)

    assert not (home / "plugins" / "demo").exists()
    assert not (home / "plugins" / ".install-metadata.json").exists()


def test_install_saves_an_https_update_url_tag(monkeypatch, tmp_path):
    from hermes_cli.plugins_cmd import _install_plugin_core

    repo, _old, _sha = _plugin_repo(tmp_path)
    (repo / "plugin.yaml").write_text(
        yaml.safe_dump({"name": "demo", "version": "1.0.0", "update_url": " https://feed.example/f.yml "}),
        encoding="utf-8")
    _commit(repo, "feed", "feed")
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))

    _install_plugin_core(repo.as_uri(), force=False)

    assert _metadata(home)["demo"]["update_url"] == "https://feed.example/f.yml"


def _plugin_repo_sha256(root: Path, name: str = "demo-sha256") -> tuple[Path, str, str]:
    repo = root / "repo-sha256"
    repo.mkdir()
    _git(repo, "init", "-q", "--object-format=sha256", "-b", "main")
    _git(repo, "config", "user.email", "fixture@example.com")
    _git(repo, "config", "user.name", "Fixture")
    (repo / "plugin.yaml").write_text(
        yaml.safe_dump({"name": name, "version": "1.0.0"}), encoding="utf-8"
    )
    old_sha = _commit(repo, "old", "old")
    new_sha = _commit(repo, "new", "new")
    assert len(old_sha) == 64 and len(new_sha) == 64
    return repo, old_sha, new_sha


def test_sha256_repo_pinned_install_force_retain_and_move_pin(monkeypatch, tmp_path):
    from hermes_cli.plugins_cmd import _install_plugin_core

    repo, old_sha, new_sha = _plugin_repo_sha256(tmp_path)
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))

    # 1. Pinned install with uppercase 64-char SHA-256 commit.
    target, _manifest, name = _install_plugin_core(
        repo.as_uri(), force=False, ref=old_sha.upper()
    )
    assert name == "demo-sha256"
    assert _git(target, "rev-parse", "HEAD") == old_sha
    assert _metadata(home)["demo-sha256"] == {
        "pinned": True,
        "revision": old_sha,
        "source": repo.as_uri(),
    }

    # 2. Force reinstall without --ref preserves the 64-char pin.
    target, _manifest, _name = _install_plugin_core(repo.as_uri(), force=True)
    assert _git(target, "rev-parse", "HEAD") == old_sha
    assert _metadata(home)["demo-sha256"]["pinned"] is True

    # 3. Moving pin with --force --ref <new 64-char sha> updates HEAD and revision.
    target, _manifest, _name = _install_plugin_core(
        repo.as_uri(), force=True, ref=new_sha
    )
    assert _git(target, "rev-parse", "HEAD") == new_sha
    assert _metadata(home)["demo-sha256"]["revision"] == new_sha


def test_sha256_repo_reviewed_commit_inspected_sha(monkeypatch, tmp_path):
    from hermes_cli.plugins_cmd import PluginSourceMoved, _install_plugin_core

    repo, old_sha, new_sha = _plugin_repo_sha256(tmp_path)
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))

    with pytest.raises(PluginSourceMoved):
        _install_plugin_core(repo.as_uri(), force=False, inspected_sha=old_sha)

    target, _manifest, _name = _install_plugin_core(
        repo.as_uri(), force=False, inspected_sha=new_sha
    )
    assert _git(target, "rev-parse", "HEAD") == new_sha
    assert _metadata(home)["demo-sha256"] == {
        "pinned": False,
        "revision": new_sha,
        "source": repo.as_uri(),
    }
