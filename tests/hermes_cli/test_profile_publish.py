"""`hermes profile publish` / `withdraw` against disposable bare git remotes: sanitized
payload, text-level preview, installed copies stay independent, and nothing this profile did
not publish is ever replaced or deleted."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from hermes_cli.profile_distribution import (
    DistributionError, DistributionManifest, SourceUnavailableError, apply_publication,
    install_distribution, read_publication_receipt, stage_publication, update_distribution,
    withdraw_publication, write_manifest,
)


@pytest.fixture()
def author(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / ".hermes").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    profile = tmp_path / ".hermes" / "profiles" / "starter"
    (profile / "skills" / "digest").mkdir(parents=True)
    (profile / "SOUL.md").write_text("I summarise.\n")
    (profile / ".env").write_text("OPENAI_API_KEY=sk-never-published\n")
    (profile / "config.yaml").write_text("model:\n  api_key: sk-proj-configsecret0123456789abcdef\n")
    (profile / "mcp.json").write_text('{"servers": {"x": {"headers": {"Authorization": "Bearer abc"}}}}')
    (profile / "skills" / "digest" / "SKILL.md").write_text("v1\n")
    from cron.jobs import create_job, use_cron_store
    with use_cron_store(profile):
        create_job("Summarise my feeds", "0 9 * * *", name="morning", deliver="telegram:12345")
    write_manifest(profile, DistributionManifest(name="starter", version="1.0.0"))
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", "--initial-branch=main", str(remote)], check=True)
    _git(remote, "config", "receive.denyDeleteCurrent", "ignore")
    return profile, remote


def _git(repo: Path, *argv: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *argv], capture_output=True, text=True,
                          encoding="utf-8", check=False)


def _stage(tmp_path: Path, remote: str = ""):
    work = tmp_path / f"w{len(list(tmp_path.glob('w*')))}"
    work.mkdir()
    return stage_publication("starter", work, remote)


def _publish(tmp_path: Path, remote: str = ""):
    preview, tree = _stage(tmp_path, remote)
    return preview, apply_publication("starter", preview, tree)


def test_payload_is_sanitized_and_update_previews_text(author, tmp_path):
    profile, remote = author
    first, receipt = _publish(tmp_path, str(remote))
    published = _git(remote, "ls-tree", "-r", "--name-only", "main").stdout.split()
    assert sorted(published) == ["SOUL.md", "cron/jobs.json", "distribution.yaml", "skills/digest/SKILL.md"]
    (job,) = json.loads(_git(remote, "show", "main:cron/jobs.json").stdout)["jobs"]
    assert job["enabled"] is False and "deliver" not in job and "last_run_at" not in job
    assert first.jobs[0][2] == "Summarise my feeds" and "+v1" in first.text_diff
    install_distribution(str(remote), name="friend")
    friend_skill = tmp_path / ".hermes" / "profiles" / "friend" / "skills" / "digest" / "SKILL.md"

    (profile / "skills" / "digest" / "SKILL.md").write_text("v2\n")
    second, _ = _publish(tmp_path)
    assert second.expected_commit == receipt["commit"]
    assert "-v1" in second.text_diff and "+v2" in second.text_diff
    assert friend_skill.read_text() == "v1\n"

    (profile / "SOUL.md").write_text("token ghp_" + "a" * 36 + "\n")
    with pytest.raises(DistributionError, match="credential"):
        _stage(tmp_path)


def test_moved_or_foreign_branch_is_never_replaced_or_deleted(author, tmp_path):
    profile, remote = author
    other = tmp_path / "other.git"
    subprocess.run(["git", "clone", "-q", str(remote), str(other)], check=True, capture_output=True)
    (other / "README").write_text("someone else's work\n")
    _git(other, "add", "README")
    _git(other, "-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qm", "theirs")
    _git(other, "push", "-q", "origin", "HEAD:main")
    theirs = _git(remote, "rev-parse", "main").stdout.strip()
    with pytest.raises(DistributionError, match="did not publish"):
        _stage(tmp_path, str(remote))

    fresh = tmp_path / "fresh.git"
    subprocess.run(["git", "init", "-q", "--bare", "--initial-branch=main", str(fresh)], check=True)
    _git(fresh, "config", "receive.denyDeleteCurrent", "ignore")
    _, receipt = _publish(tmp_path, str(fresh))
    preview, tree = _stage(tmp_path)  # staged against our commit, then the branch moves under it
    _git(fresh, "update-ref", "refs/heads/main", _git(fresh, "-c", "user.name=x", "-c", "user.email=x@x", "commit-tree", "-p", receipt["commit"], "-m", "x",
                                                      f"{receipt['commit']}^{{tree}}").stdout.strip())
    moved = _git(fresh, "rev-parse", "main").stdout.strip()
    assert moved != receipt["commit"]
    with pytest.raises(DistributionError, match="refused"):
        apply_publication("starter", preview, tree)
    with pytest.raises(DistributionError, match="not the commit this profile published"):
        withdraw_publication("starter")
    assert _git(fresh, "rev-parse", "main").stdout.strip() == moved
    assert _git(remote, "rev-parse", "main").stdout.strip() == theirs
    assert read_publication_receipt(profile)["status"] == "published"


def test_withdraw_then_installs_and_updates_report_unavailable(author, tmp_path):
    profile, remote = author
    _publish(tmp_path, str(remote))
    install_distribution(str(remote), name="friend")
    _git(remote, "config", "receive.denyDeletes", "true")
    with pytest.raises(DistributionError, match="refused the withdrawal"):
        withdraw_publication("starter")
    assert read_publication_receipt(profile)["status"] == "published"
    _git(remote, "config", "receive.denyDeletes", "false")
    assert withdraw_publication("starter")["status"] == "withdrawn"
    assert _git(remote, "show-ref").stdout == ""
    with pytest.raises(SourceUnavailableError, match="withdrawn"):
        update_distribution("friend")
    assert (tmp_path / ".hermes" / "profiles" / "friend" / "skills" / "digest" / "SKILL.md").read_text() == "v1\n"
