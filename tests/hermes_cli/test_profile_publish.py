"""`hermes profile publish` / `withdraw`: the author previews what changes at a real git
remote, recipients' installed copies stay independent, and a refused withdrawal is reported
instead of claimed."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hermes_cli.profile_distribution import (
    DistributionError, DistributionManifest, apply_publication, install_distribution,
    read_publication_receipt, stage_publication, withdraw_publication, write_manifest,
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
    (profile / "skills" / "digest" / "SKILL.md").write_text("v1\n")
    write_manifest(profile, DistributionManifest(name="starter", version="1.0.0"))
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", "--initial-branch=main", str(remote)], check=True)
    return profile, remote


def _publish(tmp_path: Path, remote: str = ""):
    work = tmp_path / f"w{len(list(tmp_path.glob('w*')))}"
    work.mkdir()
    preview, tree = stage_publication("starter", work, remote)
    return preview, apply_publication("starter", preview, tree)


def _git(remote: Path, *argv: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(remote), *argv], capture_output=True, text=True,
                          encoding="utf-8", check=False)


def _remote_file(remote: Path, path: str) -> str:
    return _git(remote, "show", f"main:{path}").stdout


def test_update_previews_diff_and_leaves_installed_copy_alone(author, tmp_path):
    profile, remote = author
    first, receipt = _publish(tmp_path, str(remote))
    assert ("new", "skills/digest/SKILL.md") in first.files and first.old_version == ""
    assert _git(remote, "grep", "-q", "sk-never-published", "main").returncode == 1  # .env never pushed
    install_distribution(str(remote), name="friend")
    friend_skill = tmp_path / ".hermes" / "profiles" / "friend" / "skills" / "digest" / "SKILL.md"

    (profile / "skills" / "digest" / "SKILL.md").write_text("v2\n")
    write_manifest(profile, DistributionManifest(name="starter", version="1.1.0"))
    second, receipt2 = _publish(tmp_path)  # remote comes from the receipt

    assert second.old_version == "1.0.0" and second.new_version == "1.1.0"
    assert ("changed", "skills/digest/SKILL.md") in second.files
    assert _remote_file(remote, "skills/digest/SKILL.md") == "v2\n"
    assert receipt2["commit"] != receipt["commit"] and read_publication_receipt(profile)["version"] == "1.1.0"
    assert friend_skill.read_text() == "v1\n"


def test_withdraw_removes_link_or_reports_refusal(author, tmp_path):
    profile, remote = author
    _publish(tmp_path, str(remote))
    # A bare remote, like a hosted default branch, refuses to delete the branch it serves.
    with pytest.raises(DistributionError, match="prohibited"):
        withdraw_publication("starter")
    assert read_publication_receipt(profile)["status"] == "published"
    assert _remote_file(remote, "SOUL.md")

    subprocess.run(["git", "-C", str(remote), "config", "receive.denyDeleteCurrent", "ignore"], check=True)
    assert withdraw_publication("starter")["status"] == "withdrawn"
    assert _git(remote, "show-ref").stdout == ""
    with pytest.raises(DistributionError):
        install_distribution(str(remote), name="late")
