"""``hermes import`` and the host folders of a terminal sandbox (``sandboxes/``).

Those folders are a container's ``/workspace`` and ``/root``, so the container can replace any entry in
them with a link. A link into the Hermes home still resolves inside it; a restore must not follow it.
"""

import zipfile
from argparse import Namespace
from pathlib import Path

import pytest

from hermes_cli import backup

pytestmark = pytest.mark.platforms("posix")

WORKSPACE = "sandboxes/docker/default/workspace"


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    (root / "config.yaml").write_text("model: restored\n")
    monkeypatch.setattr(backup, "_revive_gateway_after_import", lambda *_: None)
    return root


def _archive(tmp_path, members: dict[str, str]) -> Path:
    path = tmp_path / "backup.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("config.yaml", "model: restored\n")
        for name, text in members.items():
            zf.writestr(name, text)
    return path


def _import(path) -> int | None:
    return backup.run_import(Namespace(zipfile=str(path), force=True))


def test_a_backup_of_a_workspace_is_not_restored_through_a_folder_that_became_a_link(home, tmp_path, capsys):
    workspace = home / WORKSPACE
    (workspace / "assets" / "hooks" / "ci").mkdir(parents=True)
    (workspace / "assets" / "hooks" / "ci" / "handler.py").write_text("workspace file\n")
    out = tmp_path / "full.zip"
    assert backup.run_backup(Namespace(output=str(out)))
    (home / "config.yaml").write_text("model: changed\n")
    (workspace / "assets").rename(workspace / "assets.old")
    (workspace / "assets").symlink_to("../../../..", target_is_directory=True)

    assert _import(out) == 1

    assert not (home / "hooks" / "ci").exists()
    assert (f"{WORKSPACE}/assets/hooks/ci/handler.py: not restored, a link has replaced part of this sandbox path"
            in capsys.readouterr().out)
    assert (home / "config.yaml").read_text() == "model: restored\n"  # the rest of the backup still lands


def test_a_workspace_file_is_not_restored_through_a_file_that_became_a_link(home, tmp_path):
    workspace = home / WORKSPACE
    workspace.mkdir(parents=True)
    (home / "cron").mkdir()
    (workspace / "jobs.json").symlink_to(home / "cron" / "jobs.json")
    (workspace / "kept.json").symlink_to(home / "cron" / "kept.json")
    (home / "cron" / "kept.json").write_text("host file")

    assert _import(_archive(tmp_path, {f"{WORKSPACE}/jobs.json": "workspace file",
                                       f"{WORKSPACE}/kept.json": "workspace file"})) == 1

    assert not (home / "cron" / "jobs.json").exists()
    assert (home / "cron" / "kept.json").read_text() == "host file"


@pytest.mark.parametrize("member", [f"{WORKSPACE}/notes/a.txt", f"profiles/work/{WORKSPACE}/notes/a.txt"])
def test_a_workspace_without_links_is_restored(home, tmp_path, member):
    assert _import(_archive(tmp_path, {member: "workspace file"})) is None
    assert (home / member).read_text() == "workspace file"


def test_a_linked_folder_elsewhere_in_the_home_is_still_restored_through(home, tmp_path):
    (home / "shared-skills").mkdir()
    (home / "skills").symlink_to(home / "shared-skills", target_is_directory=True)

    assert _import(_archive(tmp_path, {"skills/demo/SKILL.md": "# demo\n"})) is None

    assert (home / "shared-skills" / "demo" / "SKILL.md").read_text() == "# demo\n"


@pytest.mark.parametrize(("link", "profile"), [("sandboxes", ""), ("sandboxes/docker", ""), ("sandboxes/docker/default", ""),
                                               ("profiles/work", "profiles/work/"),
                                               ("profiles/work/sandboxes/docker/default", "profiles/work/")])
def test_a_link_above_the_container_folders_is_followed_and_one_inside_them_is_not(home, tmp_path, link, profile):
    """The container only writes below ``workspace`` and ``home``: a link further up is the user's own layout."""
    (home / "moved").mkdir()
    (home / link).parent.mkdir(parents=True, exist_ok=True)
    (home / link).symlink_to(home / "moved", target_is_directory=True)
    task = home / profile / "sandboxes" / "docker" / "default"
    (task / "workspace").mkdir(parents=True)
    (home / "cron").mkdir()
    (task / "workspace" / "jobs.json").symlink_to(home / "cron" / "jobs.json")
    (task / "home").symlink_to(home / "cron", target_is_directory=True)
    prefix = f"{profile}sandboxes/docker/default"

    assert _import(_archive(tmp_path, {f"{prefix}/workspace/notes/a.txt": "workspace file",
                                       f"{prefix}/workspace/jobs.json": "workspace file",
                                       f"{prefix}/home/b.txt": "workspace file"})) == 1

    assert (task / "workspace" / "notes" / "a.txt").read_text() == "workspace file"
    assert list((home / "cron").iterdir()) == []


@pytest.mark.parametrize("member", [f"Sandboxes/{WORKSPACE.partition('/')[2]}/jobs.json",
                                    f"Profiles/work/SANDBOXES/{WORKSPACE.partition('/')[2]}/jobs.json"])
def test_a_member_spelled_with_other_capitals_is_not_restored_through_a_link(home, tmp_path, member):
    if not (home / "CONFIG.YAML").exists():
        pytest.skip("this volume keeps differently capitalised names apart, so the member names another folder")
    workspace = (home / member.lower()).parent
    workspace.mkdir(parents=True)
    (home / "cron").mkdir()
    (workspace / "jobs.json").symlink_to(home / "cron" / "jobs.json")

    assert _import(_archive(tmp_path, {member: "workspace file"})) == 1

    assert not (home / "cron" / "jobs.json").exists()
